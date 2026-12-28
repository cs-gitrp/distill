"""One story over real sockets: a model watches, is let in by a person, answers, goes wrong in a way only the must-pass
cases can see, and is out again; the records say all of it, and a deletion empties them."""

import hashlib
import json
import socket
import threading
import time
from contextlib import contextmanager

import duckdb
import helper_jobs
import httpx
import pytest
import uvicorn
from distill_control import patrol, server
from distill_evals.card import digest
from fastapi import FastAPI, Request

MODEL, OPENING = "rewrite-abc", "Rewrite the user's latest message"
READS = {"question": {"text": [3, 400]}, "asks_for_opinion": "yes_or_no"}


@contextmanager
def serve(app):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    running = uvicorn.Server(uvicorn.Config(app, port=port, log_level="error"))
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    while not running.started:
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        running.should_exit = True
        thread.join(10)


@pytest.fixture
def models():
    """The original, the small model and the chat room alerts go to."""
    api = FastAPI()
    api.state.right, api.state.alerts, api.state.asked = True, [], []

    @api.post("/{who}/v1/chat/completions")
    async def answer(who: str, request: Request):
        body = await request.json()
        api.state.asked.append((who, body))
        about = "it" if who == "small" and not api.state.right else "the deposit for pets"
        text = json.dumps({"question": f"How much is {about}, says {who}?", "asks_for_opinion": False})
        return {
            "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 5},
        }

    @api.get("/small/v1/models")
    async def served():
        return {"data": [{"id": MODEL}]}

    @api.post("/hook")
    async def hook(request: Request):
        api.state.alerts.append((await request.json())["text"])

    with serve(api) as url:
        yield api.state, url


@pytest.fixture
def env(tmp_path, models):
    _, url = models
    cases = {"id": "pets-1", "history": [], "message": "how much?", "has": [["pets"]], "hasnt": []}
    cases = json.dumps({"prompt": OPENING + "\n{history}\n{question}", "cases": [cases]})
    (tmp_path / "cases.json").write_text(cases)
    names = {"tenant": "documind", "app": "web", "task": "rewrite", "opening": OPENING, "reads": READS}
    serves = names | {"model": MODEL, "asks": {"thinking": False}, "slow_s": 2.0, "cases": "cases.json", "ending": ""}
    card = {
        "slice": "documind/rewrite",
        "serves": serves,
        "answer": "promote",
        "learned_from": {"synthetic": 9},
        "gates": [{"name": "q", "ok": True}],
        "rule": {"touches": []},
        "model": {"name": MODEL, "weights": "sha256:abc"},
    }
    card["evidence"] = {"cases.json": "sha256:" + hashlib.sha256(cases.encode()).hexdigest()}
    (tmp_path / "card.json").write_text(json.dumps(card | {"hash": digest(card)}))
    student = {"base_url": f"{url}/small/v1", "model": MODEL}
    app = {"tenant": "documind", "name": "web", "key_env": "K", "upstream": f"{url}/big/v1", "upstream_key_env": "G"}
    return {
        "DISTILL_APPS": json.dumps([app | {"keep": "content"}]),
        "DISTILL_SLICES": json.dumps([names | {"card": "card.json", "student": student}]),
        "DISTILL_ROOT": str(tmp_path), "DISTILL_ROLLOUTS": str(tmp_path / "rollouts.jsonl"),
        "DISTILL_DB": str(tmp_path / "t.duckdb"), "DISTILL_KEEP_TEXT": "1", "DISTILL_WEBHOOK": f"{url}/hook",
        "DISTILL_CODE_KEY": "x" * 32, "DISTILL_APPROVER_KEY": "boss", "K": "dk", "G": "g",
        "hash": digest(card),
    }  # fmt: skip


def until(done, seconds=60):
    end = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)


def recorded(http, url):
    """How many calls, once their text is there too."""
    now = http.get(f"{url}/v1/health").json()["capture"]
    return None if now["texts_waiting"] else now["written"]


def test_the_whole_story(env, models, tmp_path, monkeypatch):
    world, _ = models
    monkeypatch.setattr(server, "scrubbing", helper_jobs.scrubbing)
    monkeypatch.setattr(patrol, "LOOK_EVERY_S", 0.05)
    http = httpx.Client(headers={"Authorization": "Bearer dk"}, timeout=20)

    def ask(url, conversation, opening=OPENING):
        ids = {"X-Distill-User": "u", "X-Distill-Conversation": conversation, "X-Distill-Sources": "none"}
        body = {"model": "big", "temperature": 0, "messages": [{"role": "user", "content": opening + ": how much?"}]}
        r = http.post(
            f"{url}/v1/chat/completions",
            json=body,
            headers=ids | {"X-Distill-Task": "rewrite", "X-Distill-Capture": "content"},
        )
        assert r.status_code == 200 and "pets" in r.text  # nobody ever gets the wrong answer in this story
        return r.headers["x-distill-route"]

    def look(url):
        return http.get(f"{url}/v1/slices").json()["slices"][0]

    with serve(server.from_environment(env)) as url:
        # watching: people get the original, and the small model a copy, but not of prompts it never learnt
        assert ask(url, "c0") == "original"
        assert ask(url, "c0", "Translate this") == "original"
        until(lambda: recorded(http, url) == 3)
        assert sorted(who for who, _ in world.asked) == ["big", "big", "small"]
        # let in by the person with the key, for this card
        body = {"tenant": "documind", "app": "web", "task": "rewrite", "card": env["hash"]}
        assert http.post(f"{url}/v1/slices/start", json=body).status_code == 401
        r = http.post(f"{url}/v1/slices/start", json=body, headers={"Authorization": "Bearer boss"})
        assert r.json()["slices"][0]["share"] == 0.01
        until(lambda: look(url)["cases_checked"])
        routes = [ask(url, f"c{n}") for n in range(300)]
        mine = [f"c{n}" for n, r in enumerate(routes) if r == f"student:{MODEL}"]
        assert 0 < len(mine) < 15 and set(routes) == {"original", f"student:{MODEL}"}
        until(lambda: recorded(http, url) == 303)

    world.right = False  # readable, quick and wrong, from now on
    with serve(server.from_environment(env)) as url:  # after a restart it goes on, and is checked first
        until(lambda: look(url)["stage"] == "rolled_back")
        assert "pets-1" in look(url)["history"][-1]["why"]
        assert ask(url, mine[0]) == "original"
        until(lambda: any("Rolled back" in a and "pets-1" in a for a in world.alerts))
        until(lambda: recorded(http, url) == 1)

    with serve(server.from_environment(env)) as url:  # and stays out
        assert look(url)["stage"] == "rolled_back"
        gone = http.post(f"{url}/v1/forget", json={"kind": "user", "id": "u"}).json()
        assert gone == {"removed": 304}
    with duckdb.connect(env["DISTILL_DB"], read_only=True) as db:
        tables = [t for (t,) in db.execute("SELECT table_name FROM information_schema.tables").fetchall()]
        assert "deposit" not in str([db.table(t).fetchall() for t in tables])
    assert b"deposit" not in (tmp_path / "t.duckdb").read_bytes()


def test_a_model_with_its_own_instructions_gets_only_what_they_were_made_for(env, models, tmp_path, monkeypatch):
    """Its answers are judged, its must-pass cases asked and its slips made good as for any other model. The app's own
    request is what the original answers, before and after."""
    world, _ = models
    monkeypatch.setattr(server, "scrubbing", helper_jobs.scrubbing)
    monkeypatch.setattr(patrol, "LOOK_EVERY_S", 0.05)
    card = json.loads((tmp_path / "card.json").read_text())
    card["serves"]["words"] = {"opening": "Say the last message in full", "ending": "\nJSON only"}
    card["hash"] = digest({k: v for k, v in card.items() if k != "hash"})
    (tmp_path / "card.json").write_text(json.dumps(card))
    http = httpx.Client(headers={"Authorization": "Bearer dk"}, timeout=20)
    asked = {}

    def ask(url, conversation, opening=OPENING):
        asked[conversation] = f"{opening}: how much, {conversation}? {OPENING}"
        body = {"model": "big", "messages": [{"role": "user", "content": asked[conversation]}]}
        ids = {"X-Distill-User": "u", "X-Distill-Conversation": conversation, "X-Distill-Sources": "none"}
        r = http.post(f"{url}/v1/chat/completions", json=body, headers=ids | {"X-Distill-Task": "rewrite"})
        assert r.status_code == 200
        return r.headers["x-distill-route"]

    def got(who):
        return [b["messages"][0]["content"] for w, b in world.asked if w == who]

    with serve(server.from_environment(env)) as url:
        start = {"tenant": "documind", "app": "web", "task": "rewrite", "card": card["hash"]}
        boss = {"Authorization": "Bearer boss"}
        assert http.post(f"{url}/v1/slices/start", json=start, headers=boss).json()["slices"][0]["share"] == 0.01
        until(lambda: http.get(f"{url}/v1/slices").json()["slices"][0]["cases_checked"])
        assert got("small") == ["Say the last message in full\n\nhow much?\nJSON only"]  # the case it must get right
        mine = next(c for c in map(str, range(3000)) if ask(url, c) == f"student:{MODEL}")
        assert got("small")[-1] == f"Say the last message in full: how much, {mine}? {OPENING}\nJSON only"
        assert asked[mine] not in got("big") and len(got("big")) == int(mine)
        before = len(got("small"))
        assert ask(url, mine, "Translate the last message") == "original"  # the same person, other words
        assert ask(url, mine, OPENING.lower()) == "original"
        assert len(got("small")) == before and got("big")[-1] == asked[mine]
