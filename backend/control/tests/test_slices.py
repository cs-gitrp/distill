"""Only the approver starts it, only for the very model that was examined; anyone in the app stops it; and a restart
never undoes a stop."""

import contextlib
import errno
import hashlib
import io
import json
import os
import threading
import time
from pathlib import Path

import httpx
import pytest
from distill_control.rollout import Event, Stage
from distill_control.server import from_environment
from distill_control.slices import Diary, from_env, routes_for
from distill_core.shapes import Shape
from distill_evals.card import digest
from fastapi.testclient import TestClient

APP, OTHER, BOSS = ({"Authorization": f"Bearer {k}"} for k in ("dk", "dk2", "boss"))
KEY = ("documind", "web", "rewrite")
MODEL = "rewrite-abc"
OPENING, ENDING = "Rewrite the user's latest message. Keep the user's intent.\n", "\nReturn ONLY JSON"
READS = {"question": {"text": [3, 400]}}
CASES = {
    "prompt": OPENING + "{history}\n{question}" + ENDING,
    "cases": [
        {"id": "pets-1", "history": [], "message": "how much?", "has": [["pets"]], "hasnt": []},
        {"id": "hard-1", "history": [], "message": "why?", "has": [["dogs"]], "hasnt": [], "report_only": True},
    ],
}


def card(answer="promote", weights="sha256:abc", **serves):
    s = {
        "tenant": "documind", "app": "web", "task": "rewrite", "opening": OPENING, "reads": READS, "model": MODEL,
        "asks": {"thinking": False}, "slow_s": 1.5, "cases": "cases.json", "ending": ENDING,
    } | serves  # fmt: skip
    c = {"slice": "documind/rewrite", "serves": s, "answer": answer, "learned_from": {"synthetic": 9}}
    c |= {"gates": [{"name": "quality", "ok": answer == "promote"}], "rule": {"touches": []}}
    c |= {"model": {"name": MODEL, "weights": weights}}
    c |= {"evidence": {s["cases"]: "sha256:" + hashlib.sha256(json.dumps(CASES).encode()).hexdigest()}}
    return c | {"hash": digest(c)}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr("distill_control.patrol.Patrol.keep_going", lambda self, also: None)  # its own tests run it

    def app(name, key):
        return {"tenant": "documind", "name": name, "key_env": key, "upstream": "http://up/v1", "upstream_key_env": "G"}

    def make(c=None, model=MODEL, slice_=None, student=None, **more):
        (tmp_path / "card.json").write_text(json.dumps(c or card()))
        (tmp_path / "cases.json").write_text(json.dumps(CASES))
        row = {
            "tenant": "documind", "app": "web", "task": "rewrite", "opening": OPENING[:20], "reads": READS,
            "card": "card.json", "student": {"base_url": "http://student/v1", "model": model, "key_env": "S"},
        }  # fmt: skip
        row["student"] |= student or {}
        return {
            "DISTILL_APPS": json.dumps([app("web", "K"), app("other", "K2")]),
            "DISTILL_SLICES": json.dumps([row | (slice_ or {})]),
            "DISTILL_ROOT": str(tmp_path),
            "DISTILL_ROLLOUTS": str(tmp_path / "rollouts.jsonl"),
            "DISTILL_CODE_KEY": "x" * 32,
            "DISTILL_APPROVER_KEY": "boss",
            "K": "dk", "K2": "dk2", "G": "g", "S": "secret-s",
        } | more  # fmt: skip

    return make


def start(c, headers=BOSS, card_hash=None):
    body = {"tenant": "documind", "app": "web", "task": "rewrite", "card": card_hash or card()["hash"]}
    return c.post("/v1/slices/start", headers=headers, json=body)


def stop(c, headers=APP, **body):
    return c.post("/v1/slices/rollback", headers=headers, json=body or {"all": True})


def look(c, headers=APP):
    return c.get("/v1/slices", headers=headers).json()["slices"]


def test_what_the_owner_says_a_job_touches_must_have_been_in_its_exam(env):
    def says(*kinds, touches=()):
        exams = [{"name": f"never wrong about {k}", "ok": True} for k in touches]
        c = card() | {"rule": {"touches": list(touches)}}
        c["gates"] = c["gates"] + exams
        c["hash"] = digest(c)
        e = env(c)
        first, *others = json.loads(e["DISTILL_APPS"])
        apps = [first | {"touches": {"rewrite": list(kinds)}}, *others]
        with TestClient(from_environment(e | {"DISTILL_APPS": json.dumps(apps)})) as client:
            code = start(client, card_hash=c["hash"]).status_code
            stop(client)
        (Path(e["DISTILL_ROLLOUTS"])).unlink(missing_ok=True)
        return code

    assert says("money") == 409 and says("money", touches=["loss"]) == 409  # it stays in shadow, where it harms nobody
    assert says() == 200 and says("money", touches=["money", "loss"]) == 200


def test_two_keys_of_one_app_count_together(env):
    """While a key is being changed an app has two rows, and the new one may have been written in a hurry."""
    e = env(K3="dk3")
    first, *others = json.loads(e["DISTILL_APPS"])
    old, new = first | {"touches": {"rewrite": ["money"]}}, first | {"key_env": "K3"}
    for newer in (new, new | {"touches": {"rewrite": []}}):
        for rows in ([old, newer, *others], [newer, old, *others]):
            with TestClient(from_environment(e | {"DISTILL_APPS": json.dumps(rows)})) as c:
                assert start(c).status_code == 409


def test_what_owners_say_is_in_the_log(env, caplog):
    caplog.set_level("INFO")
    e = env()
    first, *others = json.loads(e["DISTILL_APPS"])
    apps = [first | {"touches": {"rewrite": [], "rewritte": ["money"]}}, *others]
    from_environment(e | {"DISTILL_APPS": json.dumps(apps)})
    assert "documind/web/rewrite: its owner says that it touches nothing" in caplog.text
    assert "documind/web/rewritte: its owner says what it touches, and no task of that name" in caplog.text


def test_the_card_brings_the_tools_of_its_exam(env):
    look_up = {"type": "function", "function": {"name": "look_up", "description": "Finds a page"}}
    (s,) = from_env(env(card(tools=[look_up])))
    assert s.tools == (look_up,)
    (s,) = from_env(env())
    assert s.tools == ()
    (s,) = from_env(env(slice_={"card": ""}))
    assert s.tools is None


def test_only_the_approver_starts_it_and_only_for_its_card(env):
    with TestClient(from_environment(env())) as c:
        assert [(s["stage"], s["share"]) for s in look(c)] == [("shadow", 0.0)]
        assert start(c, APP).status_code == 401
        assert start(c, {}).status_code == 401
        assert start(c, card_hash="sha256:other").status_code == 409
        assert look(c)[0]["stage"] == "shadow"
        assert start(c).json()["slices"][0]["share"] == 0.01
        assert "the must-pass cases" in look(c)[0]["waits_for"]
        assert start(c).status_code == 409  # twice
        assert "secret-s" not in c.get("/v1/slices", headers=APP).text


def test_the_card_says_what_is_slow_how_to_ask_and_which_cases_count(env):
    (s,) = from_env(env())
    assert (s.slow_s, s.student.name, [c["id"] for c in s.cases]) == (1.5, MODEL, ["pets-1"])
    sent = s.student.asked({"model": "big", "stream": False, "reasoning_effort": "low", "temperature": 0})
    assert sent == {"model": MODEL, "stream": False, "temperature": 0, "thinking": False}
    assert "secret-s" not in repr(s) and "secret-s" not in repr(s.student)


def test_a_model_has_the_name_of_its_weights_or_stays_in_shadow(env, caplog):
    """While it answers only its name is looked at: other weights under this one would answer on its approval."""
    (s,) = from_env(env(card(weights="sha256:def")))
    assert not s.card and "isn't named after the weights" in caplog.text


WORDS = {"opening": "Say the last message in full.\n", "ending": "\nJSON only"}


def test_a_model_that_was_examined_with_other_words_is_asked_in_those(env):
    (s,) = from_env(env(card(words=WORDS)))
    sent = s.student.asked({"messages": [{"role": "user", "content": OPENING + "\nhow much?" + ENDING}]})
    assert sent["messages"] == [{"role": "user", "content": WORDS["opening"] + "\nhow much?" + WORDS["ending"]}]
    assert (s.opening, s.ending) == (OPENING, ENDING)  # it is for the same requests as before
    assert from_env(env())[0].student.words is None


@pytest.mark.parametrize(
    "serves",
    [
        {"words": {"opening": "Say it."}},
        {"words": "Say it."},
        {"words": WORDS, "ending": ENDING + " only"},  # its must-pass cases are in the words before those
    ],
)
def test_words_that_can_not_be_right_keep_it_in_shadow(env, caplog, serves):
    (s,) = from_env(env(card(**serves)))
    assert not s.card and "stays in shadow" in caplog.text
    assert s.student.words is None or serves["ending"] != ENDING


def test_words_changed_after_the_approval_are_refused(env):
    c = card(words=WORDS)
    c["serves"]["words"] = WORDS | {"opening": "Do as you like.\n"}
    (s,) = from_env(env(c))
    assert not s.card and s.student.words is None


SHAPE = Shape((("question", "text"),)).body()


def test_a_model_that_leaves_out_the_wrapping_is_heard_as_in_its_exam(env):
    (s,) = from_env(env(card(shape=SHAPE)))
    assert s.card and s.student.heard("How much?") == '{"question": "How much?"}'
    (s,) = from_env(env())
    assert s.student.heard("How much?") == "How much?"


@pytest.mark.parametrize(
    "shape",
    [Shape((("ask", "text"),)).body(), SHAPE | {"fields": [["question", "yes_or_no"]]}, {"fields": []}],
    ids="without the question,changed,empty".split(","),
)
def test_a_shape_that_can_not_be_right_keeps_it_in_shadow(env, caplog, shape):
    (s,) = from_env(env(card(shape=shape)))
    assert not s.card and s.student.shape is None
    assert "stays in shadow" in caplog.text or "can't be approved" in caplog.text


def test_a_model_whose_card_says_no_is_still_asked_as_in_its_exam(env):
    """Its copies in shadow would otherwise be unreadable, or answers to a question it was never examined with."""
    (s,) = from_env(env(card("reject", words=WORDS, shape=SHAPE)))
    assert not s.card and not s.cases
    sent = s.student.asked({"messages": [{"role": "user", "content": OPENING + "\nhow much?" + ENDING}]})
    assert sent["thinking"] is False and sent["messages"][0]["content"].startswith(WORDS["opening"])
    assert json.loads(s.student.heard("How much?")) == {"question": "How much?"}


def test_an_approval_ends_where_the_apps_own_words_change(env):
    """The student learnt one set of instructions, and the live must-pass cases are asked in those."""
    route = next(iter(routes_for(from_env(env()), Diary(None))._routes.values()))

    def covers(text):
        return route.covers({"messages": [{"role": "user", "content": text}]})

    whole = OPENING + "user: pets?\nhow much?" + ENDING
    assert covers(whole) and not covers(OPENING + ENDING[1:])
    assert not covers(whole.replace("Keep the user's intent", "Change the user's intent"))
    assert not covers(whole + ' in the form {"q": 1}')


def test_other_cases_than_those_of_the_exam_keep_it_in_shadow(env, tmp_path, caplog):
    e = env()
    (tmp_path / "cases.json").write_text(json.dumps(CASES).replace("pets", "e"))
    with TestClient(from_environment(e)) as c:
        assert start(c).status_code == 409 and look(c)[0]["stage"] == "shadow"
    assert "not those of its exam" in caplog.text


def test_anyone_in_the_app_can_stop_it_and_nobody_else(env):
    with TestClient(from_environment(env())) as c:
        start(c)
        assert look(c, OTHER) == []
        assert stop(c, OTHER, task="rewrite").status_code == 404
        assert stop(c, OTHER).json() == {"rolled_back": [], "slices": [], "not_written_yet": []}
        assert stop(c, BOSS).status_code == 401
        assert look(c)[0]["stage"] == "canary"
        done = stop(c).json()
        assert done["rolled_back"] == ["rewrite"] and done["slices"][0]["stage"] == "rolled_back"


@pytest.mark.parametrize(
    "body", [b"", b"{nope", b"[]", b"{}", b'{"tasks": "rewrite"}', b'{"task": null}', b'{"all": false}', b'{"all": 1}']
)
def test_an_unclear_stop_is_refused_and_stops_nothing(env, body):
    with TestClient(from_environment(env())) as c:
        start(c)
        r = c.post("/v1/slices/rollback", headers=APP, content=body)
        assert (r.status_code, look(c)[0]["stage"]) == (
            (200, "rolled_back") if body == b'{"all": 1}' else (400, "canary")
        )


def test_stopping_everything_leaves_a_watching_model_alone(env):
    with TestClient(from_environment(env())) as c:
        assert stop(c).json()["rolled_back"] == [] and look(c)[0]["stage"] == "shadow"
        assert start(c).status_code == 200


def test_a_restart_goes_on_where_it_was_and_never_undoes_a_rollback(env):
    with TestClient(from_environment(env())) as c:
        start(c)
    with TestClient(from_environment(env())) as c:
        assert (look(c)[0]["stage"], look(c)[0]["share"], len(look(c)[0]["history"])) == ("canary", 0.01, 1)
        stop(c, task="rewrite")
    other = env(card(weights="sha256:new", model="rewrite-new"), model="rewrite-new")
    with TestClient(from_environment(other)) as c:  # a new model starts from nothing
        assert look(c)[0]["stage"] == "shadow" and look(c)[0]["history"] == []
        assert start(c, card_hash=card(weights="sha256:new", model="rewrite-new")["hash"]).status_code == 200
    with TestClient(from_environment(env())) as c:  # and putting the old one back doesn't bring it back
        assert look(c)[0]["stage"] == "rolled_back"
        assert start(c).status_code == 409


ROW = {"slice": "documind/web/rewrite", "student": MODEL, "card": card()["hash"], "at": 1, "share": 0.01, "why": "x"}


def record(tmp_path, *lines):
    path = tmp_path / "rollouts.jsonl"
    path.write_text("\n".join(x if isinstance(x, str) else json.dumps(ROW | x) for x in lines))
    return Diary(path)


@pytest.mark.parametrize("damage", ['{"slice": "documind/web/rew', '{"slice": "documind/web/rewrite"}', "[]", "\x00"])
def test_a_damaged_record_means_shadow_until_the_next_start(env, tmp_path, damage):
    diary = record(tmp_path, {"stage": "canary"}, damage)
    (s,) = from_env(env())
    assert routes_for([s], diary).look(*KEY[:2])[0]["stage"] == Stage.SHADOW
    diary.add(s, Event(2.0, Stage.CANARY, 0.01, "approved"))
    assert routes_for([s], Diary(tmp_path / "rollouts.jsonl")).look(*KEY[:2])[0]["stage"] == Stage.CANARY


def test_damage_does_not_hide_a_rollback(env, tmp_path):
    diary = record(tmp_path, {"stage": "canary"}, {"stage": "rolled_back", "share": 0}, "{", {"stage": "canary"})
    assert routes_for(from_env(env()), diary).look(*KEY[:2])[0]["stage"] == Stage.ROLLED_BACK


def test_a_record_with_a_step_that_no_longer_exists_means_shadow(env, tmp_path):
    found = routes_for(from_env(env()), record(tmp_path, {"stage": "canary", "share": 0.33})).look(*KEY[:2])[0]
    assert (found["stage"], found["share"], found["history"]) == (Stage.SHADOW, 0.0, [])


def test_nothing_starts_when_it_cannot_be_written_down(env, tmp_path):
    with TestClient(from_environment(env(DISTILL_ROLLOUTS=str(tmp_path)))) as c:  # a folder, not a file
        assert start(c).status_code == 503 and look(c)[0]["stage"] == "shadow"


def test_a_stop_while_the_start_is_being_written_down_counts(env, monkeypatch):
    writing, go = threading.Event(), threading.Event()
    write = Diary._write

    def slowly(self, path, last=None):
        writing.set()
        assert go.wait(10)
        write(self, path, last)

    monkeypatch.setattr(Diary, "_write", slowly)
    with TestClient(from_environment(env())) as c:
        starting = threading.Thread(target=start, args=(c,))
        starting.start()
        assert writing.wait(10)
        assert stop(c).json()["rolled_back"] == ["rewrite"]
        go.set()
        starting.join()
        (row,) = look(c)
        assert row["stage"] == "rolled_back" and row["history"][-1]["why"] == "asked for by hand"


def test_nothing_starts_on_a_full_disk_and_it_can_be_tried_again(env, tmp_path, full_disk):
    with TestClient(from_environment(env())) as c:
        with full_disk():
            assert start(c).status_code == 503 and look(c)[0]["stage"] == "shadow"
        assert (tmp_path / "rollouts.jsonl").read_bytes() == b""  # not half a line either
        assert start(c).status_code == 200 and look(c)[0]["stage"] == "canary"
    assert len((tmp_path / "rollouts.jsonl").read_text().splitlines()) == 1


def test_a_rollback_on_a_full_disk_says_so_and_is_written_when_the_server_stops(env, tmp_path, full_disk):
    with TestClient(from_environment(env())) as c:
        start(c)
        with full_disk():
            said = stop(c, task="rewrite").json()
            assert said["rolled_back"] == ["rewrite"] and said["not_written_yet"] == ["rewrite"]
        assert c.get("/v1/slices", headers=APP).json()["not_written_yet"] == ["rewrite"]
        assert c.get("/v1/slices", headers=OTHER).json()["not_written_yet"] == []
    with TestClient(from_environment(env())) as c:
        assert look(c)[0]["stage"] == "rolled_back"


@pytest.mark.parametrize("what", ["a rollback", "a start"])
def test_a_disk_that_hangs_holds_up_nobody(env, monkeypatch, what):
    """A network disk can stop answering for minutes without an error. Whoever waits for it then must not be the one
    thread that serves every request."""
    hangs, back = threading.Event(), threading.Event()

    def fsync(fd):
        hangs.set()
        assert back.wait(20)

    with TestClient(from_environment(env())) as c:
        if what == "a rollback":
            start(c)
        monkeypatch.setattr(os, "fsync", fsync)
        order = threading.Thread(target=(stop if what == "a rollback" else start), args=(c,))
        order.start()
        try:
            assert hangs.wait(5)
            began = time.perf_counter()
            threads = [threading.Thread(target=look, args=(c,), daemon=True) for _ in range(5)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(3)
            assert time.perf_counter() - began < 2, "the others waited for the disk"
            if what == "a rollback":  # it stands, and says that it isn't on the disk yet
                order.join(5)
                said = c.get("/v1/slices", headers=APP).json()
                assert (said["slices"][0]["stage"], said["not_written_yet"]) == ("rolled_back", ["rewrite"])
            else:  # not made before it is written, and one is enough to wait for
                assert look(c)[0]["stage"] == "shadow" and start(c).status_code == 409
        finally:
            back.set()
            order.join(5)
        assert look(c)[0]["stage"] == ("rolled_back" if what == "a rollback" else "canary")
    with TestClient(from_environment(env())) as c:
        assert look(c)[0]["stage"] == ("rolled_back" if what == "a rollback" else "canary")


@pytest.fixture
def full_disk(monkeypatch):
    """Opening works, and so does cutting short. Half of what is written still fits."""

    class Full(io.FileIO):
        def write(self, data):
            super().write(data[: len(data) // 2])
            raise OSError(errno.ENOSPC, "no space left")

    @contextlib.contextmanager
    def full():
        with monkeypatch.context() as m:
            m.setattr(Path, "open", lambda self, mode, buffering: Full(self, mode.replace("b", "")))
            yield

    return full


@pytest.mark.parametrize(
    "body", [b"[" * 200_000, b'{"all": true, "x": "' + b"x" * 20_000 + b'"}'], ids=["deep", "long"]
)
def test_an_order_nobody_would_send_is_refused(env, body):
    with TestClient(from_environment(env())) as c:
        start(c)
        assert c.post("/v1/slices/rollback", headers=APP, content=body).status_code == 400
        assert look(c)[0]["stage"] == "canary"


def test_a_rollback_that_cannot_be_written_happens_and_is_written_later(env, tmp_path, caplog):
    diary = Diary(tmp_path / "rollouts.jsonl")
    slices = from_env(env())
    routes = routes_for(slices, diary)
    routes.start(KEY, 1.0, card()["hash"])
    diary._path = tmp_path  # the disk is gone
    routes.roll_back(KEY, 2.0, "asked for by hand")
    assert "could not be written down yet" in caplog.text
    assert routes.look(*KEY[:2])[0]["stage"] == Stage.ROLLED_BACK
    diary._path = tmp_path / "rollouts.jsonl"
    assert [e.stage for e in diary.moves(slices[0])] == [Stage.CANARY]
    diary.catch_up()
    diary.catch_up()  # once only
    assert [e.stage for e in diary.moves(slices[0])] == [Stage.CANARY, Stage.ROLLED_BACK]
    assert len((tmp_path / "rollouts.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize(
    "bad",
    [
        card("reject"),
        card() | {"answer": "promote!"},
        card(task="verify"),
        card(app="other"),
        card(model="rewrite-other"),
        card(opening="Rewrite"),
        card(reads={"question": {"text": [1, 400]}}),
        card(slow_s=5.0),  # the time limit is no longer: nothing could ever be slow
        card(cases="none.json"),
        {"answer": "promote"},
        [],
    ],
    ids="no changed task app model opening reads slow cases bare list".split(),
)
def test_a_card_that_says_no_or_is_about_something_else_keeps_it_in_shadow(env, bad):
    with TestClient(from_environment(env(bad))) as c:
        for h in (bad.get("hash") if isinstance(bad, dict) else None, "None", "sha256:x"):
            assert start(c, card_hash=h or "null").status_code == 409
        assert look(c)[0]["stage"] == "shadow"


def test_a_missing_card_does_not_stop_the_server(env, caplog):
    with TestClient(from_environment(env(slice_={"card": "gone.json"}))) as c:
        assert look(c)[0]["stage"] == "shadow" and "gone.json" in caplog.text


def test_settings_that_would_be_unsafe_stop_the_server(env):
    with pytest.raises(ValueError, match="an app holds the approver's key"):
        from_environment(env(DISTILL_APPROVER_KEY="dk"))
    for name in ("DISTILL_READERS", "DISTILL_TRAINERS"):
        listed = {name: json.dumps([{"tenant": "documind", "app": "web", "key_env": "X"}])}
        with pytest.raises(ValueError, match="holds the approver's key"):
            from_environment(env(X="boss", **listed))
        for shown in ("S", "G"):  # to the small model's server, or to the provider
            with pytest.raises(ValueError, match="sent to a model's server"):
                from_environment(env(X="key", **{shown: "key"}, **listed))
    with pytest.raises(ValueError, match="sent to a model's server"):
        from_environment(env(S="boss"))
    with pytest.raises(ValueError, match="one key twice"):
        from_environment(env(K2="dk"))
    e = env()
    with pytest.raises(ValueError, match="twice"):
        from_env(e | {"DISTILL_SLICES": json.dumps(json.loads(e["DISTILL_SLICES"]) * 2)})
    with pytest.raises(ValueError, match="what its app reads"):
        from_env(env(slice_={"reads": {}}))
    with pytest.raises(ValueError, match="begin with"):
        from_env(env(slice_={"opening": " "}))
    with TestClient(from_environment(env(DISTILL_APPROVER_KEY=""))) as c:
        assert start(c).status_code == 503


def test_the_webhook_hears_of_every_move(env, monkeypatch):
    said = []
    monkeypatch.setattr(httpx.Client, "post", lambda self, url, json: said.append(json["text"]) or httpx.Response(200))
    with TestClient(from_environment(env(DISTILL_WEBHOOK="http://hook/secret"))) as c:
        start(c)
        stop(c)
    assert any("1% of the calls" in t and "(approved)" in t for t in said)
    assert any("asked for by hand" in t for t in said)


def test_the_time_a_model_learnt_from_is_watched_from_the_servers_own_records(env, tmp_path, monkeypatch):
    watched = []
    monkeypatch.setattr("distill_control.drift.Drift.keep_going", lambda self: watched.append(self))
    learnt = {"learnt": ["2026-11-01", "2026-11-29"]}
    (s,) = from_env(env(slice_=learnt))
    assert s.learnt == (1793491200.0, 1793491200.0 + 28 * 86400)
    with TestClient(from_environment(env(slice_=learnt, DISTILL_DB=str(tmp_path / "t.duckdb")))) as c:
        assert look(c)[0]["stage"] == "shadow" and len(watched) == 1
    with TestClient(from_environment(env(DISTILL_DB=str(tmp_path / "t.duckdb")))):
        assert len(watched) == 1  # nothing to compare with
    with pytest.raises(ValueError, match="DISTILL_DB"):
        from_environment(env(slice_=learnt))
    with pytest.raises(ValueError, match="before it ends"):
        from_env(env(slice_={"learnt": ["2026-11-29", "2026-11-01"]}))
