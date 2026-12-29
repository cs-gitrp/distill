"""Reading recorded runs back, and hearing how they went."""

import json
from pathlib import Path
from urllib.parse import quote

import httpx
import pytest
from distill_control.runs import Prices, prices_from, readers_from, told
from distill_control.server import build
from distill_core.events import CaptureEvent, Keep, Links
from distill_core.store import DAY, Scrubbed, TraceStore
from distill_gateway.config import App, Settings, key_digest
from fastapi.testclient import TestClient

APP = App("documind", "web", "http://up/v1", "k", Keep.CONTENT)
SETTINGS = Settings({key_digest("dk_app"): APP, key_digest("dk_two"): App("documind", "two", "", "")}, b"k" * 32)
READERS = Settings({key_digest("rk_web"): App("documind", "web", "", "")}, b"")
READ, WRITE = {"Authorization": "Bearer rk_web"}, {"Authorization": "Bearer dk_app"}
PRICES = Prices({"big": (1.0, 2.0)}, 0.4)
NOW = 1_800_000_000.0


def shown(run, request, reply):
    """A scrubber that leaves the text alone, for display, and marks the training copy."""
    return Scrubbed(request.decode(), "TRAINING", ("PERSON",)), Scrubbed(reply.decode(), "TRAINING", ())


def call(n, run="run1", at=NOW, said=None, reply="ok", **changes):
    messages = said or [{"role": "user", "content": f"question {n}"}]
    answer = {"choices": [{"message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}]}
    values = {
        "request_id": f"r{n}", "tenant": "documind", "app": "web", "at": at + n, "endpoint": "chat/completions",
        "model": "big", "route": "original", "status": 200, "streamed": False, "completed": True, "total_ms": 500.0,
        "upstream_ms": 400.0, "overhead_ms": 0.1, "first_byte_ms": 1.0, "keep": Keep.CONTENT, "run_id": run,
        "task": "rewrite", "links": Links("u1", "c1", ("d1",)),
        "request_body": json.dumps({"model": "big", "messages": messages, "temperature": 0}).encode(),
        "response_body": json.dumps(answer).encode(),
        "usage_tail": b'"usage":{"prompt_tokens":1000,"completion_tokens":100}',
    }  # fmt: skip
    return CaptureEvent(**(values | changes))


@pytest.fixture
def clock():
    return [NOW + 100]


@pytest.fixture
def server(tmp_path, monkeypatch, clock):
    """The whole server over a store that is already filled, and that store."""
    made = []

    def make(*events, scrubber=shown, readers=READERS):
        store = TraceStore(tmp_path / "t.duckdb", scrubber, clock=lambda: clock[0])
        store.write(list(events))
        monkeypatch.setattr("distill_control.server.open_store", lambda *_: store)
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
        c = TestClient(build(SETTINGS, "x", None, client, readers=readers, prices=PRICES))
        c.__enter__()
        made.append(c)
        return c, store

    yield make
    for c in made:
        c.__exit__(None, None, None)


def test_a_run_reads_as_a_story(server):
    c, _ = server(call(1), call(2, task="answer", streamed=True, first_word_ms=120.0), call(9, run="other"))
    listed = c.get("/v1/runs", headers=READ).json()
    assert [r["id"] for r in listed["runs"]] == ["other", "run1"] and listed["next"] is None
    run = listed["runs"][1]
    assert (run["calls"], run["tasks"], run["by"], run["took_s"]) == (2, ["rewrite", "answer"], {"original": 2}, 1.5)
    assert (run["input_tokens"], run["with_text"], run["outcome"]) == (2000, 2, None)
    told_ = c.get("/v1/runs/run1", headers=READ).json()
    assert [s["task"] for s in told_["calls"]] == ["rewrite", "answer"]
    assert told_["calls"][1]["after_s"] == 1.0 and told_["calls"][1]["first_word_s"] == 0.12
    assert told_["provider_usd"] == pytest.approx(2 * (1000 * 1.0 + 100 * 2.0) / 1e6)
    assert told_["calls"][0]["reply"] == {"role": "assistant", "content": "ok", "finish_reason": "stop"}
    assert "TRAINING" not in json.dumps(told_)


@pytest.mark.parametrize(
    ("run", "said"), [("theirs", "told by the app"), ("s_r1", "worked out"), (None, "one call by itself")]
)
def test_who_put_the_calls_together(server, run, said):
    c, _ = server(call(1, run=run))
    (listed,) = c.get("/v1/runs", headers=READ).json()["runs"]
    assert listed["put_together"] == said == c.get(f"/v1/runs/{listed['id']}", headers=READ).json()["put_together"]


@pytest.mark.parametrize(
    ("links", "user", "conversation", "documents"),
    [(Links("u1", "c1", ("d1", "d2", "d1")), True, True, 2), (Links("u1", None, ()), True, False, 0)],
)
def test_a_call_shows_whether_the_app_said_whose_it_is_but_not_whose(server, links, user, conversation, documents):
    c, _ = server(call(1, links=links, keep=Keep.METADATA))
    answer = c.get("/v1/runs/run1", headers=READ)
    said = {"user": user, "conversation": conversation, "documents": documents}
    assert answer.json()["calls"][0]["said"] == said and "u1" not in answer.text and "d1" not in answer.text


def test_an_agents_loop_shows_each_message_once():
    question = {"role": "user", "content": "why?"}
    wants = {"role": "assistant", "content": "ok"}
    found = {"role": "tool", "tool_call_id": "1", "content": "page 4"}
    rows = []
    for n, said in enumerate(([question], [question, wants, found], [{"role": "user", "content": "new"}])):
        e = call(n, said=said)
        rows.append(
            {
                "id": e.request_id, "at": e.at, "task": None, "model": "big", "route": "original", "status": 200,
                "completed": True, "streamed": False, "total_ms": 1.0, "first_word_ms": None, "input_tokens": 1,
                "output_tokens": 1, "shadow_of": None, "no_text": None, "request": e.request_body.decode(),
                "reply": e.response_body.decode(), "request_tags": "[]", "reply_tags": "[]",
                "in_a_run": True, "of_user": True, "of_conversation": True, "documents": 0,
            }
        )  # fmt: skip
    steps = told("run1", rows, PRICES, NOW)["calls"]
    assert [s["request"]["repeats"] for s in steps] == [0, 2, 0]
    assert steps[1]["request"]["messages"] == [found]


def test_a_small_models_try_in_shadow_is_beside_the_call_it_copies_and_no_step(server):
    c, _ = server(call(1), call(2, at=NOW - 1, route="shadow:s1", shadow_of="r1", reply="from the small one"))
    (step,) = c.get("/v1/runs/run1", headers=READ).json()["calls"]
    (copy,) = step["copies"]
    assert copy["reply"]["content"] == "from the small one" and copy["small_model"] == "s1" and "request" not in copy
    assert c.get("/v1/runs", headers=READ).json()["runs"][0]["calls"] == 1


def test_who_answered_and_what_the_provider_charged(server):
    c, _ = server(call(1, route="student:s1"), call(2, route="escalated:s1"), call(3, route="cache"))
    run = c.get("/v1/runs/run1", headers=READ).json()
    assert [(s["by"], s["provider_usd"]) for s in run["calls"]] == [("small", 0), ("handed back", 0.0012), ("cache", 0)]


@pytest.mark.parametrize("missing", [{"usage_tail": b""}, {"model": "nobody has a price for this"}])
def test_a_total_with_an_unknown_part_is_unknown(server, missing):
    c, _ = server(call(1), call(2, **missing))
    run = c.get("/v1/runs/run1", headers=READ).json()
    assert run["provider_usd"] is None and run["calls"][0]["provider_usd"] is not None
    if "usage_tail" in missing:
        assert run["input_tokens"] is None
        assert c.get("/v1/runs", headers=READ).json()["runs"][0]["input_tokens"] is None


@pytest.mark.parametrize(
    ("changes", "scrubber", "why"),
    [
        ({"keep": Keep.METADATA}, shown, "counts only"),
        ({"status": 500}, shown, "no whole answer"),
        ({"completed": False}, shown, "no whole answer"),
        ({}, lambda *_: None, "not safely scrubbed"),
        ({}, None, "counts only"),
    ],
)
def test_a_call_without_text_says_why(server, changes, scrubber, why):
    c, _ = server(call(1, **changes), scrubber=scrubber)
    (step,) = c.get("/v1/runs/run1", headers=READ).json()["calls"]
    assert (step["no_text"], step["request"], step["reply"]) == (why, None, None)
    (run,) = c.get("/v1/runs", headers=READ).json()["runs"]
    assert run["with_text"] == 0 and run["failed"] == (why == "no whole answer")


def test_a_text_that_is_not_scrubbed_yet_says_so_and_one_that_never_will_be_too(server, clock):
    c, store = server()

    def why():
        return c.get("/v1/runs/run1", headers=READ).json()["calls"][0]["no_text"]

    (later,) = store.write_counts([call(1)])
    assert why() == "not scrubbed yet"
    clock[0] += 3700  # the server was stopped meanwhile, or had no room for it any more
    assert why() == "not scrubbed in time"
    store.add_text(later)
    assert why() is None


def test_only_the_reading_key_reads_and_only_its_own_app(server):
    c, _ = server(call(1), call(2, run="theirs", app="two"), call(3, run="far", tenant="another"))
    for path in ("/v1/runs", "/v1/runs/run1"):
        assert c.get(path).status_code == 401
        assert c.get(path, headers={"Authorization": "Bearer nobody"}).status_code == 401
        assert c.get(path, headers=WRITE).status_code == 403
    assert [r["id"] for r in c.get("/v1/runs", headers=READ).json()["runs"]] == ["run1"]
    for run in ("theirs", "far", "never"):
        assert c.get(f"/v1/runs/{run}", headers=READ).status_code == 404
    assert c.post("/v1/chat/completions", headers=READ, json={"messages": []}).status_code == 401


def test_without_a_reading_key_nobody_reads(server):
    c, _ = server(call(1), readers=None)
    assert c.get("/v1/runs", headers=WRITE).json()["error"]["code"] == "no_reader"


def test_pages_follow_each_other_without_a_gap_or_a_repeat(server):
    runs = [call(n, run=f"run{n}", at=NOW - n + (n % 3)) for n in range(1, 24)]  # many began at the same moment
    c, _ = server(*runs)
    seen, before = [], None
    while True:
        page = c.get("/v1/runs", headers=READ, params={"limit": 5} | ({"before": before} if before else {})).json()
        seen += [r["id"] for r in page["runs"]]
        if not (before := page["next"]):
            break
    assert len(seen) == 23 == len(set(seen))
    assert c.get("/v1/runs", headers=READ, params={"before": "x"}).status_code == 400
    assert len(c.get("/v1/runs", headers=READ, params={"limit": 0}).json()["runs"]) == 1


def test_the_list_can_be_asked_for_one_task(server):
    c, _ = server(call(1), call(2, run="run2", task="answer"), call(3, run="run3", task=None))
    assert [r["id"] for r in c.get("/v1/runs?task=answer", headers=READ).json()["runs"]] == ["run2"]
    assert c.get("/v1/runs?task=nothing", headers=READ).json()["runs"] == []


def test_a_call_that_belongs_to_no_run_stands_alone(server):
    c, _ = server(call(1, run=None))
    assert c.get("/v1/runs", headers=READ).json()["runs"][0]["id"] == "r1"
    assert len(c.get("/v1/runs/r1", headers=READ).json()["calls"]) == 1


def test_an_apps_own_run_id_may_hold_anything_a_header_can(server):
    odd = "team/7 run#1?x=2"  # no "%" in it: the test client, unlike a server, undoes that twice
    c, _ = server(call(1, run=odd))
    assert c.get("/v1/runs/" + quote(odd, safe=""), headers=READ).json()["id"] == odd


def test_the_board_counts_what_the_original_answered_and_nothing_else(server):
    c, _ = server(
        call(1), call(2, route="student:s1"), call(3, route="shadow:s1", shadow_of="r1"), call(4, status=500),
        call(5, route="escalated:s1"), call(6, route="cache"), call(7, app="two"), call(8, endpoint="embeddings"),
    )  # fmt: skip
    made = c.get("/v1/board", headers=READ).json()
    (job,) = made["jobs"]
    assert (made["calls"], job["name"], job["calls"], job["models"]) == (2, "rewrite", 2, {"big": 2})
    assert job["usd"] == pytest.approx(0.0024) and "TRAINING" not in json.dumps(made)
    assert c.get("/v1/board", headers=WRITE).status_code == 403


def test_calls_without_a_name_reach_the_board_by_their_wording(server):
    rules = "Decide whether the message below is friendly or angry and answer with one word only"
    said = [{"role": "user", "content": rules}]
    text = json.dumps({"messages": said})
    c, _ = server(
        *(call(n, run=f"run{n}", task=None, links=Links(f"u{n}")) for n in range(1, 7)),
        scrubber=lambda *_: (Scrubbed("{}", text, ()), Scrubbed("{}", "{}", ())),
    )
    made = c.get("/v1/board", headers=READ).json()
    assert [(j["name"], j["named_by_the_app"], j["calls"], j["repeats"]) for j in made["jobs"]] == [
        ("1", False, 6, 5 / 6)
    ]
    assert made["jobs"][0]["touches"] == {"kinds": {}, "said_by": "words", "looks_like": {}}


def test_the_board_says_what_a_job_touches_from_the_apps_own_words(server, monkeypatch):
    refund = {"type": "function", "function": {"name": "refund_order", "description": "", "parameters": {}}}
    text = json.dumps({"messages": [{"role": "user", "content": "hi"}], "tools": [refund]})
    c, _ = server(
        *(call(n, run=f"run{n}", links=Links(f"u{n}")) for n in range(1, 4)),
        scrubber=lambda *_: (Scrubbed("{}", text, ()), Scrubbed("{}", "{}", ())),
    )
    (job,) = c.get("/v1/board", headers=READ).json()["jobs"]
    assert job["touches"]["kinds"] == {"money": "its tool refund_order (refund)"}


def test_one_odd_request_takes_neither_the_board_nor_its_run_away(server):
    odd = {"type": "function", "function": {}}
    text = json.dumps({"messages": [{"role": "user", "content": "hi"}], "tools": [odd, None]})
    answer = json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})
    c, _ = server(
        *(call(n, run=f"run{n}", task=None if n < 4 else "x", links=Links(f"u{n}")) for n in range(1, 7)),
        scrubber=lambda *_: (Scrubbed(text, text, ()), Scrubbed(answer, answer, ())),
    )
    assert c.get("/v1/board", headers=READ).json()["calls"] == 6
    assert c.get("/v1/runs/run1", headers=READ).json()["calls"][0]["request"]["tools"] == [""]


def test_the_price_list_we_keep_can_be_read():
    listed = json.loads((Path(__file__).resolve().parents[3] / "config" / "prices.json").read_text(encoding="utf-8"))
    prices = prices_from(listed)
    assert prices.models["openai/gpt-oss-20b"][0] > 0 and prices.machine_usd_per_hour


def test_how_a_run_went(server):
    c, _ = server(call(1))
    told_ = {"success": False, "score": 0.25, "thumbs": "down", "event": "ticket_reopened"}
    assert c.post("/v1/runs/run1/outcome", headers=WRITE, json={"success": True}).json() == {"noted": ["success"]}
    c.post("/v1/runs/run1/outcome", headers=WRITE, json=told_)  # the last word counts
    assert c.get("/v1/runs/run1", headers=READ).json()["outcome"] == told_
    assert c.get("/v1/runs", headers=READ).json()["runs"][0]["outcome"] == told_
    # word of a run that hasn't arrived yet isn't refused, and another app's run of the same name isn't touched
    assert c.post("/v1/runs/later/outcome", headers=WRITE, json={"success": True}).status_code == 200
    c.post("/v1/runs/run1/outcome", headers={"Authorization": "Bearer dk_two"}, json={"success": True})
    assert c.get("/v1/runs/run1", headers=READ).json()["outcome"] == told_


@pytest.mark.parametrize(
    "said",
    [{}, [], None, {"note": "Asha was angry"}, {"event": "Asha was angry"}, {"score": 2}, {"score": True},
     {"success": "yes"}, {"thumbs": "sideways"}, {"success": True, "more": 1}],
)  # fmt: skip
def test_an_outcome_has_no_room_for_somebodys_words(server, said):
    c, store = server(call(1))
    assert c.post("/v1/runs/run1/outcome", headers=WRITE, json=said).status_code == 400
    assert store.outcome("documind", "web", "run1") == {}


def test_only_the_app_itself_says_how_its_run_went(server):
    c, _ = server(call(1))
    assert c.post("/v1/runs/run1/outcome", headers=READ, json={"success": True}).status_code == 401


@pytest.mark.parametrize(("kind", "code"), [("user", "u1"), ("conversation", "c1"), ("source", "d1"), ("run", "run1")])
def test_a_deletion_takes_the_outcome_too_and_late_word_is_refused(server, kind, code):
    c, store = server(call(1))
    c.post("/v1/runs/run1/outcome", headers=WRITE, json={"success": True})
    store.delete("documind", kind, code)
    assert store.outcome("documind", "web", "run1") == {}
    assert c.post("/v1/runs/run1/outcome", headers=WRITE, json={"success": True}).status_code == 410
    assert c.get("/v1/runs/run1", headers=READ).status_code == 404
    assert c.get("/v1/runs", headers=READ).json()["runs"] == []


def test_nothing_is_read_past_its_keeping_time(server, clock):
    c, store = server(call(1))
    c.post("/v1/runs/run1/outcome", headers=WRITE, json={"success": True})
    clock[0] += 91 * DAY
    assert c.get("/v1/runs/run1", headers=READ).status_code == 404
    assert c.get("/v1/runs", headers=READ).json()["runs"] == []
    store.purge()
    assert store.outcome("documind", "web", "run1") == {}


def test_reading_keys_come_from_the_environment():
    row = {"tenant": "documind", "app": "web", "key_env": "R"}
    env = {"DISTILL_READERS": json.dumps([row]), "R": "rk"}
    assert readers_from(env, SETTINGS).app_for("Bearer rk").name == "web"
    assert readers_from({}, SETTINGS).apps == {}
    with pytest.raises(ValueError, match="holds a key of DISTILL_READERS"):
        readers_from(env | {"R": "dk_app"}, SETTINGS)
    with pytest.raises(ValueError, match="isn't there"):
        readers_from(env | {"DISTILL_READERS": json.dumps([row | {"app": "typo"}])}, SETTINGS)
    with pytest.raises(ValueError, match="one key twice"):
        readers_from(env | {"DISTILL_READERS": json.dumps([row, row])}, SETTINGS)
    with pytest.raises(ValueError, match="R is not set"):
        readers_from({"DISTILL_READERS": json.dumps([row])}, SETTINGS)
