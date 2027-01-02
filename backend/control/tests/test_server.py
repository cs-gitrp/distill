"""The whole path in one process: a request in, scrubbed and stitched records out, deletions honoured."""

import gc
import json
import re
import time

import duckdb
import httpx
import pytest
from distill_control.server import build, from_environment, keep_purging, put_away
from distill_core.events import CaptureEvent, Keep
from distill_core.store import DAY, TraceStore
from distill_gateway.config import App, Settings, key_digest
from fastapi.testclient import TestClient

HEADERS = {
    "Authorization": "Bearer dk_test", "X-Distill-Capture": "content", "X-Distill-User": "u1",
    "X-Distill-Conversation": "c1", "X-Distill-Sources": "d1",
}  # fmt: skip
SETTINGS = Settings(
    apps={key_digest("dk_test"): App("documind", "web", "http://up/v1", "k", Keep.CONTENT)}, code_key=b"k" * 32
)


def names(text):
    return [m.span() for m in re.finditer("Asha Kulkarni", text)]


def upstream(request):
    asked = json.loads(request.content)["messages"][-1]["content"]
    said = json.dumps({"q": ["what rent does the tenant owe"]}) if "Plan" in asked else "Asha Kulkarni owes two months."
    body = json.dumps({"choices": [{"message": {"content": said}, "finish_reason": "stop"}]}).encode()

    async def chunks():
        yield body

    return httpx.Response(200, headers={"content-type": "application/json"}, content=chunks())


@pytest.fixture
def server(tmp_path):
    def make(finder=names):
        client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        return build(SETTINGS, str(tmp_path / "t.duckdb"), finder, client)

    return make


def ask(client, *prompts):
    for p in prompts:
        before = client.app.state.capture.written
        r = client.post("/v1/chat/completions", headers=HEADERS, json={"messages": [{"role": "user", "content": p}]})
        assert r.status_code == 200
        until(lambda before=before: client.app.state.capture.written > before)
    until(lambda: not client.app.state.capture.stats()["texts_waiting"])


def until(done, seconds=5):
    end = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def rows(tmp_path, sql):
    with duckdb.connect(str(tmp_path / "t.duckdb")) as db:
        return db.execute(sql).fetchall()


PROMPTS = (
    "Plan searches for: what does Asha Kulkarni owe",
    "Answer from the passages.\nWhat rent does the tenant owe\nCall 98765 43210",
)


def test_one_question_becomes_one_scrubbed_run(server, tmp_path):
    with TestClient(server()) as c:
        ask(c, *PROMPTS)
    assert rows(tmp_path, "SELECT count(*), count(DISTINCT run_id) FROM requests") == [(2, 1)]
    text = str(rows(tmp_path, "SELECT display, train FROM texts"))
    assert "<PERSON_" in text and "<PHONE_" in text
    assert "Asha" not in text and "98765" not in text
    # the same person has the same stand-in in both calls: the run was known before scrubbing
    assert len(set(re.findall(r"<PERSON_\w+>", text))) == 1


def test_a_deletion_reaches_the_store(server):
    with TestClient(server()) as c:
        ask(c, *PROMPTS)
        assert c.post("/v1/forget", headers=HEADERS, json={"kind": "source", "id": "d1"}).json() == {"removed": 2}


def test_without_a_name_finder_no_text_is_kept(server, tmp_path):
    with TestClient(server(finder=None)) as c:
        ask(c, *PROMPTS)
    assert rows(tmp_path, "SELECT (SELECT count(*) FROM requests), (SELECT count(*) FROM texts)") == [(2, 0)]


def test_old_records_are_purged_at_start_and_again_even_after_a_failure():
    calls = []

    def purge():
        calls.append(1)
        if len(calls) == 1:
            raise OSError("disk")
        return 1

    keep_purging(purge, 0.01)
    until(lambda: len(calls) >= 3)


def test_nothing_is_recorded_unless_a_store_is_named():
    app = {"tenant": "t", "name": "a", "key_env": "K", "upstream": "groq", "upstream_key_env": "G"}
    env = {
        "DISTILL_APPS": json.dumps([app]),
        "K": "dk", "G": "g", "DISTILL_CODE_KEY": "x" * 32,
    }  # fmt: skip
    with TestClient(from_environment(env)) as c:
        assert c.get("/v1/health").json()["ok"]
        r = c.post("/v1/forget", headers={"Authorization": "Bearer dk"}, json={"kind": "user", "id": "u"})
        assert r.status_code == 503


def test_the_collector_has_next_to_nothing_to_look_through_once_the_server_is_up():
    """It looks at all of it while nobody is served. Everything that is imported is some hundred thousand objects."""
    gc.unfreeze()
    try:
        from_environment({"DISTILL_CODE_KEY": "x" * 32})
        assert len(gc.get_objects()) < 5_000 < gc.get_freeze_count()
    finally:
        gc.unfreeze()


def test_records_can_be_kept_shorter_and_never_longer(tmp_path):
    db = str(tmp_path / "t.duckdb")
    env = {"DISTILL_CODE_KEY": "x" * 32, "DISTILL_DB": db}
    month_ago = TraceStore(db, clock=lambda: time.time() - 31 * DAY)
    old = CaptureEvent(
        "r1", "t", "a", time.time() - 31 * DAY, "e", "m", "original", 200, False, True, 1, 1, 1, 1, Keep.METADATA
    )
    month_ago.write([old])
    month_ago.close()

    def left():
        with duckdb.connect(db, read_only=True) as c:
            return c.execute("SELECT count(*) FROM requests").fetchone()[0]

    for days, kept in (("", 1), ("30", 0)):
        with TestClient(from_environment(env | {"DISTILL_KEEP_DAYS": days})):
            time.sleep(0.3)  # purging runs beside the server, at once
        assert left() == kept
    for days in ("91", "0", "nan"):
        with pytest.raises(ValueError):
            from_environment(env | {"DISTILL_KEEP_DAYS": days})


def test_a_damaged_store_stops_the_recording_and_not_the_requests(server, tmp_path):
    (tmp_path / "t.duckdb").write_bytes(b"not a store")
    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    with TestClient(build(SETTINGS, str(tmp_path / "t.duckdb"), names, client, wait_for_store_s=0.1)) as c:
        body = {"messages": [{"role": "user", "content": "hi"}]}
        assert c.post("/v1/chat/completions", headers=HEADERS, json=body).status_code == 200
        assert c.post("/v1/forget", headers=HEADERS, json={"kind": "user", "id": "u1"}).status_code == 503
        assert c.get("/v1/health").json()["store"] is False
    assert (tmp_path / "t.duckdb").read_bytes() == b"not a store"  # it may say what was deleted


def test_one_job_that_fails_at_the_end_does_not_keep_the_others_from_being_done(caplog):
    done = []

    def full():
        raise OSError("disk")

    put_away([full, lambda: done.append(1)])
    assert done == [1] and "full failed (OSError)" in caplog.text
