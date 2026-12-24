"""The whole path in one process: a request in, scrubbed and stitched records out, deletions honoured."""

import json
import re
import time

import duckdb
import httpx
import pytest
from distill_control.server import build, from_environment, keep_purging
from distill_core.events import Keep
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
