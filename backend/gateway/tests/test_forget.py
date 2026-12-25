import json

import pytest
from distill_core.store import Scrubbed, TraceStore
from fastapi.testclient import TestClient

AUTH = {"Authorization": "Bearer dk_test"}
KEEP = {"X-Distill-Capture": "content"}


def scrub(run, request, reply):
    return Scrubbed("a", "a", ()), Scrubbed("b", "b", ())


@pytest.fixture
def store(tmp_path):
    s = TraceStore(tmp_path / "t.duckdb", scrub)
    yield s
    s.close()


@pytest.fixture
def client(make_gateway, store, upstream, recorded):
    upstream.state.playing = next(r for r in recorded if r["id"] == "openai/gpt-oss-20b:plain")
    app = make_gateway(sink=store, forget=store.delete)
    with TestClient(app) as c:
        c.capture = app.state.capture
        yield c


def ask(client, user="u1", conversation="c1", sources="d1"):
    links = {"X-Distill-User": user, "X-Distill-Conversation": conversation, "X-Distill-Sources": sources}
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    before = client.capture.written
    assert client.post("/v1/chat/completions", content=body, headers=AUTH | KEEP | links).status_code == 200
    while client.capture.written == before:
        pass


def forget(client, headers=AUTH, **body):
    return client.post("/v1/forget", json=body, headers=headers)


@pytest.mark.parametrize(("kind", "raw"), [("user", "u1"), ("conversation", "c1"), ("source", "d1")])
def test_deleting_in_the_app_empties_the_training_data(client, store, kind, raw):
    ask(client)
    ask(client, "u2", "c2", "d2, d3")
    assert len(store.training_rows("documind")) == 2
    r = forget(client, kind=kind, id=raw)
    assert (r.status_code, r.json()) == (200, {"removed": 1})
    assert len(store.training_rows("documind")) == 1


def test_one_of_several_sources_is_enough(client, store):
    ask(client, sources="d2,d3")
    assert forget(client, kind="source", id="d3").json() == {"removed": 1}
    assert store.training_rows("documind") == []


@pytest.mark.parametrize(
    "sent",
    ["Räume und हिन्दी.pdf".encode(), b"R%C3%A4ume%20und%20%E0%A4%B9%E0%A4%BF%E0%A4%A8%E0%A5%8D%E0%A4%A6%E0%A5%80.pdf"],
)
def test_an_id_in_any_alphabet_is_found_again(client, store, sent):
    ask(client, sources=sent)
    assert len(store.training_rows("documind")) == 1
    assert forget(client, kind="source", id="Räume und हिन्दी.pdf").json() == {"removed": 1}


def test_an_id_with_a_percent_sign_is_found_again(client, store):
    ask(client, user="50%25 off", conversation="100%")
    assert forget(client, kind="user", id="50%25 off").json() == {"removed": 1}


def test_a_deleted_conversation_stays_out(client, store):
    assert forget(client, kind="conversation", id="c1").json() == {"removed": 0}
    ask(client)
    assert store.training_rows("documind") == []


@pytest.mark.parametrize(
    "body", [{}, {"kind": "user"}, {"kind": "user", "id": " "}, {"kind": "run", "id": "x"}, {"kind": "user", "id": 3}]
)
def test_an_unclear_deletion_is_refused_not_ignored(client, body):
    assert forget(client, **body).status_code == 400


def test_only_a_known_key_may_delete(client, store):
    ask(client)
    assert forget(client, headers={"Authorization": "Bearer nope"}, kind="user", id="u1").status_code == 401
    assert len(store.training_rows("documind")) == 1


def test_a_deletion_that_did_not_happen_is_never_reported_as_done(make_gateway):
    def down(*_):
        raise OSError("disk")

    for forgetter in (None, down):
        with TestClient(make_gateway(forget=forgetter)) as c:
            assert forget(c, kind="user", id="u1").status_code == 503
