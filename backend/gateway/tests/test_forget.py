import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import pytest
from distill_core.store import Scrubbed, TraceStore
from distill_gateway.capture import Unclear, plain_id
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


def ask(client, user="u1", conversation="c1", sources="d1", kept=True, **more):
    links = {"X-Distill-User": user, "X-Distill-Conversation": conversation, "X-Distill-Sources": sources} | more
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    before = client.capture.written
    assert client.post("/v1/chat/completions", content=body, headers=AUTH | KEEP | links).status_code == 200
    end = time.monotonic() + 10
    while kept and client.capture.written == before:
        assert time.monotonic() < end, "it was never written"


def forget(client, headers=AUTH, **body):
    return client.post("/v1/forget", content=json.dumps(body), headers=headers)


@pytest.mark.parametrize(("kind", "raw"), [("user", "u1"), ("conversation", "c1"), ("source", "d1")])
def test_deleting_in_the_app_empties_the_training_data(client, store, kind, raw):
    ask(client)
    ask(client, "u2", "c2", "d2, d3")
    assert len(store.training_rows("documind")) == 2
    r = forget(client, kind=kind, id=raw)
    assert (r.status_code, r.json()) == (200, {"removed": 1})
    assert len(store.training_rows("documind")) == 1


@pytest.mark.parametrize("run", ["a1b2", "50%20 off", "x" * 200])
def test_one_run_by_the_letters_of_its_header(client, store, run):
    ask(client, **{"X-Distill-Run": run})
    ask(client, **{"X-Distill-Run": run})
    ask(client, **{"X-Distill-Run": "another"})
    assert forget(client, kind="run", id=run).json() == {"removed": 2}
    ask(client, **{"X-Distill-Run": run})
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


@pytest.mark.parametrize("sent", ["report%2520caf%C3%A9.pdf", "report%20caf%C3%A9.pdf", "report%20cafe%CC%81.pdf"])
@pytest.mark.parametrize("named", ["report%20café.pdf", "report café.pdf", "report cafe\u0301.pdf"])
def test_every_way_of_writing_an_id_finds_the_same_records(client, store, sent, named):
    ask(client, sources=sent)
    assert forget(client, kind="source", id=named).json() == {"removed": 1}


@pytest.mark.parametrize("header", ["user", "conversation", "sources"])
def test_an_id_in_an_unknown_encoding_keeps_nothing(client, store, header):
    ask(client, **{header: "M%FCller"}, kept=False)
    ask(client)
    assert len(store.training_rows("documind")) == 1
    r = forget(client, kind="user", id="M%FCller")
    assert r.status_code == 400 and "as it is" in r.text


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"kind": "user"},
        {"kind": "user", "id": " "},
        {"kind": "run", "id": ""},
        {"kind": "everything", "id": "web"},
        {"kind": "user", "id": 3},
        {"kind": "user", "id": "\ud83d"},
    ],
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


def test_a_list_may_go_on_in_a_second_header(client, store):
    lines = [("X-Distill-User", "u1"), ("X-Distill-Conversation", "c1")]
    lines += [("X-Distill-Sources", "d1"), ("X-Distill-Sources", "d2")]
    ask_with(client, lines)
    assert store.count("documind") == 1 and forget(client, kind="source", id="d2").json() == {"removed": 1}


@pytest.mark.parametrize(
    "twice", [("X-Distill-Capture", "off"), ("X-Distill-User", "u2"), ("X-Distill-Conversation", "c2")]
)
def test_a_header_that_says_two_things_keeps_nothing(client, store, twice):
    lines = [("X-Distill-User", "u1"), ("X-Distill-Conversation", "c1"), ("X-Distill-Sources", "d1"), twice]
    ask_with(client, lines)
    ask(client, user="someone else", conversation="another")  # whatever was sent before is written by now
    assert store.count("documind") == 1


def ask_with(client, lines):
    headers = [*AUTH.items(), *KEEP.items(), *lines]
    assert client.post("/v1/chat/completions", json={"messages": []}, headers=headers).status_code == 200
    while client.capture.stats()["waiting"]:
        pass


def test_deletions_wait_for_each_other_and_for_nobody_else(make_gateway):
    seen, at_once = [], []

    def slow(tenant, kind, code):
        seen.append(threading.current_thread().name)
        at_once.append(1)
        assert len(at_once) == 1
        time.sleep(0.01)
        at_once.pop()
        return 1

    with TestClient(make_gateway(forget=slow)) as c, ThreadPoolExecutor(20) as many:
        replies = list(many.map(lambda n: forget(c, kind="user", id=str(n)).status_code, range(40)))
    assert replies == [200] * 40 and set(seen) == {"forget_0"}


def test_an_order_to_delete_is_short(client):
    body = json.dumps({"kind": "user", "id": "u1", "more": "x" * 80_000})
    assert client.post("/v1/forget", content=body, headers=AUTH).status_code == 400


LONG = "https://files.example/doc?signature=" + "aé" * 2_400


def test_a_long_id_is_kept_and_found_again_and_a_longer_one_is_not_kept(client, store):
    """The signed address of a file is a usual id for a document."""
    ask(client, sources=quote(LONG, safe=""))
    assert len(store.training_rows("documind")) == 1
    assert forget(client, kind="source", id=LONG).json() == {"removed": 1}
    ask(client, sources=quote(LONG * 2, safe=""), kept=False)
    ask(client, "u2")
    assert store.count("documind") == 1
    r = forget(client, kind="source", id=LONG * 2)
    assert r.status_code == 400 and "5,000 letters" in r.text


@pytest.mark.parametrize("raw", ["%" + "25" * 25_000, "%" + "25" * 5_000 + "41", "%41" * 20_000])
def test_an_id_that_takes_long_to_read_is_refused_at_once(raw):
    """Everybody else's calls wait while it is read."""
    began = time.perf_counter()
    with pytest.raises(Unclear):
        plain_id(raw)
    assert time.perf_counter() - began < 0.5


def test_no_address_is_sent_on_to_another(client):
    """Behind a proxy that speaks https, the new address would begin with http://."""
    for path in ("/v1/forget/", "/v1/health/", "/v1/chat/completions/"):
        assert client.post(path, content=b"{}", headers=AUTH, follow_redirects=False).status_code == 404
