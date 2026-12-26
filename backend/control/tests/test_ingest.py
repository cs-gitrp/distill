"""Taking in the calls an app has already made. Every conversation here is made up."""

import json
import re
import socket
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from distill_control import ingest
from distill_control.ingest import MOST_BYTES, MOST_CALLS, Stitchers
from distill_control.runs import Prices
from distill_control.server import build
from distill_core.events import CaptureEvent, Keep, Links
from distill_core.store import TraceStore
from distill_gateway.config import App, Settings, key_digest
from fastapi.testclient import TestClient
from test_whole_path import serve

PEOPLE = re.compile("Asha Kulkarni|Rohan Mehta")
DAY = timedelta(days=1)


def key(name):
    return {"Authorization": f"Bearer {name}", "Content-Type": "application/x-ndjson"}


APPS = {
    "dk_web": App("documind", "web", "http://up/v1", "k", Keep.CONTENT),
    "dk_two": App("documind", "two", "http://up/v1", "k", Keep.CONTENT),
    "dk_counts": App("documind", "counts", "http://up/v1", "k", Keep.METADATA),
    "dk_off": App("documind", "off", "http://up/v1", "k", Keep.OFF),
    "dk_open": App("documind", "open", "http://up/v1", "k", Keep.CONTENT, explicit_content=False),
}
SETTINGS = Settings({key_digest(k): a for k, a in APPS.items()}, b"k" * 32)
READERS = Settings({key_digest(f"rk_{a.name}"): App(a.tenant, a.name, "", "") for a in APPS.values()}, b"")


def names(text):
    return [m.span() for m in PEOPLE.finditer(text)]


def ago(**time_):
    return (datetime.now(UTC) - timedelta(**time_)).isoformat()


def call(n, said="What does the lease say about pets?", reply="Pets need a written yes.", **changes):
    line = {
        "id": f"call-{n}", "at": ago(days=2, seconds=-n),
        "request": {"model": "big", "messages": [{"role": "user", "content": said}]},
        "response": {"choices": [{"message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 1000, "completion_tokens": 100}},
        "user": "u1", "conversation": "c1", "sources": ["d1"], "total_ms": 800,
    }  # fmt: skip
    return {k: v for k, v in (line | changes).items() if v is not ...}


def lines(*calls):
    return "\n".join(c if isinstance(c, str) else json.dumps(c, ensure_ascii=False) for c in calls).encode()


@pytest.fixture
def db(tmp_path):
    return tmp_path / "t.duckdb"


def whole_server(db):
    """The gateway, the scrubber and the store, with a stand-in provider."""
    upstream = httpx.MockTransport(lambda r: httpx.Response(200, json=call(0)["response"]))
    prices = Prices({"big": (1.0, 2.0)}, 0.4)
    return build(SETTINGS, str(db), names, httpx.AsyncClient(transport=upstream), readers=READERS, prices=prices)


@contextmanager
def running(db):
    with TestClient(whole_server(db)) as c:
        c.add = lambda *calls, app="web", **headers: c.post(
            "/v1/ingest/jsonl", content=lines(*calls), headers=key(f"dk_{app}") | headers
        )
        c.read = lambda path, app="web": c.get(path, headers=key(f"rk_{app}")).json()
        yield c


@pytest.fixture
def server(db):
    with running(db) as c:
        yield c


def on_disk(db, text):
    return any(text in f.read_bytes() for f in db.parent.iterdir())


def refused(answer):
    return {r["line"]: r["why"] for r in answer.json()["refused"]}


def test_history_becomes_runs_with_tags_instead_of_names(server):
    ask = {"role": "user", "content": "Asha Kulkarni asks: may she keep a dog?"}
    wants = {"role": "assistant", "content": "Yes, with a written yes from Rohan Mehta."}
    more = {"role": "tool", "tool_call_id": "1", "content": "page 4"}
    r = server.add(
        call(1, ask["content"], wants["content"], task="answer"),
        call(2, request={"model": "big", "messages": [ask, wants, more]}, task="check"),
        call(3, "Something else entirely", conversation="c2", run="their-own", task="answer", total_ms=...),
    )
    assert r.status_code == 200
    assert r.json() == {"kept": 3, "without_text": 0, "already_here": 0, "refused": [], "more_refused": 0}
    told, first = server.read("/v1/runs")["runs"]
    assert (told["id"], told["took_s"], told["put_together"]) == ("their-own", None, "told by the app")
    assert (first["calls"], first["tasks"], first["by"], first["took_s"]) == (
        2,
        ["answer", "check"],
        {"original": 2},
        1.8,
    )
    run = server.read(f"/v1/runs/{first['id']}")
    assert run["provider_usd"] == pytest.approx(2 * 0.0012) and run["calls"][1]["request"]["repeats"] == 2
    assert "Asha" not in json.dumps(run) and "<PERSON_" in run["calls"][0]["request"]["messages"][0]["content"]
    jobs = server.read("/v1/board")["jobs"]
    assert {j["name"]: (j["calls"], j["with_text"]) for j in jobs} == {"answer": (2, 2), "check": (1, 1)}


def test_the_same_file_twice_adds_nothing(server):
    history = [call(n, conversation=f"c{n}") for n in range(5)]
    assert server.add(*history).json()["kept"] == 5
    before = server.read("/v1/runs")
    again = server.add(*history, history[0], call(9, conversation="c9")).json()
    assert (again["kept"], again["already_here"]) == (1, 6)
    assert server.read("/v1/runs")["runs"][-5:] == before["runs"][-5:]
    assert server.add(*history, app="two").json()["kept"] == 5  # another app's ids are its own


def test_a_run_goes_on_when_its_beginning_was_sent_before(server):
    said, history = [], []
    for n in range(4):
        said = [*said, {"role": "tool" if n else "user", "content": f"something about number {n}"}]
        history.append(call(n, request={"messages": said}, reply=f"answer number {n}"))
        said = [*said, {"role": "assistant", "content": f"answer number {n}"}]
    server.add(*history[:2])
    server.add(*history)
    (run,) = server.read("/v1/runs")["runs"]
    assert run["calls"] == 4


def test_an_older_history_and_live_calls_do_not_end_each_others_runs():
    def e(at, route, tool=False, app="web"):
        said = [{"role": "user", "content": "why?"}]
        if tool:
            said += [{"role": "assistant", "content": "ok"}, {"role": "tool", "content": "page 4"}]
        reply = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        return CaptureEvent(
            f"{route}{at}{tool}{app}", "t", app, at, "", None, route, 200, False, True, None, None, 0, None,
            Keep.CONTENT, links=Links("u", "c"), request_body=json.dumps({"messages": said}).encode(),
            response_body=json.dumps(reply).encode(),
        )  # fmt: skip

    find = Stitchers(b"k" * 32).run_for
    live, old, others = find(e(9e6, "original")), find(e(5e6, "import")), find(e(1e6, "import", app="two"))
    assert len({live, old, others}) == 3
    assert find(e(9e6 + 5, "original", tool=True)) == live
    assert find(e(5e6 + 5, "import", tool=True)) == old
    assert find(e(1e6 + 5, "import", tool=True, app="two")) == others
    begun_again = find(e(5e6 - 1e5, "import"))
    assert find(e(5e6 - 1e5 + 5, "import", tool=True)) == begun_again


@pytest.mark.parametrize(("kind", "raw"), [("user", "Räu%20me@x.org"), ("conversation", "c 1"), ("source", "a,b.pdf")])
def test_what_was_forgotten_stays_out_however_often_it_is_sent(db, kind, raw):
    theirs = {"sources": ["d2", raw]} if kind == "source" else {kind: raw}
    history = [call(1, "a peculiar hamster", **theirs), call(2, user="u2", conversation="c2")]
    with running(db) as server:
        assert server.add(*history).json()["kept"] == 2
    assert on_disk(db, b"peculiar hamster")  # so this way of looking does find it
    with running(db) as server:
        gone = server.post("/v1/forget", headers=key("dk_web"), json={"kind": kind, "id": raw})
        assert gone.json() == {"removed": 1}
        again = server.add(*history)
        assert refused(again) == {1: "its user, conversation, run or one of its documents was deleted"}
        assert again.json()["already_here"] == 1 and len(server.read("/v1/runs")["runs"]) == 1
    assert not on_disk(db, b"peculiar hamster")


def test_a_private_an_old_and_a_future_line_leave_no_trace(db, caplog):
    with running(db) as server:
        r = server.add(
            call(1, "zebra crossing", private=True, run="zebra-run", task="zebra-task"),
            call(2, "zebra crossing", at=ago(days=91), run="zebra-run"),
            call(3, "zebra crossing", at=ago(minutes=-5), run="zebra-run"),
            call(4, "zebra crossing", at=time.time() * 1000, run="zebra-run"),  # milliseconds
            call(5, private=False),
            {"private": True, "note": "zebra"},
        )
        assert len(server.read("/v1/runs")["runs"]) == 1
    why = refused(r)
    assert why[1] == why[6] == "private" and why[2] == "older than the keeping time"
    assert why[3] == why[4] == "from the future (a number counts seconds since 1970)"
    assert r.json()["kept"] == 1 and "zebra" not in r.text and "zebra" not in caplog.text
    assert on_disk(db, b"lease") and not on_disk(db, b"zebra")


@pytest.mark.parametrize(
    ("app", "changes", "text"),
    [
        ("web", {}, True),
        ("web", {"user": ...}, False),  # a deletion could not find it
        ("web", {"conversation": " "}, False),
        ("web", {"sources": ...}, False),
        ("web", {"sources": [""]}, False),
        ("web", {"sources": "none"}, True),
        ("web", {"sources": []}, True),
        ("counts", {}, False),
        ("open", {"user": ..., "conversation": ..., "sources": ...}, True),
        ("web", {"status": 500, "response": {"error": {"message": "zebra"}}}, False),
        ("web", {"response": {"choices": [{"message": {"content": "cut"}}]}}, False),  # no whole answer
        ("web", {"request": {"messages": [{"role": "user", "content": "x" * 100_001}]}}, False),
    ],
)
def test_text_is_kept_under_the_same_conditions_as_a_live_calls(server, app, changes, text):
    r = server.add(call(1, **changes), app=app)
    assert (r.json()["kept"], r.json()["without_text"]) == (int(text), int(not text))
    (run,) = server.read("/v1/runs", app=app)["runs"]
    (step,) = server.read(f"/v1/runs/{run['id']}", app=app)["calls"]
    assert (step["request"] is not None) == text and (step["no_text"] is None) == text


def test_an_app_that_keeps_nothing_imports_nothing(server):
    assert refused(server.add(call(1), app="off")) == {1: "this app is set up to keep nothing"}
    assert server.read("/v1/runs", app="off")["runs"] == []


def test_only_an_apps_own_key_writes_and_it_reads_nothing(server):
    for wrong in ({}, key("nobody"), key("rk_web")):
        assert server.post("/v1/ingest/jsonl", content=lines(call(1)), headers=wrong).status_code == 401
        assert server.post("/v1/ingest/otlp/v1/traces", content=b"{}", headers=wrong).status_code == 401
    r = server.add(call(1, "Asha Kulkarni has a hamster"))
    assert "hamster" not in r.text and server.get("/v1/ingest/jsonl", headers=key("dk_web")).status_code == 405
    assert server.get("/v1/runs", headers=key("dk_web")).status_code == 403


def test_another_apps_run_id_opens_nothing(server):
    server.add(call(1, run="shared"))
    server.add(call(2, "Mine", run="shared"), app="two")
    (theirs,), (mine,) = (server.read("/v1/runs/shared", app=a)["calls"] for a in ("web", "two"))
    assert theirs["request"]["messages"] != mine["request"]["messages"]


DEEP = 100_000
GOOD = json.dumps(call(7))
BROKEN = {
    "not JSON": ["{", GOOD + GOOD, "é".encode("latin-1"), '{"at": 1' + "0" * 5000 + "}"][:2],
    "not an object": ["[]", "3", "null", '"x"'],
    "nested too deep": ["[" * DEEP + "]" * DEEP, '{"id":' * DEEP + "1" + "}" * DEEP],
    "NaN or Infinity, which JSON does not have": [GOOD.replace("800", "NaN"), GOOD.replace("800", "-Infinity")],
    "the same name twice in one object": [
        GOOD[:-1] + ', "private": true, "private": false}', GOOD.replace('"role"', '"role": "user", "role"', 1),
    ],
    "a number that is too large": [json.dumps(call(1, request={"messages": [{}], "seed": 7})).replace("7}", "1e999}")],
    "without one of: at, id, request, response": [json.dumps(call(1, id=...)), "{}"],
    "`id` is empty": [json.dumps(call(1, id="")), json.dumps(call(1, id=None))],
    "`at` is not a time": [json.dumps(call(1, at=x)) for x in ("yesterday", None, True, [], {})],
    "`at` does not say its time zone (2026-12-20T10:00:00Z)": [json.dumps(call(1, at="2026-12-20T10:00:00"))],
    "older than the keeping time": [json.dumps(call(1, at=x)) for x in (0, -5, "0001-01-01T00:00:00Z")],
    "from the future (a number counts seconds since 1970)": [
        json.dumps(call(1, at=10**400)), json.dumps(call(1, at="9999-12-31T23:59:59-14:00")),
        json.dumps(call(1, at=5)).replace('"at": 5', '"at": 1e999'),
    ],
    "the request is not a chat request: it has no messages": [
        json.dumps(call(1, request=x)) for x in (None, [], {}, {"messages": []}, {"messages": "hi"})
    ],
    "the response is not a chat completion: it has no choices": [
        json.dumps(call(1, response=x)) for x in (None, "hi", {}, {"choices": 3})
    ],
    "`private` must be true or false": [json.dumps(call(1, private=x)) for x in ("yes", 1, 0, "", [])],
    "`user` must be a text": [json.dumps(call(1, user=x)) for x in ({"id": 1}, ["u"], True, 1.5)],
    "`run` has a character that can't be stored": [json.dumps(call(1, run="\ud83d"))],
    "`total_ms` must be a number of milliseconds, at most a day": [
        json.dumps(call(1, total_ms=x)) for x in (-1, "800", 1e300, True)
    ],
    "`status` must be an HTTP status": [json.dumps(call(1, status=x)) for x in ("200", 0, 10**12, 200.5, True)],
    '`sources` must be a list of at most 200 ids, or "none"': [
        json.dumps(call(1, sources=x)) for x in ("d1", {"d1": 1}, [str(n) for n in range(201)])
    ],
    f"longer than {ingest.LINE_BYTES:,} bytes": [json.dumps(call(1, "x" * ingest.LINE_BYTES))],
}  # fmt: skip


@pytest.mark.parametrize("why", BROKEN)
def test_a_broken_line_is_named_and_costs_only_itself(server, why):
    broken = BROKEN[why]
    r = server.add(call(1), *broken, call(2, conversation="c2"))
    assert r.status_code == 200 and r.json()["kept"] == 2
    assert refused(r) == dict.fromkeys(range(2, 2 + len(broken)), why)


def test_a_mistyped_name_is_not_taken_for_silence(server):
    assert "with a name that is none of" in refused(server.add(call(1, privat=True, note="zebra")))[1]


def test_odd_but_whole_lines(server):
    body = b"\xef\xbb\xbf" + json.dumps(call(1, user=42, run=7)).encode() + b"\r\n\r\n"
    body += json.dumps(call(2, "half an emoji: \ud83d", conversation="c2")).encode() + b"\n"
    body += json.dumps(call(3, run="nul \x00 and \u200d joined", conversation="c3")).encode()
    assert server.post("/v1/ingest/jsonl", content=body, headers=key("dk_web")).json()["kept"] == 3
    assert server.post("/v1/ingest/jsonl", content=b"\xff\xfe{}\n", headers=key("dk_web")).json()["refused"] == [
        {"line": 1, "why": "not UTF-8"}
    ]
    assert server.post("/v1/ingest/jsonl", content=b"\n \n", headers=key("dk_web")).json()["kept"] == 0
    assert server.post("/v1/forget", headers=key("dk_web"), json={"kind": "user", "id": "42"}).json() == {"removed": 1}


def test_a_long_list_of_refused_lines_is_cut(server):
    r = server.add(*["{"] * 60).json()
    assert len(r["refused"]) == 50 and r["more_refused"] == 10


@pytest.mark.parametrize(
    ("body", "headers", "status"),
    [
        (b"x" * (MOST_BYTES + 1), {}, 413),
        (b"{}\n" * (MOST_CALLS + 1), {}, 413),
        (b"{}", {"Content-Type": "application/json"}, 415),
        (b"{}", {"Content-Encoding": "gzip"}, 415),
    ],
)
def test_what_is_not_even_read(server, body, headers, status):
    r = server.post("/v1/ingest/jsonl", content=body, headers=key("dk_web") | headers)
    assert r.status_code == status and server.add(call(1)).status_code == 200


def test_without_a_store_nothing_is_taken(tmp_path):
    with TestClient(build(SETTINGS, None)) as c:
        assert c.post("/v1/ingest/jsonl", content=lines(call(1)), headers=key("dk_web")).status_code == 503


def test_what_there_was_no_time_for_goes_in_when_it_is_sent_again(server, monkeypatch):
    monkeypatch.setattr(ingest, "WORK_S", 0.4)
    slow = TraceStore.write
    monkeypatch.setattr(TraceStore, "write", lambda self, events: (time.sleep(0.15), slow(self, events)))
    history = [call(n, conversation=f"c{n}") for n in range(8)]
    kept = tries = 0
    while tries < 20:
        tries += 1
        r = server.add(*history)
        said = r.json()
        assert said["kept"] + said["already_here"] + said.get("not_yet", 0) == 8
        kept += said["kept"]
        if r.status_code == 200:
            break
        assert (r.status_code, r.headers["retry-after"], said["error"]["code"]) == (503, "1", "not_finished")
    assert kept == 8 and tries > 1


def test_a_store_that_fails_is_never_called_a_refusal(server, monkeypatch):
    works = TraceStore.write

    def write(self, events):
        if events[0].run_id in down:
            raise OSError("Asha Kulkarni")
        works(self, events)

    monkeypatch.setattr(TraceStore, "write", write)
    history = [call(n, run=f"r{n}") for n in range(8)]
    down = {"r2"}  # one it can't take costs only itself
    r = server.add(*history)
    assert (r.status_code, r.json()["kept"], r.json()["not_yet"], r.json()["refused"]) == (503, 7, 1, [])
    down = {f"n{n}" for n in range(8)}  # and when it takes nothing, nobody waits for it eight times
    r = server.add(*[call(n + 10, run=f"n{n}") for n in range(8)])
    assert (r.status_code, r.json()["kept"], r.json()["not_yet"]) == (503, 0, 8)
    down = set()
    assert server.add(*history).json()["already_here"] == 7


def slowly(body, go):
    yield body[:50]
    go.wait(10)
    yield body[50:]


def test_one_import_at_a_time_for_an_app(db):
    go, answers = threading.Event(), []
    with serve(whole_server(db)) as url:

        def send(body, app="web"):
            answers.append(httpx.post(f"{url}/v1/ingest/jsonl", content=body, headers=key(f"dk_{app}"), timeout=20))
            return answers[-1]

        first = threading.Thread(target=send, args=(slowly(lines(call(1)), go),))
        first.start()
        time.sleep(0.5)
        second = send(lines(call(2)))
        assert (second.status_code, second.headers["retry-after"]) == (429, "5")
        assert send(lines(call(2)), app="two").status_code == 200
        go.set()
        first.join()
        assert answers[-1].json()["kept"] == 1


def test_a_client_that_never_finishes_is_let_go(db, monkeypatch):
    monkeypatch.setattr(ingest, "READ_S", 0.5)
    with serve(whole_server(db)) as url:
        host, port = url.removeprefix("http://").split(":")
        with socket.create_connection((host, int(port))) as s:
            head = "POST /v1/ingest/jsonl HTTP/1.1\r\nHost: x\r\nContent-Length: 1000\r\n"
            s.sendall((head + "".join(f"{k}: {v}\r\n" for k, v in key("dk_web").items()) + "\r\n{").encode())
            assert b"408" in s.recv(100)
        with socket.create_connection((host, int(port))) as s:  # and one that hangs up
            s.sendall((head + "".join(f"{k}: {v}\r\n" for k, v in key("dk_web").items()) + "\r\n{").encode())
        time.sleep(0.1)
        after = httpx.post(f"{url}/v1/ingest/jsonl", content=lines(call(1)), headers=key("dk_web"))
        assert after.json()["kept"] == 1
