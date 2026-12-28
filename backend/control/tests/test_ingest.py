"""Taking in the calls an app has already made. Every conversation here is made up."""

import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from functools import partial

import httpx
import pytest
from distill_control import ingest
from distill_control.apart import Apart
from distill_control.ingest import MOST_BYTES, MOST_CALLS
from distill_control.runs import Prices
from distill_control.server import build
from distill_control.stitchers import Stitchers, stitching
from distill_core.events import CaptureEvent, Keep, Links
from distill_core.store import TraceStore
from distill_gateway.config import App, Settings, key_digest
from fastapi.testclient import TestClient
from helper_jobs import scrubbing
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


def whole_server(db, helper=None, sorter=None):
    """The gateway, the scrubber and the store, with a stand-in provider."""
    said = json.dumps(call(0)["response"]).encode()
    upstream = httpx.MockTransport(lambda r: httpx.Response(200, stream=httpx.ByteStream(said)))
    prices = Prices({"big": (1.0, 2.0)}, 0.4)
    client = httpx.AsyncClient(transport=upstream)
    return build(SETTINGS, str(db), names, client, helper=helper, sorter=sorter, readers=READERS, prices=prices)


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
    return any(text in f.read_bytes() for f in db.parent.iterdir() if f.is_file())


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


def test_a_forgotten_name_can_be_filled_in_later(db):
    unnamed, half = call(1, "a peculiar hamster", user=...), call(2, status=500)
    named = call(1, "a peculiar hamster", sources=["d1", "d2"], at=unnamed["at"])  # a slow disk must not make it later
    with running(db) as server:
        assert server.add(unnamed, half).json()["without_text"] == 2
        assert server.add(unnamed, half).json()["already_here"] == 2
        assert server.add(named, call(2)).json() == {
            "kept": 1, "without_text": 0, "already_here": 1, "refused": [], "more_refused": 0,
        }  # fmt: skip
        assert server.add(call(1, "another text")).json()["already_here"] == 1  # what has a text keeps it
        assert sorted((r["calls"], r["with_text"]) for r in server.read("/v1/runs")["runs"]) == [(1, 0), (1, 1)]
        gone = server.post("/v1/forget", headers=key("dk_web"), json={"kind": "source", "id": "d2"})
        assert gone.json() == {"removed": 1}
    assert not on_disk(db, b"peculiar hamster")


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


@pytest.mark.parametrize(
    ("kind", "raw"),
    [("user", "Räu%20me@x.org"), ("source", "a%2520b.pdf"), ("conversation", "c 1"), ("source", "a,b.pdf")],
)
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
        ("web", {"sources": ["", "d1"]}, False),  # nobody could find it by the first of the two
        ("web", {"sources": ["d1", None]}, False),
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
    "`run` holds a line break": [json.dumps(call(1, run=x)) for x in ("a\nb", "a%0Ab\n")],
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


# spans


def plain(value):
    """A value as OTLP writes it."""
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, list):
        return {"arrayValue": {"values": [plain(v) for v in value]}}
    if isinstance(value, dict):
        return {"kvlistValue": {"values": attributes(value)}}
    return {"stringValue": value}


def attributes(said):
    return [{"key": k, "value": plain(v)} for k, v in said.items()]


def text(content, role="user", **more):
    return {"role": role, "parts": [{"type": "text", "content": content}]} | more


ASKED = [text("Asha Kulkarni asks: may she keep a dog?")]
ANSWERED = [text("Only with a written yes.", "assistant", finish_reason="stop")]
WHOSE = {"user.id": "u1", "gen_ai.conversation.id": "c1", "distill.sources": ["d1"]}


def span(n, name="chat", trace="ab" * 16, more=(), asked=ASKED, answered=ANSWERED, **fields):
    began = time.time() - 86_400 + n
    said = {
        "gen_ai.operation.name": name, "gen_ai.provider.name": "openai", "gen_ai.request.model": "big",
        "gen_ai.usage.input_tokens": 1000, "gen_ai.usage.output_tokens": 100, "gen_ai.request.temperature": 0.5,
        "gen_ai.input.messages": asked, "gen_ai.output.messages": answered,
    }  # fmt: skip
    said = {k: v for k, v in (said | WHOSE | dict(more)).items() if v is not None}
    times = {"startTimeUnixNano": str(int(began * 1e9)), "endTimeUnixNano": str(int(began * 1e9) + 1_500_000_000)}
    return {"traceId": trace, "spanId": f"{n:016x}", "kind": 3, **times, "attributes": attributes(said)} | fields


def export(*spans, resource=()):
    about = {"attributes": attributes({"service.name": "support"} | dict(resource))}
    return {"resourceSpans": [{"resource": about, "scopeSpans": [{"scope": {}, "spans": list(spans)}]}]}


def spans(server, body, app="web", **headers):
    headers = key(f"dk_{app}") | {"Content-Type": "application/json"} | headers
    return server.post("/v1/ingest/otlp/v1/traces", content=json.dumps(body), headers=headers)


def test_the_spans_of_a_traced_app_become_runs(server):
    looks_up = [
        {
            "role": "assistant",
            "finish_reason": "tool_call",
            "parts": [
                {"type": "reasoning", "content": "The lease will say."},
                {"type": "tool_call", "id": "1", "name": "find", "arguments": {"about": "pets"}},
            ],
        }
    ]
    found = {"role": "tool", "parts": [{"type": "tool_call_response", "id": "1", "response": {"page": 4}}]}
    picture = {"role": "user", "parts": [
        {"type": "text", "content": "And this one?"}, {"type": "blob", "modality": "image", "content": "zebra"},
    ]}  # fmt: skip
    tools = [{"type": "function", "name": "find", "parameters": {"type": "object"}}]
    rules = [{"type": "text", "content": "Answer from the lease."}]
    more = {"gen_ai.tool.definitions": tools, "gen_ai.system_instructions": rules, "gen_ai.prompt.name": "answer"}
    second = [*ASKED, {k: v for k, v in looks_up[0].items() if k != "finish_reason"}, found, picture]
    r = spans(
        server,
        export(
            span(1, more=more, answered=looks_up),
            span(2, "execute_tool"),
            {"traceId": "ab" * 16, "spanId": "77", "name": "GET /", "startTimeUnixNano": "1"},
            span(3, more=more, asked=json.dumps(second), answered=json.dumps(ANSWERED)),  # as older libraries write it
        ),
    )
    assert r.status_code == 200 and "partialSuccess" not in r.json()
    assert (r.json()["kept"], r.json()["skipped"], r.json()["refused"]) == (2, 2, [])
    run = server.read("/v1/runs/" + "ab" * 16)
    first, last = run["calls"]
    assert (first["task"], first["took_s"], first["input_tokens"], first["output_tokens"]) == ("answer", 1.5, 1000, 100)
    assert [m["role"] for m in first["request"]["messages"]] == ["system", "user"]
    assert "<PERSON_" in first["request"]["messages"][1]["content"] and first["request"]["tools"] == ["find"]
    assert first["request"]["settings"] == {"temperature": 0.5}
    assert first["reply"]["finish_reason"] == "tool_calls" and first["reply"]["reasoning"] == "The lease will say."
    assert first["reply"]["tool_calls"][0]["function"] == {"name": "find", "arguments": '{"about": "pets"}'}
    assert last["request"]["repeats"] == 3
    assert [m["role"] for m in last["request"]["messages"]] == ["tool", "user"]
    assert last["request"]["messages"][0]["content"] == '{"page": 4}'
    assert last["request"]["messages"][1]["content"][1] == {"type": "text", "text": "[image_url]"}
    assert "zebra" not in json.dumps(run)


@pytest.mark.parametrize(
    ("made", "no_text"),
    [
        (span(1, asked=None, answered=None), "counts only"),
        (span(1, asked='[{"role": "user", "parts": [{"type": "te'), "counts only"),  # cut to a length on the way
        (span(1, more={"user.id": None}), "counts only"),
        (span(1, more={"distill.sources": None}), "counts only"),
        (span(1, status={"code": 2}), "no whole answer"),
        (span(1, more={"error.type": "429"}), "no whole answer"),
        (span(1, answered=[text("Only with", "assistant", finish_reason="error")]), "no whole answer"),
    ],
)
def test_a_span_without_a_whole_answer_keeps_its_counts(server, made, no_text):
    assert spans(server, export(made)).json()["without_text"] == 1
    (step,) = server.read("/v1/runs/" + "ab" * 16)["calls"]
    assert (step["no_text"], step["input_tokens"]) == (no_text, 1000)
    assert step["status"] == (429 if "error.type" in json.dumps(made) else 200)


def test_spans_that_are_not_taken_say_so_the_way_exporters_expect(server):
    twice = span(4)
    twice["attributes"] += attributes({"distill.private": True}) + attributes({"distill.private": False})
    r = spans(
        server,
        export(
            span(1, more={"distill.private": True}), span(2, droppedAttributesCount=1), {"spanId": 3, "attributes": 5},
            twice, span(5, startTimeUnixNano="yesterday"), span(6, more={"gen_ai.request.temperature": float("nan")}),
            span(7), span(7),
        ),
    )  # fmt: skip
    assert r.status_code == 400  # NaN isn't JSON
    r = spans(
        server, export(span(1, more={"distill.private": True}), span(2, droppedAttributesCount=1), twice, span(7))
    )
    said = r.json()
    assert (r.status_code, said["kept"], said["partialSuccess"]["rejectedSpans"]) == (200, 1, "3")
    assert {x["span"]: x["why"] for x in said["refused"]} == {
        1: "private", 2: "some of its attributes were dropped before it got here", 3: "the same attribute twice",
    }  # fmt: skip
    odd = spans(
        server,
        export(
            {"spanId": 3, "attributes": 5}, span(5, startTimeUnixNano="yesterday"),
            span(6, startTimeUnixNano="9" * 400), span(7), span(7),
        ),
    )  # fmt: skip
    assert odd.json()["partialSuccess"]["rejectedSpans"] == "3"
    assert (odd.json()["already_here"], odd.json()["partialSuccess"]["errorMessage"]) == (
        2, "not a span as OTLP describes it",
    )  # fmt: skip
    private = spans(server, export(span(8, more={"distill.private": False}), resource={"distill.private": True}))
    assert private.json()["refused"] == [{"span": 1, "why": "private"}]


@pytest.mark.parametrize(
    ("body", "headers", "status"),
    [
        ({}, {"Content-Type": "application/x-protobuf"}, 415),
        ({}, {"Content-Encoding": "gzip"}, 415),
        ([], {}, 400),
        ({"resourceSpans": 5}, {}, 400),
        ({"resourceSpans": [{"scopeSpans": [5]}]}, {}, 400),
        ({}, {}, 200),
        (export(*[span(n) for n in range(MOST_CALLS + 1)]), {}, 413),
    ],
)
def test_what_is_no_export_of_spans(server, body, headers, status):
    r = spans(server, body, **headers)
    assert r.status_code == status
    if status == 415 and "Content-Type" in headers:
        assert "application/json" in r.json()["error"]["message"] and "protobuf" in r.json()["error"]["message"]


def test_an_exporter_is_asked_to_send_again_what_there_was_no_time_for(server, monkeypatch):
    monkeypatch.setattr(ingest, "OTLP_WORK_S", 0.2)
    slow = TraceStore.write
    monkeypatch.setattr(TraceStore, "write", lambda self, events: (time.sleep(0.15), slow(self, events)))
    body = export(*[span(n) for n in range(4)])
    answers = [spans(server, body) for _ in range(6)]
    assert answers[0].status_code == 503 and answers[0].headers["retry-after"] == "1"
    assert answers[-1].json()["already_here"] == 4


@contextmanager
def for_real(db, each_s=0.0):
    """On a port, with the scrubber and the stitcher in processes of their own, as it runs for an app."""
    helper = Apart(partial(scrubbing, b"k" * 32, PEOPLE.pattern, each_s))
    with serve(whole_server(db, helper, Apart(partial(stitching, b"k" * 32), name="sorter"))) as url:
        yield url


def bring(file, url):
    """The command an app's owner types."""
    command = [sys.executable, "-m", "distill_sdk", "import", str(file), "--base-url", url]
    return subprocess.Popen(  # noqa: S603
        command, env=os.environ | {"DISTILL_API_KEY": "dk_web"}, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        encoding="utf-8",
    )  # fmt: skip


def finished(command):
    out, err = command.communicate(timeout=120)
    assert command.returncode == 0, err
    assert "dk_web" not in out + err
    return out


def test_a_history_goes_in_with_the_sdks_command_and_what_is_forgotten_stays_out(db, tmp_path):
    asks = "Asha Kulkarni asks about her peculiar hamster"
    wants = {"role": "assistant", "content": "Let me look."}
    tool = {"role": "tool", "tool_call_id": "1", "content": "page 4"}
    asha = {"user": "asha@example.org", "conversation": "a1"}
    file = tmp_path / "from the app" / "calls.jsonl"
    file.parent.mkdir()
    history = lines(
        call(9, "And a parrot?", "Rohan Mehta has to agree.", user="u2", conversation="b1", task="answer"),
        call(2, "", "Yes, it may stay.", request={"model": "big", "messages": [
            {"role": "user", "content": asks}, wants, tool]}, task="answer", **asha),
        call(1, asks, wants["content"], task="look-up", **asha),
        call(3, "A zebra in private", private=True, conversation="z1"),
        call(4, "A zebra long ago", at=ago(days=200), conversation="z2"),
    )  # fmt: skip
    file.write_bytes(history)

    with for_real(db) as url:
        web = httpx.Client(base_url=url, headers=key("rk_web"), timeout=30)
        told = finished(bring(file, url))
        assert "5 lines" in told and "3 taken in now" in told
        assert "private (line 4)" in told and "older than the keeping time (line 5)" in told
        parrot, hamster = web.get("/v1/runs").json()["runs"]
        assert (parrot["calls"], hamster["calls"], hamster["tasks"]) == (1, 2, ["look-up", "answer"])
        run = web.get(f"/v1/runs/{hamster['id']}")
        assert "<PERSON_" in run.text and "peculiar hamster" in run.text
        for raw in ("Asha", "asha", "Kulkarni", "Rohan"):
            assert raw not in run.text + web.get("/v1/runs").text + web.get(f"/v1/runs/{parrot['id']}").text
        jobs = web.get("/v1/board").json()["jobs"]
        assert {j["name"]: (j["calls"], j["with_text"]) for j in jobs} == {"answer": (2, 2), "look-up": (1, 1)}

        again = finished(bring(file, url))
        assert "0 taken in now" in again and "3 were there already" in again
        assert web.get("/v1/runs").json()["runs"] == [parrot, hamster]
    assert on_disk(db, b"peculiar hamster") and not on_disk(db, b"Asha") and not on_disk(db, b"asha@")

    with for_real(db) as url:
        web = httpx.Client(base_url=url, headers=key("rk_web"), timeout=30)
        gone = httpx.post(f"{url}/v1/forget", headers=key("dk_web"), json={"kind": "user", "id": "asha@example.org"})
        assert gone.json() == {"removed": 2}
        again = finished(bring(file, url))
        assert "0 taken in now" in again and "1 were there already" in again
        assert "its user, conversation, run or one of its documents was deleted (line 2, 3)" in again
        assert [r["id"] for r in web.get("/v1/runs").json()["runs"]] == [parrot["id"]]
        assert web.get(f"/v1/runs/{hamster['id']}").status_code == 404
    assert not on_disk(db, b"peculiar hamster") and not on_disk(db, b"zebra")


def test_live_calls_stay_fast_and_none_is_lost_while_a_history_comes_in(db, tmp_path):
    file = tmp_path / "calls.jsonl"
    file.write_bytes(lines(*[call(n, f"Question {n} " + "x" * 2_000, conversation=f"c{n % 50}") for n in range(100)]))
    live = {"X-Distill-Capture": "content", "X-Distill-User": "live", "X-Distill-Sources": "none"}

    with for_real(db, each_s=0.01) as url, httpx.Client(base_url=url, headers=key("dk_web") | live) as app:

        def ask(n):
            """Ten in a second: the scrubber can follow that and has time left for the history."""
            body = {"model": "big", "messages": [{"role": "user", "content": f"live {n}"}]}
            began = time.perf_counter()
            r = app.post("/v1/chat/completions", json=body, headers={"X-Distill-Conversation": f"live-{n}"})
            took = time.perf_counter() - began
            assert r.status_code == 200
            time.sleep(max(0.0, 0.1 - took))
            return took * 1000

        alone = sorted(ask(n) for n in range(30))
        command, beside = bring(file, url), []
        while command.poll() is None and len(beside) < 600:
            beside.append(ask(30 + len(beside)))
        assert "100 taken in now" in finished(command)
        end = time.monotonic() + 30
        while (at := app.get("/v1/health").json()["capture"])["texts_done"] < 30 + len(beside):
            assert time.monotonic() < end, at
            time.sleep(0.05)
        assert (at["dropped"], at["failed"], at["texts_dropped"]) == (0, 0, 0) and len(beside) > 20
        beside.sort()
        half, most = beside[len(beside) // 2], beside[len(beside) * 95 // 100]
        print(f"alone {alone[15]:.0f} ms, 95% within {alone[28]:.0f}; {len(beside)} calls beside an import "
              f"{half:.0f} ms, 95% within {most:.0f}, slowest {beside[-1]:.0f}")  # fmt: skip
        assert half < 100 and most < 500  # a call waits for this machine, never for the import
