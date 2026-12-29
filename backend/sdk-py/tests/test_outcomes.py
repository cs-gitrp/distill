"""How a run went, sent beside the app: in order, again after trouble, never for long, and nothing lost in silence."""

import atexit
import functools
import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections import Counter

import httpx
import pytest
from distill_control.runs import _outcome
from distill_sdk import Distill, outcomes

OK = (200, {}, b"{}")


@pytest.fixture(autouse=True)
def soon(monkeypatch):
    assert (outcomes.PAUSES_S, outcomes.AT_ONCE, outcomes.HELD, outcomes.AT_THE_END_S) == ((0.5, 2.0), 8, 10_000, 2.0)
    monkeypatch.setattr(outcomes, "PAUSES_S", (0.01, 0.02))


@pytest.fixture
def connect():
    made = []

    def distill(url, **settings):
        made.append(Distill(url, "dk_secret", **{"timeout_s": 2} | settings))
        return made[-1]

    yield distill
    for d in made:
        d.close(0)


class Gate:
    """A server's answers wait until it is opened."""

    def __init__(self, *answers):
        self.opened, self.answers = threading.Event(), answers

    def __call__(self, path, n):
        self.opened.wait(5)
        return self.answers[n - 1] if n <= len(self.answers) else OK


def said(server, n):
    return json.loads(server.asked[n][2])


def test_eight_runs_at_a_time_and_one_outcome_of_a_run_after_the_other(serve, connect):
    gate = Gate()
    server = serve(gate)
    distill = connect(server.url)
    began = time.perf_counter()
    for n in range(20):
        distill.outcome(f"r{n}", score=n / 20)
        distill.outcome("r0", success=n == 19)
    assert time.perf_counter() - began < 0.5
    server.until(8)
    assert server.at_once == 8 and len({path for path, _, _ in server.asked}) == 8
    gate.opened.set()
    distill.flush()
    assert server.most_at_once == 8 and len(server.asked) == 21
    of_r0 = [json.loads(body) for path, _, body in server.asked if path == "/v1/runs/r0/outcome"]
    assert of_r0 == [{"score": 0.0}, {"success": True}]
    assert server.asked[0][1]["Authorization"] == "Bearer dk_secret"


def test_outcomes_that_wait_become_one_with_the_last_word_on_each_thing(serve, connect):
    gate = Gate()
    server = serve(gate)
    distill = connect(server.url)
    distill.outcome("r", thumbs="up")
    server.until(1)
    distill.outcome("r", success=True, score=0.1)
    distill.outcome("r", score=0.9, event="reopened")
    gate.opened.set()
    distill.flush()
    assert [said(server, n) for n in range(2)] == [
        {"thumbs": "up"},
        {"success": True, "score": 0.9, "event": "reopened"},
    ]


@pytest.mark.parametrize("trouble", [429, 500, 503, None])
def test_what_did_not_get_through_is_tried_twice_more_and_the_next_waits_behind_it(serve, connect, warned, trouble):
    answers = [trouble and (trouble, {}, b"busy")] * 2
    gate = Gate(*answers)
    server = serve(gate)
    distill = connect(server.url)
    distill.outcome("r", score=0.1)
    server.until(1)
    distill.outcome("r", score=0.2)
    gate.opened.set()
    distill.flush()
    assert [said(server, n)["score"] for n in range(len(server.asked))] == [0.1, 0.1, 0.1, 0.2] and not warned()


@pytest.mark.parametrize("status", [400, 401, 410, 302])
def test_what_no_other_try_would_change_is_said_once(serve, connect, warned, status):
    server = serve(lambda *_: (status, {}, b"no such run"))
    distill = connect(server.url)
    distill.outcome("r", success=True)
    distill.flush()
    assert len(server.asked) == 1 and warned() == [f"distill: an outcome was not taken ({status}): no such run"]


def test_after_three_outcomes_in_a_row_that_reached_nobody_the_rest_is_dropped(serve, connect, warned, monkeypatch):
    monkeypatch.setattr(outcomes, "AT_ONCE", 1)
    gate = Gate(*[None] * 15)
    server = serve(gate)
    distill = connect(server.url)
    for n in range(10):
        distill.outcome(f"r{n}", success=True)
    gate.opened.set()
    distill.flush()
    assert Counter(path for path, _, _ in server.asked) == {f"/v1/runs/r{n}/outcome": 3 for n in range(3)}
    assert "are dropped: 7" in warned()[-1] and len(warned()) == 4
    gate.opened.clear()
    for n in range(3):  # it is back at the last one of them. Until there were three in a row again, none is dropped
        distill.outcome(f"later{n}", success=True)
    gate.opened.set()
    distill.flush()
    assert len(server.asked) == 16 and len(warned()) == 6 and "dropped" not in " ".join(warned()[4:])


def test_one_that_gets_through_ends_the_row(serve, connect, warned, monkeypatch):
    monkeypatch.setattr(outcomes, "AT_ONCE", 1)
    gate = Gate(*[None] * 6, OK, *[None] * 6)
    server = serve(gate)
    distill = connect(server.url)
    for n in range(6):
        distill.outcome(f"r{n}", success=True)
    gate.opened.set()
    distill.flush()
    assert len(server.asked) == 14 and not any("dropped" in w for w in warned())


@pytest.mark.parametrize("closed", [False, True])
def test_more_than_can_wait_is_counted_and_said_once_for_a_hundred(serve, connect, warned, monkeypatch, closed):
    monkeypatch.setattr(outcomes, "HELD", 5)
    gate = Gate()
    distill = connect(serve(gate).url)
    for n in range(8 + 5 + 201):
        distill.outcome(f"r{n}", success=True)
    distill.outcome("r12", success=False)  # one that waits already takes no more room
    assert [w.split("(")[1] for w in warned()] == ["1 so far)", "101 so far)", "201 so far)"]
    if closed:
        distill.close(0)
    gate.opened.set()
    distill.flush()
    assert len(warned()) == 4 + closed and "too many were waiting: 201" in warned()[-1]
    distill.close()
    assert len(warned()) == 4 + closed


def drip(first):
    def then(connection):
        connection.sendall(first)
        while True:
            connection.sendall(b"x")
            time.sleep(0.005)

    return then


@pytest.mark.parametrize(
    "then",
    [
        lambda c: time.sleep(5),
        drip(b"HTTP/1.1 200 OK\r\nX-Long: "),
        drip(b"HTTP/1.1 503 X\r\nContent-Length: 9999\r\n\r\n"),
    ],
    ids=["silent", "drips its headers", "drips its reply"],
)
def test_one_limit_for_the_connection_and_the_reply_together(by_hand, connect, warned, monkeypatch, then):
    monkeypatch.setattr(outcomes, "PAUSES_S", ())
    distill = connect(by_hand(then), timeout_s=0.1)
    began = time.perf_counter()
    distill.outcome("r", success=True)
    distill.flush()
    assert 0.05 < time.perf_counter() - began < 1 and len(warned()) == 1  # some clocks move in steps of 16 ms


def test_a_yes_counts_as_soon_as_it_is_there(by_hand, connect, warned):
    distill = connect(by_hand(drip(b"HTTP/1.1 200 OK\r\nContent-Length: 9999\r\n\r\n")), timeout_s=30)
    began = time.perf_counter()
    distill.outcome("r", success=True)
    distill.outcome("r", success=False)
    distill.flush()
    assert time.perf_counter() - began < 1 and not warned()


def test_requests_that_hang_do_not_pile_up(by_hand, connect, monkeypatch):
    monkeypatch.setattr(outcomes, "PAUSES_S", (0.0, 0.0))
    open_ones, most = set(), 0

    def hangs(connection):
        open_ones.add(connection)
        try:
            drip(b"HTTP/1.1 200 OK\r\nX-Long: ")(connection)
        finally:
            open_ones.remove(connection)

    distill = connect(by_hand(hangs), timeout_s=0.02)
    for n in range(1_000):
        distill.outcome(f"r{n}", success=True)
        time.sleep(0.005)
        most = max(most, len(open_ones))
        if n > 60 and most > 8:  # a slow machine takes longer to get there
            break
    assert 8 < most <= 24  # eight at once, and some that ended a moment ago and whose thread doesn't know it yet


def test_an_endless_reply_is_not_read_to_its_end(by_hand, connect, warned):
    sent, cut = [], threading.Event()

    def endless(connection):
        connection.sendall(b"HTTP/1.1 400 X\r\n\r\n")
        try:
            while True:
                sent.append(connection.send(b"x" * 1_000))
        except OSError:
            cut.set()

    distill = connect(by_hand(endless))
    distill.outcome("r", success=True)
    distill.flush()
    assert cut.wait(5) and len(warned()[0]) < 300


def test_close_is_one_deadline_and_says_how_many_are_lost(by_hand, connect, warned):
    distill = connect(by_hand(lambda c: time.sleep(5)), timeout_s=5)
    for n in range(20):
        distill.outcome(f"r{n}", success=True)
    began = time.perf_counter()
    distill.close(0.1)
    assert time.perf_counter() - began < 0.6
    assert warned() == ["distill: outcomes that were not sent in time, and are lost: 20"]


def test_after_closing_it_goes_on(serve, connect):
    server = serve()
    distill = connect(server.url)
    for n in range(3):
        distill.outcome(f"r{n}", success=True)
        distill.close()
        assert len(server.asked) == n + 1


def test_closing_while_others_go_on_loses_none_in_silence(serve, connect, caplog):
    server = serve()
    distill = connect(server.url)

    def work(who):
        for n in range(50):
            distill.outcome(f"{who}-{n}", success=True)

    threads = [threading.Thread(target=work, args=[who]) for who in range(4)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        distill.close(0.001)
    distill.close()
    lost = sum(int(r.getMessage().rsplit(" ", 1)[1]) for r in caplog.records if "are lost" in r.getMessage())
    arrived = len({path for path, _, _ in server.asked})
    assert arrived <= 200 <= arrived + lost


# the end of the program


def ends(script, **env):
    """Its output, and how long it took to end after its last line."""
    script = (
        f"import time, logging\nfrom distill_sdk import Distill, outcomes\n{script}\nprint(time.time(), flush=True)"
    )
    done = subprocess.run(  # noqa: S603 - our own
        [sys.executable, "-c", script], capture_output=True, text=True, check=True, timeout=30, env=os.environ | env
    )
    return done.stderr.strip(), time.time() - float(done.stdout.split()[-1])


def test_what_a_short_script_says_last_still_arrives(server):
    said, _ = ends(f"Distill({server.url!r}, 'dk').run('t').outcome(success=True)")
    assert len(server.asked) == 1 and said == ""


def test_a_server_that_hangs_holds_the_end_up_once_and_the_loss_is_said(by_hand):
    url = by_hand(lambda c: time.sleep(9))
    said, took = ends(f"""
outcomes.AT_THE_END_S = 0.2
for n in range(3):
    distill = Distill({url!r}, f"dk{{n}}")
    for _ in range(20): distill.run("t").outcome(success=True)
""")
    assert (
        took < 0.6 + 0.4 and said.splitlines() == ["distill: outcomes that were not sent in time, and are lost: 20"] * 3
    )


def test_an_outcome_from_the_apps_own_last_words(server):
    script = f"""
import atexit
atexit.register(lambda: distill.outcome("after", success=True))
import importlib, sys
for name in [n for n in sys.modules if n.startswith("distill_sdk")]: del sys.modules[name]
from distill_sdk import Distill  # again, so that the app's handler comes after the SDK's
distill = Distill({server.url!r}, "dk")
distill.outcome("before", success=True)
"""
    ends(script)
    assert {path for path, _, _ in server.asked} == {"/v1/runs/before/outcome", "/v1/runs/after/outcome"}


def test_the_end_is_registered_once(serve, connect):
    before, server = atexit._ncallbacks(), serve()
    for n in range(5):
        distill = connect(server.url)
        distill.outcome(f"r{n}", success=True)
        distill.close()
    assert atexit._ncallbacks() == before


# what must not reach the app


def test_no_more_threads(serve, connect, warned, monkeypatch):
    server = serve()
    distill = connect(server.url)

    def no(self):
        raise RuntimeError("can't start new thread")

    with monkeypatch.context() as m:
        m.setattr(threading.Thread, "start", no)
        distill.outcome("r1", success=True)
        distill.flush()
        assert "no thread can be started" in warned()[0]
    distill.outcome("r2", success=True)
    distill.flush()
    assert len(server.asked) == 2


@pytest.mark.parametrize(
    ("env", "why"),
    [({"ALL_PROXY": "socks5://127.0.0.1:9"}, "ImportError"), ({"SSL_CERT_FILE": "nothing.pem"}, "FileNotFoundError")],
)
def test_a_machine_that_httpx_can_not_work_on(server, connect, warned, monkeypatch, env, why):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    distill = connect(server.url)
    for n in range(2):
        distill.outcome(f"r{n}", success=True)
        distill.flush()
    assert warned() == [f"distill: an outcome could not be sent ({why})"] * 2


def test_a_key_with_a_curly_quote_is_never_shown(server, caplog):
    distill = Distill(server.url, "dk_secret\u2019")
    distill.outcome("r", success=True)
    distill.close()
    assert "UnicodeEncodeError" in caplog.text and "dk_secret" not in caplog.text


def test_a_logger_that_raises(server, connect):
    class Broken(logging.Handler):
        def emit(self, record):
            raise RuntimeError

    broken = Broken()
    logging.getLogger("distill_sdk").addHandler(broken)
    try:
        distill = connect(server.url)
        distill.outcome("r", score=7)
        distill.outcome("r", success=True, thumbs="sideways")
        distill.flush()
    finally:
        logging.getLogger("distill_sdk").removeHandler(broken)
    assert said(server, 0) == {"success": True}


ODD = [
    True, False, None, 0, 1, 0.5, -0.1, 1.1, 85, float("nan"), float("inf"), 10**400, "up", "down", "UP", "", "_",
    "a-b", "ticket_reopened", "a" * 40, "a" * 41, "9lives", "two words", "größe", b"up", [], {}, object(),
]  # fmt: skip


@pytest.mark.parametrize("name", ["success", "score", "thumbs", "event"])
def test_only_what_the_server_takes_is_sent_and_the_rest_of_the_outcome_with_it(warned, name):
    for value in ODD:
        said = outcomes.fitting({"success": True, name: value})
        try:
            _outcome({name: value})
            taken = True
        except ValueError:
            taken = False
        assert (name in said) == (taken and value is not None), value
        assert name == "success" or said["success"] is True
        json.dumps(said, allow_nan=False)
    assert warned() and all(f"`{name}`" in w for w in warned()) and "two words" not in " ".join(warned())


def test_an_outcome_that_does_not_fit_costs_nothing(server, connect, warned):
    distill = connect(server.url)
    for _ in range(5):
        distill.outcome("r", score=float("nan"))
    distill.outcome("r", success=True, event="She said: I can't pay")
    distill.flush()
    assert [json.loads(body) for _, _, body in server.asked] == [{"success": True}]
    assert len(warned()) == 6 and "pay" not in " ".join(warned())


def test_with_only_the_id_of_a_run(server, connect, warned):
    distill = connect(server.url)
    distill.outcome("a/b", thumbs="up")
    distill.outcome(distill.run("t", private=True).id, thumbs="up")
    distill.outcome("r")  # says nothing
    assert not warned()
    for odd in ("", None, 7, distill.run("t")):
        distill.outcome(odd, thumbs="up")
    distill.flush()
    assert [path for path, _, _ in server.asked] == ["/v1/runs/a%2Fb/outcome"] and len(warned()) == 4


# where it goes


@pytest.mark.parametrize("status", [301, 302, 307, 308])
@pytest.mark.parametrize(
    ("root", "safer"),
    [
        ("http://distill.example.com", "https://distill.example.com"),
        ("http://distill.example.com:8080/a", "https://distill.example.com:8443/a"),
    ],
)
def test_an_http_address_that_turns_out_to_be_https(connect, monkeypatch, seen, warned, status, root, safer):
    def answer(request):
        seen.append(request)
        safe = str(request.url).startswith(safer)
        return httpx.Response(200 if safe else status, headers={"Location": str(request.url).replace(root, safer)})

    monkeypatch.setattr(httpx, "Client", functools.partial(httpx.Client, transport=httpx.MockTransport(answer)))
    distill = connect(root)
    for n in range(2):
        distill.outcome(f"r{n}", success=True)
        distill.flush()
    assert [r.url.scheme for r in seen] == ["http", "https", "https"] and not warned()  # it is only told once
    assert {(r.method, r.headers["authorization"]) for r in seen} == {("POST", "Bearer dk_secret")}
    assert seen[0].content == seen[1].content == b'{"success":true}'


@pytest.mark.parametrize(
    ("root", "to"),
    [
        ("http://distill.example.com", "https://evil.org/v1/runs/r/outcome"),
        ("http://distill.example.com", "http://distill.example.com/v1/runs/r/outcome"),
        ("http://distill.example.com", "https://distill.example.com/login?then=/v1/runs/r/outcome"),
        ("http://distill.example.com", "https://["),
        ("http://distill.example.com", ""),
        ("https://distill.example.com", "https://distill.example.com/v1/runs/r/outcome"),  # to itself, for ever
    ],
)
def test_no_other_redirect_is_followed(connect, monkeypatch, seen, warned, root, to):
    def answer(request):
        seen.append(request)
        return httpx.Response(307, headers={"Location": to})

    monkeypatch.setattr(httpx, "Client", functools.partial(httpx.Client, transport=httpx.MockTransport(answer)))
    distill = connect(root)
    distill.outcome("r", success=True)
    distill.flush()
    assert len(seen) == 1 and len(warned()) == 1


# a new process


def test_a_process_begins_afresh_after_a_fork(serve, connect, warned):
    """What `os.fork` leaves in the new process: the lock as some thread held it, and none of the threads."""
    gate = Gate()
    old = serve(gate)
    distill = connect(old.url)
    for n in range(9):
        distill.outcome(f"r{n}", success=True)
    held, done = threading.Event(), threading.Event()

    def hold(lock):
        with lock:
            held.set()
            done.wait(5)

    threading.Thread(target=hold, args=[distill._outcomes._changed], daemon=True).start()
    held.wait(5)
    outcomes._after_a_fork()
    gate.opened.set()
    new = threading.Thread(target=distill.outcome, args=["new"], kwargs={"success": True}, daemon=True)
    new.start()
    new.join(2)
    assert not new.is_alive()  # it doesn't wait for a lock that nobody will open
    distill.flush()
    done.set()
    assert "/v1/runs/new/outcome" in {path for path, _, _ in old.asked} and not warned()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="there is no fork on Windows")
def test_a_real_fork(server, connect):
    distill = connect(server.url)
    distill.outcome("before", success=True)
    distill.flush()
    if (child := os.fork()) == 0:
        distill.outcome("child", success=True)
        distill.flush()
        os._exit(0)
    os.waitpid(child, 0)
    distill.outcome("after", success=True)
    distill.flush()
    assert [path.split("/")[3] for path, _, _ in server.asked] == ["before", "child", "after"]
