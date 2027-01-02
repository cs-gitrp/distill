"""Takes away one thing after another while customers keep calling, and says who noticed.

    python suite.py <folder from make_world.py> <result.json>

Needs the cluster of kind.yaml with the chart installed, and the disk of disk.sh. First one request is followed from
the call to its deletion and one model through its start and its stop. Then the crowd arrives (customers.py) and stays
until the end, and the faults come one by one. Every phase has to prove that its fault was real. The bars are those
announced in evals/bars for phase 7, and two of phase 1. The exit code is 1 when one is missed, or when the run proves
nothing.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

import duckdb
import httpx
from distill_core.codes import Coder

from customers import FRONT, OPENING, PATIENCE_S, SERVER, WAYS, Customers, Got, cut_short, silence, wrong
from make_world import APPS, OURS, PORTS, TASKS, WORLD, card, model

ROOT = Path(__file__).resolve().parents[2]
BARS = [
    ROOT / f"evals/bars/{name}.json"
    for name in (
        "2026-12-24-phase1",
        "2026-12-26-phase7-chaos",
        "2026-12-26-phase7-silent-server",
        "2026-12-26-phase7-neighbour",
    )
]
STORE = Path("/mnt/distill/store")
NODE = "distill-control-plane"
HELD = 20.0  # seconds each fault lasts
HUNG, OUT_OF_REACH = "the server hangs", "every packet to and from the server is lost"
NEIGHBOUR = "another app's provider hangs, and all its places are taken"
FOLDER, OUT = Path(sys.argv[1]), Path(sys.argv[2])
KEYS = json.loads((FOLDER / "keys.json").read_text())
CODER = Coder(KEYS["code"].encode())
APP, APPROVER, READER = ({"Authorization": f"Bearer {KEYS[k]}"} for k in ("web", "approver", "reader"))
http = httpx.Client(timeout=PATIENCE_S)


def run(*args: str, check: bool = True) -> str:
    done = subprocess.run(args, capture_output=True, text=True, timeout=300)
    if check and done.returncode:
        raise RuntimeError(f"{' '.join(args)[:200]}: {done.stderr.strip()[-600:]}")
    return done.stdout.strip()


def kubectl(*args: str, check: bool = True) -> str:
    return run("kubectl", *args, check=check)


def disk(what: str) -> None:
    run("sudo", str(ROOT / "deploy/chaos/disk.sh"), what)


def on_node(*args: str, check: bool = True) -> str:
    return run("docker", "exec", NODE, *args, check=check)


def stand_in(who: str) -> str:
    return f"http://127.0.0.1:{PORTS[who]}"


def be(who: str, **how: Any) -> None:
    http.post(f"{stand_in(who)}/be", json=how).raise_for_status()


def told(who: str) -> list[dict[str, Any]]:
    heard: list[dict[str, Any]] = http.get(f"{stand_in(who)}/told").json()
    return heard


def until(done: Callable[[], Any], seconds: float, what: str) -> Any:
    end = time.monotonic() + seconds
    while True:
        try:
            if found := done():
                return found
        except (httpx.HTTPError, duckdb.Error, OSError, KeyError, IndexError):
            pass
        if time.monotonic() > end:
            raise AssertionError(f"{seconds:.0f} s, and still not: {what}")
        time.sleep(0.25)


# Distill, as people see it


def health() -> dict[str, Any]:
    about: dict[str, Any] = http.get(f"{SERVER}/health", timeout=5).json()
    return about


def nothing_waits() -> bool:
    now = health()["capture"]
    return not (now["waiting"] or now["texts_waiting"])


def counts() -> str:
    try:
        return str(health()["capture"])
    except httpx.HTTPError as e:
        return f"the server doesn't answer: {type(e).__name__}"


def slices() -> dict[str, Any]:
    r = http.get(f"{SERVER}/slices", headers=APP, timeout=5).json()
    return {"owed": r["not_written_yet"], **{s["task"]: s for s in r["slices"]}}


def order(what: str, key: dict[str, str], **body: Any) -> httpx.Response:
    return http.post(f"{FRONT}/slices/{what}", headers=key, json=body)


def forget(user: str) -> httpx.Response:
    return http.post(f"{FRONT}/forget", headers=APP, json={"kind": "user", "id": user})


def ask(number: str, user: str, text: str = "", task: str = "", **headers: str) -> httpx.Response:
    said = {"messages": [{"role": "user", "content": f"{OPENING} ask {number}: how much? {text}"}], "model": "big"}
    about = {"X-Distill-User": user, "X-Distill-Conversation": number, "X-Distill-Sources": "none"}
    about |= {"X-Distill-Capture": "content"} | ({"X-Distill-Task": task} if task else {}) | headers
    return http.post(f"{FRONT}/chat/completions", headers=APP | about, json=said)


def look_inside(sql: str) -> list[tuple[Any, ...]]:
    """Reads a copy of the store: the server holds the file itself. A copy may be torn, then the caller tries again."""
    with tempfile.TemporaryDirectory() as folder:
        for f in STORE.glob("traces.duckdb*"):
            if not f.name.endswith(".fresh"):
                shutil.copy(f, folder)
        with duckdb.connect(f"{folder}/traces.duckdb") as db:
            return db.execute(sql).fetchall()


def in_the_store() -> set[str]:
    """The code of every request that is recorded. Each has a conversation of its own."""
    found: list[tuple[str]] = until(
        lambda: look_inside("SELECT DISTINCT conversation_code FROM requests"), 30, "the store can be read"
    )
    return {code for (code,) in found}


def pods() -> list[dict[str, Any]]:
    out = []
    for p in json.loads(kubectl("get", "pods", "-n", OURS, "-o", "json"))["items"]:
        status = (p["status"].get("containerStatuses") or [{}])[0]
        out.append({
            "name": p["metadata"]["name"], "uid": p["metadata"]["uid"], "ip": p["status"].get("podIP", ""),
            "part": p["metadata"]["labels"].get("app.kubernetes.io/component"),
            "restarts": status.get("restartCount", 0), "container": status.get("containerID", "").removeprefix("containerd://"),
        })  # fmt: skip
    return out


def server() -> dict[str, Any]:
    return next(p for p in pods() if p["part"] == "server")


def pid(container: str) -> str:
    return str(json.loads(on_node("crictl", "inspect", container))["info"]["pid"])


# one phase after the other


@dataclass
class Phase:
    name: str
    began: float = field(default_factory=time.time)
    fault_at: float = 0.0
    ended: float = 0.0
    died_at: list[float] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)
    untrue: list[str] = field(default_factory=list)

    def holds(self, what: str, true: Any) -> None:
        print(f"   {'yes' if true else 'NO '}  {what}", flush=True)
        if not true:
            self.untrue.append(what)

    def recording_is_back(self, limit: float = 150.0) -> None:
        """A new request is in the store: asking to forget its user says that one was there. One is sent every two
        seconds, because the first ones may meet a server that isn't back, or wait behind many others."""
        began, marks = time.monotonic(), list[str]()
        while time.monotonic() - began < limit:
            with contextlib.suppress(httpx.HTTPError, duckdb.Error, OSError):
                if len(marks) <= (time.monotonic() - began) / 2:
                    marks.append(f"mark-{len(phases)}-{len(marks)}")
                    ask(marks[-1], marks[-1])
                found = next((m for m in marks if recorded(m)), None)
                if found and (r := forget(found)).status_code == 200 and r.json()["removed"] == 1:
                    self.facts["recording_back_s"] = round(time.monotonic() - began, 1)
                    print(f"   recording is back after {self.facts['recording_back_s']} s", flush=True)
                    return
            time.sleep(0.25)
        self.holds(f"recording came back within {limit:.0f} s ({counts()})", False)


def recorded(user: str) -> bool:
    code = CODER.code("user", "shop", user)
    return look_inside(f"SELECT count(*) FROM requests WHERE user_code = '{code}'")[0][0] == 1  # noqa: S608


phases: list[Phase] = []
expected = {task: ("shadow" if not s else "canary" if s < 1 else "production", s) for task, (_, s) in TASKS.items()}
ips: dict[str, str] = {}  # address -> which part of Distill had it


@contextmanager
def phase(name: str, focus: str = "") -> Iterator[Phase]:
    p = Phase(name)
    if phases:
        phases[-1].ended = p.began
    phases.append(p)
    print(f"\n== {name} ({time.strftime('%H:%M:%S', time.gmtime())}, {counts()})", flush=True)
    ips.update({x["ip"]: x["part"] for x in pods()})
    crowd.focus = focus
    try:
        # what was asked before this phase is answered and written before anything is taken away, so that every failure
        # and every lost record is counted where it belongs. No answer usually takes longer than 2.1 s
        time.sleep(2.5)
        ask(settled := f"settled-{len(phases)}", settled)
        until(lambda: recorded(settled), 120, "written")
        kept = in_the_store()
        now = health()["capture"]
        p.facts |= {"waiting_in_memory": now["waiting"], "texts_waiting_in_memory": now["texts_waiting"]}
    except (AssertionError, httpx.HTTPError) as e:
        kept = set()
        p.holds(f"the phase before was over ({type(e).__name__}: {e})", False)
    p.fault_at = time.time()
    try:
        yield p
    except Exception as e:
        p.holds(f"went as planned ({type(e).__name__}: {str(e)[:300]})", False)
    try:  # a fault may cost what still waits in the server's memory, and nothing that was written
        p.holds("every record that was in the store is still there", kept and kept <= in_the_store())
    except AssertionError as e:
        p.holds(str(e), False)
    ips.update({x["ip"]: x["part"] for x in pods()})
    try:
        until(lambda: not (now := slices())["owed"] and as_expected(now), 60, "every rollout where it should be")
        p.facts["rollouts_kept"] = True
    except AssertionError as e:
        p.facts["rollouts_kept"] = False
        with contextlib.suppress(httpx.HTTPError):  # the next phase is judged by where things are now
            now = {t: (s["stage"], s["share"]) for t, s in slices().items() if t != "owed"}
            e = f"{e}: { ({t: (at, 'not', expected[t]) for t, at in now.items() if at != expected[t]}) }"
            expected.update(now)
        p.holds(str(e), False)


def as_expected(now: dict[str, Any]) -> bool:
    for task, (stage, share) in expected.items():
        s = now[task]
        climbed = stage == "canary" and s["stage"] in ("canary", "production") and s["share"] >= share
        if not climbed and (s["stage"], s["share"]) != (stage, share):
            return False
    return True


def rolled_back(p: Phase, task: str) -> None:
    move = until(
        lambda: next((e for e in slices()[task]["history"] if e["stage"] == "rolled_back"), None), 30, "rolled back"
    )
    expected[task] = ("rolled_back", 0.0)
    p.facts["rolled_back_because"] = move["why"]
    p.facts["rolled_back_after_s"] = round(move["at"] - p.fault_at, 1)
    until(
        lambda: any(line["slice"] == f"shop/web/{task}" and line["stage"] == "rolled_back" for line in diary()),
        60,
        "on the disk",
    )
    if task not in ("dead", "cut"):  # those two can't say when they were asked last
        last = max((n["at"] for n in heard_by(TASKS[task][0], task)), default=0.0)
        p.facts["last_try_after_rollback_s"] = round(max(0.0, last - move["at"]), 3)


def diary() -> list[dict[str, Any]]:
    return [json.loads(line) for line in (STORE / "rollouts.jsonl").read_text().splitlines()]


# before the crowd: one request, and one model


def everybody_is_let_in() -> None:
    """The neighbour too. When the server did not know its key, its calls were refused, and nobody hung."""
    for app in APPS:
        said = {"model": "big", "messages": [{"role": "user", "content": "Hello, ask nobody."}]}
        r = http.post(f"{FRONT}/chat/completions", headers={"Authorization": f"Bearer {KEYS[app]}"}, json=said)
        assert r.status_code == 200, f"{app}: {r.status_code} {r.text}"
    until(nothing_waits, 30, "they are recorded")


def whole_path(facts: dict[str, Any]) -> None:
    print("== one request, from the call to its deletion", flush=True)
    secret, person = "zebra-crossing-4711", "asha.k@example.org"
    r = ask("w1", "pat", f"It is about {secret}; write to {person}.")
    assert r.status_code == 200 and "provider read w1" in r.text, r.text
    rows = until(lambda: look_inside("SELECT side, display, train FROM texts"), 60, "the text is in the store")
    assert len(rows) == 2 and any(secret in x for row in rows for x in row), rows

    def files() -> bytes:
        return b"".join(f.read_bytes() for f in STORE.glob("traces.duckdb*"))

    assert person.encode() not in files(), "a mail address was stored"

    def read_back(key: dict[str, str]) -> httpx.Response:
        return http.get(f"{FRONT}/runs", headers=key)

    assert read_back(APP).status_code == 403, "an app's key read the records"
    assert [r["with_text"] for r in read_back(READER).json()["runs"]] == [1], read_back(READER).text
    assert forget("pat").json() == {"removed": 1}
    assert read_back(READER).json()["runs"] == [], "a deleted request can still be read"
    assert until(lambda: look_inside("SELECT count(*) FROM requests"), 10, "readable") == [(0,)]
    assert secret.encode() not in files(), "deleted text is still in the file"
    print("   captured, scrubbed, deleted, and gone from the file", flush=True)

    many = {"X-Distill-Sources": ",".join(f"document-{n:04}" for n in range(1400)), "X-Distill-Capture": "metadata"}
    r = ask("w2", "pat", "a long page, " * 250_000, **many)
    assert r.status_code == 200 and "provider read w2" in r.text, r.text
    print("   3 MB of text with a list of 1,400 sources is answered too", flush=True)

    print("== one model, from its start to its stop", flush=True)
    body = {"tenant": "shop", "app": "web", "task": "start", "card": card("start")["hash"]}
    assert order("start", APP, **body).status_code == 401
    assert (r := order("start", APPROVER, **body)).status_code == 200, r.text

    def who_answered(n: int) -> str:
        r = ask(f"s{n}", "pat2", task="start", **{"X-Distill-Capture": "metadata"})
        return r.headers["x-distill-route"]

    with ThreadPoolExecutor(20) as many:
        routes = dict(enumerate(many.map(who_answered, range(1500))))
    small = [n for n, route in routes.items() if route == f"student:{model('start')}"]
    facts["start"] = {"asked": len(routes), "answered_by_the_small_model": len(small)}
    assert 0 < len(small) < 45 and set(routes.values()) == {"original", f"student:{model('start')}"}, Counter(
        routes.values()
    )
    assert order("rollback", APP, task="start").json()["rolled_back"] == ["start"]
    assert {who_answered(n) for n in small} == {"original"}
    expected["start"] = ("rolled_back", 0.0)
    until(
        lambda: any("Rolled back shop/web/start" in x.get("alert", "") for x in told("room")), 20, "people heard of it"
    )
    print(f"   {len(small)} of {len(routes)} answered by the small model, then none", flush=True)

    until(nothing_waits, 60, "everything is written")
    began, had = time.monotonic(), health()["capture"]["texts_done"]
    with ThreadPoolExecutor(20) as many:
        list(many.map(lambda n: ask(f"r{n}", "pat3", "I moved in on the fourth and the heating is broken."), range(60)))
    until(lambda: health()["capture"]["texts_done"] - had >= 60, 120, "all of them are written")
    facts["records_with_text_a_second"] = round(60 / (time.monotonic() - began), 1)
    print(f"   {facts['records_with_text_a_second']} records with text a second", flush=True)


def walls() -> None:
    """The network lets through what the chart says, and nothing else."""
    print("== who may talk to whom", flush=True)

    def reach(where: tuple[str, ...], host: str, port: int) -> bool:
        code = f"import socket; socket.create_connection(('{host}', {port}), 3)"
        try:
            kubectl("exec", *where, "--", "/app/bin/python", "-c", code)
        except RuntimeError as e:
            assert "TimeoutError" in str(e) or "ConnectionRefusedError" in str(e), e  # and not a broken test
            return False
        return True

    stranger, gateway = ("-n", WORLD, "deploy/student-b"), ("-n", OURS, "distill-server-0")
    tries = {
        "a stranger reaches the front": (reach(stranger, f"distill.{OURS}", 80), True),
        "a stranger reaches the server": (reach(stranger, f"distill-server.{OURS}", 8080), False),
        "a stranger reaches a spare": (reach(stranger, f"distill-spare.{OURS}", 8080), False),
        "the server reaches the provider": (reach(gateway, f"provider.{WORLD}", 9000), True),
        "the server reaches the cluster's own API": (reach(gateway, "kubernetes.default", 443), False),
    }
    for what, (is_, should) in tries.items():
        print(f"   {what}: {is_}", flush=True)
        assert is_ is should, what


# the faults


def full_disk() -> None:
    with phase("the store's disk is full") as p:
        ask("leaving", "leaving")
        until(lambda: recorded("leaving"), 30, "recorded")
        lost = health()["capture"]["failed"]
        disk("fill")
        time.sleep(HELD / 2)
        p.facts["deletion_meanwhile"] = forget("leaving").status_code
        time.sleep(HELD / 2)
        p.facts["records_lost"] = health()["capture"]["failed"] - lost
        p.holds("records could not be written", p.facts["records_lost"] > 0)
        disk("empty")
        p.recording_is_back()
        p.holds("a deletion that failed can be sent again", forget("leaving").status_code == 200)
        p.holds("and the record is gone", not recorded("leaving"))


def silent_disk() -> None:
    with phase("the store's disk doesn't answer, and a model is stopped by hand", focus="hung") as p:
        disk("stall")
        try:
            time.sleep(2)
            before, began = health()["capture"], time.monotonic()
            r = order("rollback", APP, task="hung")
            p.facts["stop_took_s"] = round(time.monotonic() - began, 2)
            p.holds("the stop says that it isn't on the disk yet", r.json()["not_written_yet"] == ["hung"])
            time.sleep(HELD)
            after = health()["capture"]
            p.holds(
                "nothing could be written",
                after["written"] == before["written"] and after["waiting"] > before["waiting"],
            )
        finally:
            disk("go")
        rolled_back(p, "hung")
        p.recording_is_back()


def scrubber_killed() -> None:
    with phase("the scrubber is killed") as p:
        parent = pid(server()["container"])
        old = on_node("pgrep", "-P", parent, "-f", "spawn_main")
        on_node("pkill", "-9", "-P", parent, "-f", "spawn_main")
        user, began, sent = "after-the-scrubber", time.monotonic(), 0

        def text_again() -> bool:
            nonlocal sent
            if sent <= (time.monotonic() - began) / 2:  # not at every look: they would all wait to be cleaned
                sent += 1
                ask(f"t{sent}", user, "words to keep")
            code = CODER.code("user", "shop", user)
            sql = "SELECT count(*) FROM texts JOIN requests USING (request_id) WHERE user_code = "
            return look_inside(f"{sql}'{code}'")[0][0] > 0

        until(text_again, 120, "scrubbed text is stored again")
        p.facts["text_back_s"] = round(time.monotonic() - began, 1)
        p.holds(
            "another process does the work now", on_node("pgrep", "-P", parent, "-f", "spawn_main") not in ("", old)
        )
        p.recording_is_back()


def no_webhook() -> None:
    with phase("the alert room is gone, and a model is stopped by hand", focus="byhand") as p:
        kubectl("scale", "deploy/room", "-n", WORLD, "--replicas=0")
        kubectl("wait", "pod", "-n", WORLD, "-l", "app=room", "--for=delete", "--timeout=60s")
        began = time.monotonic()
        p.holds("the stop is taken", order("rollback", APP, task="byhand").json()["rolled_back"] == ["byhand"])
        p.facts["stop_took_s"] = round(time.monotonic() - began, 2)
        until(
            lambda: "an alert could not be sent" in kubectl("logs", "-n", OURS, "distill-server-0"),
            60,
            "the alert was given up",
        )
        p.facts["alert_given_up_after_s"] = round(time.monotonic() - began)
        kubectl("scale", "deploy/room", "-n", WORLD, "--replicas=1")
        kubectl("rollout", "status", "deploy/room", "-n", WORLD, "--timeout=60s")
        rolled_back(p, "byhand")
        p.recording_is_back()


def slow_provider() -> None:
    with phase("the provider takes 8 seconds") as p:
        be("provider", delay=8)
        time.sleep(HELD)
        be("provider", delay=0.1)
        time.sleep(9)
        p.recording_is_back()


async def hang(port: int, calls: int, over: asyncio.Event, said: Counter[int]) -> None:
    """The other app's calls, which nobody answers until all of them hang up. Bare sockets, because so many calls in an
    HTTP library would slow down the crowd's own, which run in this process too."""
    body = json.dumps({"model": "big", "messages": [{"role": "user", "content": "take 120 s"}]}).encode()
    head = f"POST /v1/chat/completions HTTP/1.1\r\nHost: distill\r\nAuthorization: Bearer {KEYS['other']}\r\n"
    head += f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"

    async def one(n: int) -> None:
        await asyncio.sleep(n / 300)
        reading, writing = await asyncio.open_connection("127.0.0.1", port)
        writing.write(head.encode() + body)
        answer, end = asyncio.ensure_future(reading.readline()), asyncio.ensure_future(over.wait())
        await asyncio.wait((answer, end), return_when=asyncio.FIRST_COMPLETED)
        said[int(answer.result().split()[1]) if answer.done() and answer.result() else 0] += 1
        for t in (answer, end):
            t.cancel()
        writing.transport.abort()

    await asyncio.gather(*(one(n) for n in range(calls)))


def neighbour() -> None:
    async def all_of_them() -> tuple[Counter[int], Counter[int]]:
        over, front, alone = asyncio.Event(), Counter[int](), Counter[int]()
        through = asyncio.create_task(hang(30080, 300, over, front))
        await asyncio.sleep(3)
        straight = asyncio.create_task(hang(30081, 1_200, over, alone))
        await asyncio.sleep(HELD + 4)
        over.set()
        await asyncio.gather(through, straight)
        return front, alone

    with phase(NEIGHBOUR) as p:
        before = health()["too_many_open"]
        front, alone = asyncio.run(all_of_them())
        hung_up = time.monotonic()
        p.facts["the_other_app_at_the_front"] = {str(k): n for k, n in front.items()}
        p.facts["the_other_app_at_the_server"] = {str(k): n for k, n in alone.items()}  # 0: open until they hung up
        p.holds("calls of the other app waited at the front", front[0] >= 250)
        p.holds("and took every place it has at the server", alone[503] > 100 and health()["too_many_open"] > before)

        def answered() -> bool:
            said = {"model": "big", "messages": [{"role": "user", "content": "Hello again."}]}
            theirs = {"Authorization": f"Bearer {KEYS['other']}"}
            return http.post(f"{SERVER}/chat/completions", headers=theirs, json=said).status_code == 200

        until(answered, 30, "the other app is answered again after its callers hung up")
        p.facts["the_other_app_answered_after_s"] = round(time.monotonic() - hung_up, 1)
        p.recording_is_back()


def nonsense() -> None:
    with phase("a student talks nonsense", focus="sick") as p:
        until(lambda: heard_by("student-a", "sick"), 20, "it is asked")
        began = time.time()
        be("student-a", broken=model("sick"))
        rolled_back(p, "sick")
        p.facts["bad_answers"] = sum(n["at"] >= began for n in heard_by("student-a", "sick"))
        p.holds("people were told", until(lambda: alert("sick"), 20, "an alert"))
        be("student-a", broken="")
        p.recording_is_back()


def dead_student() -> None:
    with phase("a student is dead", focus="dead") as p:
        kubectl("scale", "deploy/student-a", "-n", WORLD, "--replicas=0")
        kubectl("wait", "pod", "-n", WORLD, "-l", "app=student-a", "--for=delete", "--timeout=60s")
        rolled_back(p, "dead")
        time.sleep(HELD / 2)
        p.holds("people were told", until(lambda: alert("dead"), 20, "an alert"))
        kubectl("scale", "deploy/student-a", "-n", WORLD, "--replicas=1")
        kubectl("rollout", "status", "deploy/student-a", "-n", WORLD, "--timeout=60s")
        until(lambda: heard_by("student-a", "watched"), 30, "copies for the model that watches are back")
        p.recording_is_back()


def cut_off_student() -> None:
    with phase("a student can't be reached: every packet is lost", focus="cut") as p:
        ip = kubectl("get", "pod", "-n", WORLD, "-l", "app=student-c", "-o", "jsonpath={.items[0].status.podIP}")
        rule = ("FORWARD", "-d", ip, "-j", "DROP")
        on_node("iptables", "-I", *rule)
        try:
            rolled_back(p, "cut")
            time.sleep(HELD / 2)
        finally:
            on_node("iptables", "-D", *rule)
        p.holds("people were told", until(lambda: alert("cut"), 20, "an alert"))
        p.recording_is_back()


def heard_by(who: str, task: str) -> list[dict[str, Any]]:
    return [n for n in told(who) if n.get("model") == model(task) and n["ask"]]


def alert(task: str) -> bool:
    return any(f"Rolled back shop/web/{task}" in x.get("alert", "") for x in told("room"))


def server_is_back(old: dict[str, Any]) -> None:
    def new() -> bool:
        s = server()
        return (s["uid"], s["restarts"]) != (old["uid"], old["restarts"]) and health()["store"]

    until(new, 240, "the server is back, with its store")


def crash() -> None:
    with phase("the server's process is killed") as p:
        old = server()
        on_node("kill", "-9", pid(old["container"]))
        p.died_at.append(time.time())
        server_is_back(old)
        p.facts["server_back_s"] = round(time.time() - p.died_at[0], 1)
        p.recording_is_back()


def pod_deleted() -> None:
    with phase("the server's pod is deleted without notice") as p:
        old = server()
        process = pid(old["container"])
        began = time.time()
        kubectl("delete", "pod", old["name"], "-n", OURS, "--grace-period=0", "--force")
        until(
            lambda: not on_node("sh", "-c", f"kill -0 {process} 2>/dev/null && echo yes", check=False), 60, "it is dead"
        )
        p.died_at += [began, time.time()]
        server_is_back(old)
        p.facts["server_back_s"] = round(time.time() - began, 1)
        p.recording_is_back()


def hung() -> None:
    with phase(HUNG) as p:
        old = server()
        on_node("kill", "-STOP", pid(old["container"]))  # it still takes connections, and says nothing
        server_is_back(old)
        p.facts["server_back_s"] = round(time.time() - p.fault_at, 1)
        p.recording_is_back()


def out_of_reach() -> None:
    with phase(OUT_OF_REACH) as p:
        ip = server()["ip"]
        rules = [("FORWARD", way, ip, "-j", "DROP") for way in ("-d", "-s")]
        for rule in rules:
            on_node("iptables", "-I", *rule)
        try:
            time.sleep(HELD)
        finally:
            for rule in rules:
                on_node("iptables", "-D", *rule)
        p.recording_is_back()


def front_killed() -> None:
    with phase("one of the two front pods is killed") as p:
        old = next(x for x in pods() if x["part"] == "front")
        on_node("kill", "-9", pid(old["container"]))
        p.died_at.append(time.time())
        time.sleep(HELD)
        now = next(x for x in pods() if x["name"] == old["name"])
        p.holds("it was started again", now["restarts"] > old["restarts"])
        p.recording_is_back()


def update() -> None:
    with phase("everything is updated at once") as p:
        slow: list[httpx.Response] = []
        asker = threading.Thread(target=lambda: slow.append(ask("long", "patient", "take 15 s")))
        asker.start()
        time.sleep(1)
        old, began = pods(), time.time()
        chart = str(ROOT / "deploy/helm/distill")
        run("helm", "upgrade", "distill", chart, "-n", OURS, "--reuse-values", "--set", "podAnnotations.update=second",
            "--wait", "--timeout", "4m")  # fmt: skip
        server_is_back(next(x for x in old if x["part"] == "server"))
        p.facts["update_took_s"] = round(time.time() - began, 1)
        asker.join(60)
        p.holds("an answer of 15 s that had begun before was finished", slow and slow[0].status_code == 200)
        until(lambda: not {x["uid"] for x in old} & {x["uid"] for x in pods()}, 200, "every pod is a new one")
        p.recording_is_back()


def broken_disk() -> None:
    with phase("the store's disk breaks, and a person repairs it") as p:
        lost = health()["capture"]["failed"]
        disk("break")
        time.sleep(HELD)
        p.holds("records could not be written", health()["capture"]["failed"] > lost)
        kubectl("scale", "sts/distill-server", "-n", OURS, "--replicas=0")
        kubectl("wait", "pod/distill-server-0", "-n", OURS, "--for=delete", "--timeout=200s")
        disk("mend")
        kubectl("scale", "sts/distill-server", "-n", OURS, "--replicas=1")
        kubectl("rollout", "status", "sts/distill-server", "-n", OURS, "--timeout=240s")
        p.recording_is_back()


FAULTS = (full_disk, silent_disk, scrubber_killed, no_webhook, slow_provider, neighbour, nonsense, dead_student,
          cut_off_student, crash, pod_deleted, hung, out_of_reach, front_killed, update, broken_disk)  # fmt: skip


# the judgement


def by_ask(*who: str) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for w in who:
        for n in told(w):
            if n.get("ask"):
                out.setdefault(n["ask"], []).append(n)
    return out


def memory() -> dict[str, Any]:
    group = on_node("cat", f"/proc/{pid(server()['container'])}/cgroup").rpartition(":")[2]

    def read(name: str) -> str:
        return on_node("cat", f"/sys/fs/cgroup{group}/{name}", check=False)

    return {
        "server_peak_mb": round(int(read("memory.peak") or 0) / 1e6),
        "killed_as_one": read("memory.oom.group") == "1",
    }


def judge(got: list[Got], provider: dict[str, Any], small: dict[str, Any], stored: set[str]) -> dict[str, Any]:
    bad = {g.ask: why for g in got if (why := wrong(g, provider, small))}
    out = []
    for p in phases:
        mine = [g for g in got if p.began <= g.at < p.ended]
        ways: dict[str, Any] = {}
        for way in WAYS:
            asked = [g for g in mine if g.way == way]
            cut = [g for g in asked if g.ask in bad and cut_short(g, p.died_at)]
            failed = [g for g in asked if g.ask in bad and g not in cut]
            ways[way] = {
                "asked": len(asked), "failed": len(failed), "cut_short": len(cut),
                "last_failure_after_s": round(max((g.at - p.fault_at for g in failed), default=0.0), 1),
                "nobody_answered_for_s": round(silence(got, bad, way, p.began, p.ended), 1),
                "median_s": round(median([g.seconds for g in asked if g.ask not in bad] or [0.0]), 3),
                "slowest_s": round(max((g.seconds for g in asked if g.ask not in bad), default=0.0), 2),
                "why": dict(Counter(bad[g.ask] for g in failed).most_common(4)),
            }  # fmt: skip
        ours = [g for g in mine if g.way != "direct" and g.ask not in bad]
        by = {g.ask: ips.get(provider[g.ask][-1]["from"], "?") if g.ask in provider else "student" for g in ours}
        out.append({
            "phase": p.name, "seconds": round(p.ended - p.began), "ways": ways, **p.facts,
            "answered_by": dict(Counter(by.values())),
            "front_answered_by_a_spare": sum(by[g.ask] == "spare" for g in ours if g.way.startswith("front")),
            "escalated": sum(g.route.startswith("escalated:") for g in ours),
            "by_a_student": sum(g.route.startswith("student:") for g in ours),
            "asked_twice_of_the_provider": sum(len(provider.get(g.ask, ())) > 1 for g in ours),
            "server_answered": sum(w in ("server", "student") for w in by.values()),
            "and_not_recorded": sum(w in ("server", "student") and a not in stored for a, w in by.items()),
            "untrue": p.untrue,
            "not_recorded": [
                {"after_s": round(g.at - p.fault_at, 2), "seconds": round(g.seconds, 2), "kind": g.kind, "way": g.way}
                for g in ours if by[g.ask] in ("server", "student") and g.ask not in stored
            ][:20],
            "who_failed": [
                {"after_s": round(g.at - p.fault_at, 2), "seconds": round(g.seconds, 2), "kind": g.kind, "task": g.task,
                 "status": g.status, "route": g.route, "why": bad[g.ask]}
                for g in mine if g.way.startswith("front") and g.ask in bad
            ][:100],
        })  # fmt: skip
    return {"phases": out}


def bars(found: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def share(way: str, rows: list[dict[str, Any]]) -> float:
        return 1 - sum(f["ways"][way]["failed"] for f in rows) / max(1, sum(f["ways"][way]["asked"] for f in rows))

    silent = [f for f in found if f["phase"] in (HUNG, OUT_OF_REACH)]
    loud = [f for f in found if f not in silent]
    updated = next((f for f in found if "updated" in f["phase"]), {"server_answered": 0, "and_not_recorded": 1})
    student = [f for f in found if f["phase"].startswith("a student")]
    beside = [f for f in found if f["phase"] == NEIGHBOUR]
    asked = sum(f["ways"][way]["asked"] for f in beside for way in ("front", "front, with the SDK"))
    measured = {
        "C1.fail_open": share("front", student + [f for f in found if f["phase"].startswith("the store's")]),
        "S8.rollback_time": max((f.get("rolled_back_after_s", 999.0) for f in student), default=999.0),
        "P7.answered": share("front", [f for f in loud if f["phase"] != "one of the two front pods is killed"]),
        "P7.answered_sdk": share("front, with the SDK", loud),
        "P7.recording_back": max(f.get("recording_back_s", 999.0) for f in found[1:]),
        "P7.rollouts_kept": sum(f["rollouts_kept"] for f in found) / len(found),
        "P7.silent_server": max((f["ways"]["front"]["last_failure_after_s"] for f in silent), default=999.0),
        "P7.neighbour": min((share(way, beside) for way in ("front", "server")), default=0.0) if beside else 0.0,
        "P7.neighbour_recorded": 1 - sum(f["front_answered_by_a_spare"] for f in beside) / asked if asked else 0.0,
        "P7.stop_keeps_records": 1 - updated["and_not_recorded"] / max(1, updated["server_answered"]),
    }
    check = {"==": lambda a, b: a == b, "<=": lambda a, b: a <= b, "<": lambda a, b: a < b, ">=": lambda a, b: a >= b}
    return [
        {"id": b["id"], "measured": measured[b["id"]], "bar": f"{b['op']} {b['value']}",
         "passed": check[b["op"]](measured[b["id"]], b["value"])}
        for file in BARS
        for b in json.loads(file.read_text())["bars"]
        if b["id"] in measured
    ]  # fmt: skip


def proves_something(found: list[dict[str, Any]]) -> list[str]:
    """Why a green result would mean nothing."""
    out = [f"{f['phase']}: not true: {u}" for f in found for u in f["untrue"]]
    for f in found:
        for way, (_, rate, _) in WAYS.items():
            if f["ways"][way]["asked"] < 0.9 * rate * f["seconds"] - 5:
                out.append(f"{f['phase']}: only {f['ways'][way]['asked']} requests went by {way}")
        if f["ways"]["direct"]["failed"]:
            out.append(f"{f['phase']}: the machine lost requests that Distill never saw: {f['ways']['direct']['why']}")
    if len(found) != len(FAULTS) + 1:
        out.append(f"{len(found)} phases of {len(FAULTS) + 1}")
    met = {f["phase"]: f["escalated"] for f in found}
    out += [f"{name}: no request met the student" for name, n in met.items() if name.startswith("a student") and not n]
    return out


if __name__ == "__main__":
    began, facts = time.time(), {}
    walls()
    whole_path(facts)
    everybody_is_let_in()
    crowd = Customers(KEYS["web"], [t for t in TASKS if t != "start"], usual="kept")
    with phase("nothing is wrong") as p:
        time.sleep(HELD)
        p.recording_is_back()
    for fault in FAULTS:
        fault()
    phases[-1].ended = time.time()
    crowd.stop()
    until(nothing_waits, 60, "everything is written")
    time.sleep(1)
    codes = in_the_store()
    stored = {g.ask for g in crowd.got if CODER.code("conversation", "shop", g.ask) in codes}
    result = judge(crowd.got, by_ask("provider"), by_ask("student-a", "student-b", "student-c"), stored)
    verdict, doubts = bars(result["phases"]), proves_something(result["phases"])
    if crowd.waiting:
        doubts.append(f"{len(crowd.waiting)} requests were never finished")
    about = {
        "eval": "P7.chaos",
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
        "commit": os.environ.get("GITHUB_SHA", ""),
        "run": "/".join(os.environ.get(k, "") for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY"))
        + f"/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}",
        "where": f"GitHub Actions, {os.cpu_count()} processors, Linux {platform.release()}, one kind node",
        "rules": [file.relative_to(ROOT).as_posix() for file in BARS],
        "image": json.loads((FOLDER / "values.json").read_text())["image"]["tag"],
        "took_s": round(time.time() - began),
        "passed": all(b["passed"] for b in verdict) and not doubts,
    }
    made = about | {"bars": verdict, "doubts": doubts, "whole_path": facts, "memory": memory(), **result}
    OUT.write_text(json.dumps(made, indent=1) + "\n")
    print("\n")
    for f in made["phases"]:
        ways = "  ".join(
            f"{w}: {r['failed']}/{r['asked']}" + (f" (+{r['cut_short']} cut)" if r["cut_short"] else "")
            for w, r in f["ways"].items()
        )
        print(f"{f['phase'][:58]:58} {ways}")
    for f in made["phases"]:
        for way, r in f["ways"].items():
            if r["why"]:
                print(f"{f['phase'][:40]:40} {way:22} {r['why']}")
    print(*(f"{'ok  ' if b['passed'] else 'MISS'} {b['id']}: {b['measured']} ({b['bar']})" for b in verdict), sep="\n")
    print(*(f"DOUBT {d}" for d in doubts), sep="\n")
    sys.exit(not made["passed"])
