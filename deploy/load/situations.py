"""What the gateway has to hold besides many short answers, each situation in a cluster of its own.

    python situations.py <folder from make_world.py> <result.json> <which>

    slow      models that take 3 s, so that hundreds of calls are open at once. Bars: P7.slow_models*
    still     the store's disk answers nothing for as long as the requests are measured. Bars: P7.still_store*
    readers   200 clients read a streamed answer at 1 KB a second beside ordinary requests. Bar: P7.slow_readers
    steps <s> how many requests a second one server takes within the bar when the model takes that long
    writer    how many records a second the store's writer manages alone (writer.py)
    profile   which code the server's time goes to, at 200 a second (profile.py)

The bars are in evals/bars/2027-01-02-phase7-load-as-it-is.json. Every situation has to prove that it was there: the
provider counts how many calls each part had open at once, the kernel says that the disk was suspended, the readers say
how long they read. What can't be shown is a doubt, and a doubt fails the run. A missed bar doesn't: it is written down.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import duckdb
from distill_core.codes import Coder

import load
import profile_server
from load import CARRIES, FRONT, ROOT, k6, memory_used, pods, processors_used, read, recorded, run, this_run

HERE = Path(__file__).parent
RULE = "evals/bars/2027-01-02-phase7-load-as-it-is.json"
BARS = {b["id"]: b for b in json.loads((ROOT / RULE).read_text())["bars"]}
STORE, DISK = Path("/mnt/distill/store"), ROOT / "deploy/chaos/disk.sh"
WARM, SECONDS = 12, 60  # the first seconds are asked and not counted, so that all that counts meets the same situation
WRITTEN_WITHIN = 120.0
STEPS = 100, 150, 200, 300, 400
READERS, READ_KB, KB_A_SECOND = 200, 20, 1.0


def provider(path: str) -> dict[str, dict[str, int]]:
    with urllib.request.urlopen(f"http://127.0.0.1:30090/{path}", timeout=60) as r:
        about: dict[str, dict[str, int]] = json.load(r)
    return about


def by_part(counted: dict[str, int], of: list[dict[str, str]]) -> dict[str, int]:
    """The provider knows addresses. Whatever isn't a pod of ours came straight to it."""
    parts = {p["ip"]: p["part"] for p in of}
    out = {"server": 0, "spares": 0, "direct": 0}
    for ip, n in counted.items():
        out[parts.get(ip, "direct")] += n
    return out


def until(done: Callable[[], Any], seconds: float) -> float | None:
    """How long it took, or None when it didn't happen in that time."""
    began = time.monotonic()
    while not done():
        if time.monotonic() - began > seconds:
            return None
        time.sleep(0.2)
    return round(time.monotonic() - began, 1)


class Watch:
    """Looks at the server every second: what waits to be written, and how much memory it takes."""

    def __init__(self, of: list[dict[str, str]]) -> None:
        self._of, self._over, self.rows = of, threading.Event(), list[dict[str, Any]]()
        self._thread = threading.Thread(target=self._look, daemon=True)
        self._thread.start()

    def _look(self) -> None:
        while not self._over.wait(1):
            row: dict[str, Any] = {"at": time.time(), "mb": memory_used(self._of)}
            try:
                row |= recorded()
            except OSError as e:
                row["no_answer"] = type(e).__name__
            self.rows.append(row)

    def end(self) -> None:
        self._over.set()
        self._thread.join()

    def line(self, since: float, until: float) -> list[int]:
        return [r["waiting"] for r in self.rows if since <= r["at"] <= until and "waiting" in r]

    def most_memory(self, since: float, until: float) -> dict[str, int]:
        rows = [r["mb"] for r in self.rows if since <= r["at"] <= until]
        return {part: max(r[part] for r in rows) for part in rows[0]} if rows else {}


def conversations_in_the_store() -> set[str]:
    """Whose calls are recorded as answered. Reads a copy, which may be torn: then another one."""
    for _ in range(20):
        try:
            with tempfile.TemporaryDirectory() as folder:
                for f in STORE.glob("traces.duckdb*"):
                    if not f.name.endswith(".fresh"):
                        shutil.copy(f, folder)
                with duckdb.connect(f"{folder}/traces.duckdb") as db:
                    sql = "SELECT conversation_code FROM requests WHERE status = 200 AND conversation_code IS NOT NULL"
                    return {code for (code,) in db.execute(sql).fetchall()}
        except (duckdb.Error, OSError):
            time.sleep(1)
    raise RuntimeError("the store can't be read")


def ask(
    folder: Path, rate: int, takes: float, mark: str = "", meanwhile: Callable[[float], dict[str, Any]] | None = None
) -> dict[str, Any]:
    """One rate for a minute. `meanwhile` is called when the first request has reached the provider, and hears when."""
    keys, out, of = json.loads((folder / "keys.json").read_text()), Path(tempfile.mkdtemp()) / "k6.json", pods()
    everything = rate * 5 / 4  # with those straight to the provider
    found: dict[str, Any] = {"requests_a_second": rate, "seconds": SECONDS, "the_model_takes_s": takes}
    provider("new")
    before, had, rested = processors_used(of), recorded(), memory_used(of)
    watch, began = Watch(of), time.monotonic()
    more = {"MARK": mark} if mark else {}
    people = max(1500, round(1.2 * everything * (takes + 0.5)))  # who can wait for an answer at once
    asking = k6(
        out, RATE=rate, SECONDS=SECONDS, WARM=WARM, TURNS=FRONT, TAKES=takes, KEY=keys["web"], VUS=people, **more
    )
    while not provider("seen")["warm"]:
        time.sleep(0.1)
        if asking.poll() is not None:
            raise RuntimeError("k6 asked nothing")
    first = time.time()
    extra = meanwhile(first) if meanwhile else {}
    if asking.wait():
        raise RuntimeError("k6 failed")
    used, took, ended = processors_used(of), time.monotonic() - began, time.time()
    seen = provider("seen")
    written = until(lambda: not recorded()["waiting"], WRITTEN_WITHIN)
    now = recorded()
    watch.end()
    found |= read(json.loads(out.read_text()), FRONT) | extra
    found["asked_of_the_provider_by"] = by_part(seen["asked"], of)
    found["asked_in_the_first_seconds_by"] = by_part(seen["warm"], of)
    found["open_at_once"] = by_part(seen["most_open"], of)
    found["processors_busy"] = {part: round((used[part] - before[part]) / took, 2) for part in used}
    found["memory_mb"] = {"before": rested, "most": watch.most_memory(first, ended), "after": memory_used(of)}
    found["records"] = {k: now[k] - had[k] for k in ("written", "dropped", "failed")}  # with the first seconds
    line = watch.line(first + WARM, first + WARM + SECONDS)
    found["waiting_to_be_written"] = {
        "most": max(line, default=0),
        "every_5_s": line[::5],
        "all_written_after_s": written,
    }
    found["the_server_did_not_answer_our_look"] = sum("no_answer" in r for r in watch.rows)
    if mark:
        code = Coder(keys["code"].encode()).code
        there, asked = conversations_in_the_store(), range(round(everything * (WARM + SECONDS + 2)))
        kept = {
            when: len(there & {code("conversation", "shop", f"{mark}-{when}{n}") for n in asked})
            for when in ("", "warm-")
        }
        found["in_the_store"], found["of_the_first_seconds_in_the_store"] = kept[""], kept["warm-"]
        found["recorded_share"] = round(kept[""] / max(1, found["front"]["n"]), 4)
    print(json.dumps(found, indent=1), flush=True)
    return found


def doubts_about(f: dict[str, Any], way: str = "") -> list[str]:
    """Why this step proves nothing."""
    name = f"{f['requests_a_second']} a second{way}"
    straight = f["direct"]["p99"] - 1000 * f["the_model_takes_s"]
    out = [f"{name}: the provider itself was {straight:.0f} ms late"] if straight > load.BAR["value"] else []
    out += [f"{name}: {f['not_sent']} could not be sent"] if f["not_sent"] else []
    should = f["requests_a_second"] * f["the_model_takes_s"]
    there = f["open_at_once"]["server"] + f["open_at_once"]["spares"]
    return out + ([f"{name}: only {there} calls were open at once, not {should:.0f}"] if there < 0.9 * should else [])


def slow(folder: Path) -> dict[str, Any]:
    found = [ask(folder, rate, 3, f"slow{rate}") for rate in (50, 200, 1000)]
    usual, most = found[:2], found[2]
    machine = doubts_about(most)
    return {
        "steps": found,
        "bars": [
            verdict("P7.slow_models", max(added(f) for f in usual), all(whole(f) for f in usual)),
            verdict("P7.slow_models_1000", added(most), whole(most))
            | ({"the_machine_is_why": machine} if machine else {}),
            verdict("P7.slow_models_recorded", min(f["recorded_share"] for f in usual)),
        ],
        "doubts": [d for f in usual for d in doubts_about(f)],
    }


@contextmanager
def frozen() -> Iterator[None]:
    subprocess.run(["sudo", str(DISK), "stall"], check=True)
    try:
        yield
    finally:
        subprocess.run(["sudo", str(DISK), "go"], check=True)


def suspended() -> bool:
    return "SUSPENDED" in run("sudo", "dmsetup", "info", "distill-store")


def still(folder: Path) -> dict[str, Any]:
    def during(first: float) -> dict[str, Any]:
        time.sleep(max(0.0, first + WARM - 4 - time.time()))
        with frozen():
            time.sleep(1.5)
            since, was, really = time.time(), recorded(), suspended()
            time.sleep(max(0.0, first + WARM + SECONDS + 1 - time.time()))
            now, really = recorded(), really and suspended()
            about = {
                "disk_stood_still_s": round(time.time() - since),
                "suspended_says_the_kernel": really,
                "written_meanwhile": now["written"] - was["written"],
                "waiting_at_the_end": now["waiting"],
            }
        return about

    found, doubts = [], []
    for rate in (50, 200):
        f = ask(folder, rate, 0.05, f"still{rate}", during)
        # a spare records nothing whatever the disk does, and the bar is about those the server answered
        answered = f["asked_of_the_provider_by"]["server"] + f["asked_in_the_first_seconds_by"]["server"]
        f["kept_share"] = round((f["in_the_store"] + f["of_the_first_seconds_in_the_store"]) / max(1, answered), 4)
        found.append(f)
        doubts += doubts_about(f)
        if not f["suspended_says_the_kernel"] or f["written_meanwhile"] or f["disk_stood_still_s"] < SECONDS:
            doubts.append(f"{rate} a second: the disk didn't stand still all the time")
    return {
        "steps": found,
        "bars": [
            verdict("P7.still_store", max(added(f) for f in found), all(whole(f) for f in found)),
            verdict("P7.still_store_kept", min(f["kept_share"] for f in found)),
        ],
        "doubts": doubts,
    }


def lines_to(of: list[dict[str, str]], part: str) -> dict[str, int]:
    """Calls that are open at a part, and how many bytes of answers wait there for somebody who reads slowly."""
    n = waiting = 0
    for p in of:
        if p["part"] == part:
            pid = Path(p["group"], "cgroup.procs").read_text().split()[0]
            ss = run("sudo", "nsenter", "-t", pid, "-n", "ss", "-tnH", "state", "established", "sport", "=", ":8080")
            for row in map(str.split, ss.splitlines()):
                ours = next(i for i, word in enumerate(row) if word.endswith(":8080"))
                n, waiting = n + 1, waiting + int(row[ours - 1])
    return {"open": n, "bytes_not_read_yet": waiting}


def not_read_yet(node: str) -> int:
    """Bytes that have reached the slow readers' side, and that they haven't taken."""
    rows = map(str.split, run("ss", "-tnH", "state", "established", "dst", node).splitlines())
    return sum(int(row[-4]) for row in rows)


def readers(folder: Path) -> dict[str, Any]:
    keys, out = json.loads((folder / "keys.json").read_text()), Path(tempfile.mkdtemp()) / "readers.json"
    # not through this machine's own address: Docker's proxy there would read fast, and keep it all
    node = run("docker", "inspect", "-f", "{{.NetworkSettings.Networks.kind.IPAddress}}", "distill-control-plane")
    of, one_takes = pods(), READ_KB / KB_A_SECOND

    def during(first: float) -> dict[str, Any]:
        time.sleep(max(0.0, first + WARM + SECONDS / 2 - time.time()))
        middle = {part: lines_to(of, part) for part in ("front", "server", "spares")}
        middle["readers"] = {"bytes_not_read_yet": not_read_yet(node)}
        return {"in_the_middle": middle, "measured_from": first + WARM}

    going = subprocess.Popen(
        [sys.executable, str(HERE / "slow_readers.py"), node, keys["web"], str(out)]
        + [str(x) for x in (READERS, READ_KB, KB_A_SECOND, one_takes + WARM + SECONDS + 20)]
    )
    time.sleep(one_takes)  # all of them are reading by now
    f = ask(folder, 50, 0.05, "readers", during)
    if going.wait(120):
        raise RuntimeError("the slow readers failed")
    they, began = json.loads(out.read_text()), f.pop("measured_from")
    at_once = [n for at, n in they.pop("reading") if began <= at <= began + SECONDS]
    f["slow_readers"] = they | {"reading_at_once_at_least": min(at_once, default=0)}
    doubts = doubts_about(f)
    if f["slow_readers"]["reading_at_once_at_least"] < 0.95 * READERS:
        doubts.append(f"only {f['slow_readers']['reading_at_once_at_least']} were reading at once")
    if they["shortest_s"] < 0.95 * READ_KB / KB_A_SECOND:
        doubts.append(f"one had read everything after {they['shortest_s']} s")
    right = whole(f) and not they["wrong"]
    return {"steps": [f], "bars": [verdict("P7.slow_readers", added(f), right)], "doubts": doubts}


def steps(folder: Path, takes: float) -> dict[str, Any]:
    keep = json.loads((folder / "values.json").read_text())["apps"][0]["keep"]
    found = [ask(folder, rate, takes) for rate in STEPS]
    met = [f["requests_a_second"] for f in found if f["passed"]]
    below = [r for r in met if all(s in met for s in STEPS if s < r)]
    doubts = [d for f in found if f["passed"] for d in doubts_about(f)]
    return {
        "recording": keep != "off",
        "steps": found,
        "highest_rate_that_meets_15_ms": max(below, default=None),
        "doubts": doubts
        + [f"{f['requests_a_second']}: it was recorded" for f in found if keep == "off" and f["records"]["written"]],
    }


def writer(folder: Path) -> dict[str, Any]:
    image = json.loads((folder / "values.json").read_text())["image"]
    run("kubectl", "scale", "sts/distill-server", "-n", "distill", "--replicas=0")
    run("kubectl", "wait", "pod/distill-server-0", "-n", "distill", "--for=delete", "--timeout=200s")
    said = subprocess.run(
        ["docker", "run", "--rm", "-v", f"{STORE}:/data", "-v", f"{HERE}:/load:ro", "--entrypoint", "/app/bin/python",
         f"{image['repository']}:{image['tag']}", "/load/writer.py", "/data"],
        check=True, stdout=subprocess.PIPE, text=True,
    ).stdout  # fmt: skip
    return json.loads(said) | {"doubts": []}


def profile(folder: Path) -> dict[str, Any]:
    server = next(p for p in pods() if p["part"] == "server")
    found = []
    for rate, takes in ((200, 0.05), (200, 3)):
        found.append(ask(folder, rate, takes, meanwhile=lambda _: profile_server.look(server["group"], WARM, 50)))
    return {"about": "the profiler itself slows the server: no bar is judged here", "steps": found, "doubts": []}


def added(f: dict[str, Any]) -> float:
    return float(f["added_by_front"]["p99"])


def whole(f: dict[str, Any]) -> bool:
    return not f["front"]["failed"] and not f["not_sent"]


def verdict(name: str, measured: float, whole: bool = True) -> dict[str, Any]:
    b = BARS[name]
    good = {"<": measured < b["value"], ">=": measured >= b["value"], "==": measured == b["value"]}[b["op"]]
    return {
        "id": name,
        "measured": measured,
        "bar": f"{b['op']} {b['value']}",
        "nothing_failed": whole,
        "met": good and whole,
    }


if __name__ == "__main__":
    folder, out, which, *more = Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:]
    does = {"slow": slow, "still": still, "readers": readers, "steps": steps, "writer": writer, "profile": profile}
    made = {
        "situation": " ".join([which, *more]),
        **this_run(),
        "tried": os.environ.get("TRY", ""),
        "rule": RULE,
        **does[which](folder, *map(float, more)),
    }
    out.write_text(json.dumps(made, indent=1) + "\n")
    print(json.dumps({k: v for k, v in made.items() if k != "steps"}, indent=1))
    for b in made.get("bars", ()):
        print(f"{'ok  ' if b['met'] else 'MISS'} {b['id']}: {b['measured']} ({b['bar']})")
    failed = [
        f"{f['requests_a_second']} a second: {f['front']['failed']} failed"
        for f in made.get("steps", ())
        if f["requests_a_second"] <= CARRIES and f["front"]["failed"]
    ]
    print(*(f"DOUBT {d}" for d in made["doubts"]), *failed, sep="\n")
    sys.exit(bool(made["doubts"] or failed))
