"""Where the server's time goes, seen from outside with py-spy: which thread computes, which one holds Python's lock,
and in which code. Needs py-spy (py-spy.txt) in /tmp/spy and root."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

SPY = "/tmp/spy/bin/py-spy"  # noqa: S108
RATE = 200  # looks a second
WAITS = "_worker ", "Condition.wait ", "EpollSelector.select "  # it can't tell who waits when they are in a container
THREAD = re.compile(r'^thread \((?:0x)?[0-9A-Fa-f]+\)(?:: "?(.*?)"?)?$')


def spy(*args: str) -> str:
    return subprocess.run(["sudo", SPY, *args], check=True, capture_output=True, text=True, timeout=120).stdout


def processor_time(pid: str) -> dict[int, float]:
    """Seconds of each thread so far. Those of DuckDB are no threads of Python's, and py-spy doesn't see them."""
    out = {}
    for task in Path(f"/proc/{pid}/task").iterdir():
        ticks = (task / "stat").read_text().rpartition(")")[2].split()[11:13]
        out[int(task.name)] = sum(map(int, ticks)) / os.sysconf("SC_CLK_TCK")
    return out


def inside(pid: str) -> dict[int, int]:
    """Each thread's number in its container, where py-spy reads it -> its number here."""
    out = {}
    for task in Path(f"/proc/{pid}/task").iterdir():
        said = re.search(r"^NSpid:.*?(\d+)$", (task / "status").read_text(), re.M)
        out[int(said[1] if said else task.name)] = int(task.name)
    return out


def kind(thread: str) -> str:
    return re.sub(r"[-_]?\d+", "", thread.partition(" (")[0]) or "no name"


def count(stacks: str, seconds: float) -> dict[str, Any]:
    """Of lines like `thread (7F): "MainThread";run (app.py:3);send (pool.py:90) 12`: processors, for each thread."""
    own, within, all_ = Counter[tuple[str, str]](), Counter[tuple[str, str]](), Counter[str]()
    for line in stacks.splitlines():
        stack, _, n = line.rpartition(" ")
        first, *frames = stack.split(";")
        found = THREAD.match(first)
        who = kind(found[1] or "") if found else "no name"
        frames = [re.sub(r":\d+\)$", ")", f) for f in (frames if found else [first, *frames])]
        if frames and frames[-1].startswith(WAITS):
            continue
        all_[who] += int(n)
        if frames:
            own[who, frames[-1]] += int(n)
            within.update({(who, f): int(n) for f in set(frames)})

    def table(of: Counter[tuple[str, str]], who: str, most: int) -> dict[str, float]:
        mine = Counter({f: n for (w, f), n in of.items() if w == who})
        return {f: round(n / RATE / seconds, 4) for f, n in mine.most_common(most)}

    return {
        who: {
            "processors": round(n / RATE / seconds, 3),
            "itself": table(own, who, 30),
            "within": table(within, who, 70),
        }
        for who, n in all_.most_common(6)
    }


def look(group: str, wait_s: float, seconds: int) -> dict[str, Any]:
    time.sleep(wait_s)
    pid = min(Path(group, "cgroup.procs").read_text().split(), key=int)
    here = inside(pid)
    names = {
        here.get(t["os_thread_id"]): kind(t.get("thread_name") or "")
        for t in json.loads(spy("dump", "--json", "-p", pid))
    }
    before, began, out = processor_time(pid), time.monotonic(), dict[str, Any]()
    for what, more in (("computing", ()), ("holding_the_lock", ("--gil",))):
        with tempfile.TemporaryDirectory() as folder:
            args = (
                "record",
                "-p",
                pid,
                "-d",
                str(seconds // 2),
                "-r",
                str(RATE),
                "-f",
                "raw",
                "--threads",
                "--nonblocking",
            )
            spy(*args, "-o", f"{folder}/stacks", *more)
            out[what] = count(Path(folder, "stacks").read_text(), seconds // 2)
    took, threads = time.monotonic() - began, Counter[str]()
    for thread, s in processor_time(pid).items():
        threads[names.get(thread, "not Python's")] += (s - before.get(thread, 0.0)) / took
    return {"processors_of_each_thread": {t: round(s, 3) for t, s in threads.most_common()}, "profile": out}
