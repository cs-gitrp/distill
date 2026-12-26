"""How well the drift checks tell a drift from ordinary days. The bars: evals/bars/2026-12-26-phase7-k1-drift.json.

    python tools/measure_drift.py practice [share]    as often as needed, while the checks are being made
    python tools/measure_drift.py test                once, in GitHub Actions ("Drift score")

All traffic is made up (tools/drift_traffic.py). It is read and compared by the very code the server runs; only the
store is left out, and the same sample is drawn without it.
"""

# ruff: noqa: S311 (made-up data)

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import drift_traffic
import numpy as np
from distill_core.store import DAY
from distill_evals import drift
from distill_evals.cache_score import most
from distill_evals.drift import Call, Learnt, Report, Said, look, read
from drift_traffic import DRIFTS, FOLDER, START, Plan, Row, Traffic

EVERY = 0.25  # days between two looks
PEOPLE = (40, 100, 200, 500)
HARD = ("new_tool", "new_language", "prompt_inside")
SIZES = {
    "length": 2.0, "language_mix": 0.30, "topic": 0.30, "outcomes": 0.20, "new_tool": 1.0, "new_language": 0.15,
    "prompt_inside": 1.0, "prompt_outside": 1.0, "slow": 0.40,
}  # fmt: skip
SMALLER = {
    "length": (1.15, 1.3, 1.5, 2.0, 3.0),
    "language_mix": (0.1, 0.15, 0.2, 0.3, 0.4),
    "topic": (0.1, 0.15, 0.2, 0.3, 0.4),
    "outcomes": (0.1, 0.15, 0.2, 0.3, 0.4),
    "new_language": (0.03, 0.05, 0.08, 0.15, 0.3),
}
VOLUMES = (25, 50, 100, 200, 500)


@lru_cache(maxsize=1)
def learnt_from(half: str, seed: int, people: int, app: int, named: bool = True) -> Learnt:
    """The same for every drift of one slice: each begins after it."""
    t = Traffic(Plan(half, seed, people, app, days=0, named=named))
    rows, part = t.between(START, t.until)
    calls = [c for r in rows if (c := read(t.asked(r), t.cut))]
    return Learnt(calls, t.until, t.told(START, t.until), part=part)


class Watched:
    """One slice as the server would look at it."""

    def __init__(self, plan: Plan) -> None:
        self.t = Traffic(plan)
        self.learnt = learnt_from(plan.half, plan.seed, plan.people, plan.app, plan.named)
        self._known: dict[int, tuple[Call, Said]] = {}

    def known(self, r: Row) -> tuple[Call, Said] | None:
        if r.id not in self._known and (c := read(self.t.asked(r), self.t.cut)):
            self._known[r.id] = c, self.learnt.own_words(c)
        return self._known.get(r.id)

    def at(self, days: float, kept_text: bool = True) -> Report:
        """The report of a look that many days after the time the model learnt from."""
        now = self.t.until + days * DAY
        since = max(self.t.until, now - 7 * DAY)
        rows, part = self.t.between(since, now)
        pairs = [p for r in rows if (p := self.known(r))]
        calls, said = [c for c, _ in pairs], [s for _, s in pairs]
        return look(self.learnt, calls, now, self.t.told(since, now), said, kept_text, part)


def looks(first: float, last: float) -> list[float]:
    return [n * EVERY for n in range(math.ceil(first / EVERY), math.floor(last / EVERY) + 1)]


# nothing drifts


def quiet_plan(half: str, n: int, days: int = 28) -> Plan:
    r = random.Random(f"{half}|quiet|{n}")
    event, on = n % 3, r.randrange(2, days - 1)
    return Plan(
        half,
        seed=n,
        people=PEOPLE[n % 4],
        app=n // 4,
        days=days,
        burst_on=on if event == 0 else None,
        silent_on=(on,) if event == 1 else (),
        small_from=on if event == 2 else None,
    )


def quiet(plan: Plan) -> dict[str, Any]:
    """Every look of a slice where nothing drifts, and what a person would have got."""
    w, asked = Watched(plan), set[str]()
    alerts: list[dict[str, Any]] = []
    verdicts, days_off = Counter[str](), set[int]()
    for d in looks(1, plan.days):
        report = w.at(d)
        verdicts[report.verdict] += 1
        new = [f for f in report.drifted if f.check not in asked]
        if report.drifted:
            days_off.add(math.ceil(d))
        if new:
            asked |= {f.check for f in new}
            alerts.append({"day": d, "verdict": report.verdict, "checks": [f.check for f in new], "says": report.says})
    return {
        "seed": plan.seed, "people": plan.people, "app": plan.app, "event": event(plan), "alerts": alerts,
        "verdicts": verdicts, "days_that_look_drifted": len(days_off), "days": plan.days,
    }  # fmt: skip


def event(plan: Plan) -> str:
    if plan.burst_on is not None:
        return "burst"
    return "silent day" if plan.silent_on else "small model takes over" if plan.small_from is not None else "nothing"


def burst(plan: Plan) -> dict[str, Any]:
    """The looks that see the burst, with it and without it."""
    on = plan.burst_on or 0
    with_, without = Watched(plan), Watched(Plan(plan.half, plan.seed, plan.people, plan.app, plan.days))
    caused, hard = set[str](), False
    for d in looks(max(1, on + EVERY), on + 8):
        a, b = with_.at(d), without.at(d)
        caused |= {f.check for f in a.drifted} - {f.check for f in b.drifted}
        hard |= a.verdict == "hard" != b.verdict
    return {"seed": plan.seed, "caused": sorted(caused), "rollback": hard}


# something does


def drift_plan(half: str, n: int, kind: str, size: float, people: int) -> Plan:
    r = random.Random(f"{half}|drift|{n}")
    if kind == "slow":
        return Plan(half, 10_000 + n, people, n, days=20, drift=kind, size=size)
    return Plan(half, 10_000 + n, people, n, days=10, drift=kind, size=size, from_day=r.uniform(1, 8))


def found(plan: Plan) -> dict[str, Any]:
    """When the drift is first seen: hours after it began, or None when a day of it wasn't enough."""
    w, kind = Watched(plan), plan.drift
    begun = plan.from_day
    last = 25 / 40 * 28 if kind == "slow" else math.ceil((begun + 1) / EVERY) * EVERY
    for d in looks(max(1, begun), last):
        report = w.at(d)
        checks = [f.check for f in report.drifted]
        right = {"slow": "language" in checks, "prompt_outside": "prompt" in checks}.get(
            str(kind), report.verdict == "hard" if kind in HARD else report.verdict in ("soft", "hard")
        )
        if right:
            return {"hours": round((d - begun) * 24, 1), "verdict": report.verdict, "checks": checks}
    return {"hours": None, "verdict": report.verdict, "checks": checks}


def later(plan: Plan) -> float | None:
    """The same with as much time as it takes, up to 14 days."""
    w = Watched(plan)
    for d in looks(max(1, plan.from_day), plan.from_day + 14):
        if w.at(d).verdict in ("soft", "hard"):
            return d - plan.from_day
    return None


def unseen(job: tuple[str, int, str]) -> int:
    """Looks that call it fine without having seen enough."""
    half, n, how = job
    if how == "2 people a day":
        w = Watched(Plan(half, 20_000 + n, 200 if n % 2 else 2, n, days=0))
        few = Watched(Plan(half, 30_000 + n, 2, n, days=14))
        few.learnt = w.learnt if n % 2 else few.learnt
        reports = [few.at(d) for d in looks(1, 14)]
    elif how == "silent":
        w = Watched(Plan(half, 20_000 + n, 100, n, days=14, silent_on=tuple(range(4, 14))))
        reports = [w.at(d) for d in looks(12, 14)]
    else:
        w = Watched(Plan(half, 20_000 + n, 100, n, days=8))
        reports = [w.at(d, kept_text=False) for d in looks(1, 8)]
    return sum(r.verdict == "ok" for r in reports)


# counting


def upper_rate(events: int, units: float) -> float:
    """Upper end of the one-sided 95% Poisson interval of a rate."""
    low, high = 0.0, 10.0 + 4 * events
    for _ in range(80):
        m = (low + high) / 2
        few = math.fsum(
            math.exp(-m + i * math.log(m) - math.lgamma(i + 1)) if m else float(i == 0) for i in range(events + 1)
        )
        low, high = (m, high) if few > 0.05 else (low, m)
    return high / units


def share(k: int, n: int) -> dict[str, Any]:
    """With both ends of the two-sided 95% Clopper-Pearson interval."""
    return {
        "share": round(k / n, 4),
        "low": round(1 - most(n - k, n, 0.975), 4),
        "high": round(most(k, n, 0.975), 4),
        "of": n,
    }


def nothing_drifts(half: str, slices: int, run: Run) -> dict[str, Any]:
    all_ = list(run(quiet, [quiet_plan(half, n) for n in range(slices)]))
    alerts = [a | {"seed": s["seed"], "people": s["people"], "event": s["event"]} for s in all_ for a in s["alerts"]]
    days = sum(s["days"] for s in all_)
    hard = sum(a["verdict"] == "hard" for a in alerts)
    verdicts = sum((Counter(s["verdicts"]) for s in all_), Counter[str]())
    return {
        "slices": slices,
        "slice_days": days,
        "alerts": len(alerts),
        "alerts_a_slice_day": round(len(alerts) / days, 6),
        "alerts_a_slice_day_95_upper": round(upper_rate(len(alerts), days), 6),
        "rollbacks": hard,
        "rollbacks_a_slice_day_95_upper": round(upper_rate(hard, days), 6),
        "days_that_look_drifted": sum(s["days_that_look_drifted"] for s in all_),
        "by_check": dict(Counter(c for a in alerts for c in a["checks"])),
        "by_people_a_day": dict(Counter(a["people"] for a in alerts)),
        "by_event": dict(Counter(a["event"] for a in alerts)),
        "verdicts_of_looks": dict(verdicts),
        "in_full": alerts[:40],
    }


def one_person(half: str, bursts: int, run: Run) -> dict[str, Any]:
    plans = []
    for n in range(bursts):
        r = random.Random(f"{half}|burst|{n}")
        plans.append(Plan(half, 40_000 + n, PEOPLE[n % 4], n // 4, days=16, burst_on=r.randrange(0, 7)))
    all_ = list(run(burst, plans))
    bad = [b for b in all_ if b["caused"]]
    return {
        "bursts": bursts,
        "that_cause_an_alert": len(bad),
        "share_95_upper": round(most(len(bad), bursts), 4),
        "rollbacks": sum(b["rollback"] for b in all_),
        "in_full": bad[:20],
    }


def planted(half: str, slices: int, run: Run) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # slice by slice, so that the time each model learnt from is read once
    jobs = [drift_plan(half, n, kind, SIZES[kind], 200) for n in range(slices) for kind in DRIFTS]
    results = list(run(found, jobs))
    for kind in DRIFTS:
        mine = [r for p, r in zip(jobs, results, strict=True) if p.drift == kind]
        hours = [r["hours"] for r in mine if r["hours"] is not None]
        out[kind] = {
            "size": SIZES[kind],
            "found": share(len(hours), len(mine)),
            "hours_until_found_median": round(float(np.median(hours)), 1) if hours else None,
            "verdicts": dict(Counter(r["verdict"] for r in mine)),
            "checks": dict(Counter(c for r in mine for c in r["checks"])),
        }
    return out


def smallest(half: str, slices: int, run: Run) -> dict[str, Any]:
    """Share found within a day, by size of the drift and people a day."""
    jobs = [
        drift_plan(half, 1_000 + n, kind, size, people)
        for people in VOLUMES
        for n in range(slices)
        for kind, sizes in SMALLER.items()
        for size in sizes
    ]
    hits = Counter[tuple[str, int, float]]()
    for p, r in zip(jobs, run(found, jobs), strict=True):
        hits[str(p.drift), p.people, p.size] += r["hours"] is not None
    calls = {n: calls_a_day(half, n) for n in VOLUMES}
    out: dict[str, Any] = {"slices_each": slices, "calls_a_day": calls}
    for kind, sizes in SMALLER.items():
        grid = {n: {str(s): round(hits[kind, n, s] / slices, 2) for s in sizes} for n in VOLUMES}
        reliably = {n: next((s for s in sizes if hits[kind, n, s] >= 0.9 * slices), None) for n in VOLUMES}
        out[kind] = {"found_by_people_and_size": grid, "smallest_found_in_9_of_10": reliably}
    return out


def calls_a_day(half: str, people: int) -> int:
    t = Traffic(Plan(half, 5, people, days=0))
    return round(len(t.rows) / 28)


def how_long(half: str, slices: int, run: Run) -> dict[str, Any]:
    """Days until a drift that is too small for one day of traffic is found."""
    out = {}
    for kind, size in (("language_mix", 0.15), ("topic", 0.15), ("outcomes", 0.12), ("length", 1.3)):
        plans = [Plan(half, 50_000 + n, 100, n, days=18, drift=kind, size=size, from_day=2.0) for n in range(slices)]
        took = [x for x in run(later, plans) if x is not None]
        out[kind] = {
            "size": size, "people_a_day": 100, "found_in_14_days": share(len(took), slices),
            "days_median": round(float(np.median(took)), 1) if took else None,
        }  # fmt: skip
    return out


def takes() -> dict[str, Any]:
    """One look at a large slice, all in, as the server's helper does it."""
    t = Traffic(Plan("practice", 1, 500, 1, days=8))
    now = t.until + 7 * DAY
    old, new = [[t.asked(r) for r in t.between(a, b)[0]] for a, b in ((START, t.until), (t.until, now))]
    started = time.perf_counter()
    learnt = Learnt([c for r in old if (c := read(r, t.cut))], t.until, t.told(START, t.until))
    look(learnt, [c for r in new if (c := read(r, t.cut))], now, t.told(t.until, now))
    return {"calls": [len(old), len(new)], "seconds": round(time.perf_counter() - started, 2)}


Run = Callable[[Callable[[Any], Any], Sequence[Any]], Iterable[Any]]


def commit() -> str:
    git = ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    return subprocess.run(git, capture_output=True, text=True, check=True).stdout.strip()


def fingerprint() -> str:
    """Which checks, traffic and texts these are, however a checkout ends its lines."""
    files = [Path(drift.__file__), Path(drift_traffic.__file__), *(FOLDER / f"{h}.json" for h in ("practice", "test"))]
    whole = b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in files)
    return f"sha256:{hashlib.sha256(whole).hexdigest()}"


def score(half: str, part: float, run: Run) -> dict[str, Any]:
    def some(n: int) -> int:
        return max(4, round(n * part))

    out: dict[str, Any] = {"commit": commit(), "half": half, "made_up": True, "checks": fingerprint()}
    out["nothing_drifts"] = nothing_drifts(half, some(300), run)
    out["one_person"] = one_person(half, some(200), run)
    out["planted_at_200_people_a_day"] = planted(half, some(200), run)
    fine = {
        how: sum(run(unseen, [(half, n, how) for n in range(some(100))]))
        for how in ("2 people a day", "silent", "no text")
    }
    out["fine_without_seeing"] = fine
    out["smallest_found"] = smallest(half, some(100), run)
    out["smaller_ones_take_longer"] = how_long(half, some(100), run)
    out["a_look_takes"] = takes()
    return out


BARS = {"length": 0.9, "language_mix": 0.9, "topic": 0.9, "outcomes": 0.9, "new_tool": 0.99, "new_language": 0.95,
        "prompt_inside": 0.99, "prompt_outside": 0.99, "slow": 0.9}  # fmt: skip


def against_the_bars(s: dict[str, Any]) -> dict[str, dict[str, Any]]:
    quiet_, one = s["nothing_drifts"], s["one_person"]
    out = {
        "K1.false_alerts": (quiet_["alerts_a_slice_day_95_upper"], "<", 0.0016667),
        "K1.false_rollbacks": (quiet_["rollbacks_a_slice_day_95_upper"], "<", 0.0005),
        "K1.one_person": (one["share_95_upper"] if not one["rollbacks"] else 1.0, "<", 0.03),
        "K1.never_fine_without_seeing": (sum(s["fine_without_seeing"].values()), "==", 0),
    }
    for kind, bar in BARS.items():
        out[f"K1.found.{kind}"] = (s["planted_at_200_people_a_day"][kind]["found"]["share"], ">=", bar)
    holds = {"<": lambda a, b: a < b, ">=": lambda a, b: a >= b, "==": lambda a, b: a == b}
    return {
        name: {"value": v, "op": op, "bar": bar, "answer": "passed" if holds[op](v, bar) else "missed"}
        for name, (v, op, bar) in out.items()
    }


if __name__ == "__main__":
    half, part = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    if half == "test":
        frozen = json.loads((FOLDER / "frozen.json").read_text(encoding="utf-8"))["checks"]
        if part != 1.0 or frozen != fingerprint():
            sys.exit("The test half is scored whole and once, with the checks that were frozen before.")
    with ProcessPoolExecutor(int(os.environ.get("JOBS", os.cpu_count() or 1))) as pool:
        result = score(half, part, lambda f, jobs: pool.map(f, jobs, chunksize=max(1, len(DRIFTS))))
    result["bars"] = against_the_bars(result)
    print(json.dumps(result, ensure_ascii=False, indent=1))
