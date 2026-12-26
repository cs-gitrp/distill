"""How well the drift checks tell a drift from ordinary days. The bars: evals/bars/2026-12-26-phase7-k1-drift.json.

    python tools/measure_drift.py practice 3/20    the third of 20 parts, to run beside the others
    python tools/measure_drift.py test 3/20        once, in GitHub Actions ("Drift score")
    python tools/measure_drift.py join *.json      the result, and the bars when no part is missing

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
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import drift_traffic
import numpy as np
from distill_core.store import DAY
from distill_evals import drift
from distill_evals.cache_score import most
from distill_evals.drift import Report, look
from distill_evals.drift_calls import Call, read
from distill_evals.drift_learnt import Learnt, Said
from drift_traffic import DRIFTS, FOLDER, START, Plan, Row, Traffic

if sys.platform == "linux":
    import resource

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


# what is run: for each measurement its plans, in blocks that share a slice, and what the results add up to


def quiet_plans(half: str) -> list[Plan]:
    return [quiet_plan(half, n) for n in range(300)]


def nothing_drifts(plans: Sequence[Plan], all_: Sequence[dict[str, Any]]) -> dict[str, Any]:
    alerts = [a | {"seed": s["seed"], "people": s["people"], "event": s["event"]} for s in all_ for a in s["alerts"]]
    days = sum(s["days"] for s in all_)
    hard = sum(a["verdict"] == "hard" for a in alerts)
    verdicts = sum((Counter(s["verdicts"]) for s in all_), Counter[str]())
    return {
        "slices": len(plans),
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


def burst_plans(half: str) -> list[Plan]:
    days = [random.Random(f"{half}|burst|{n}").randrange(0, 7) for n in range(200)]
    return [Plan(half, 40_000 + n, PEOPLE[n % 4], n // 4, days=16, burst_on=on) for n, on in enumerate(days)]


def one_person(plans: Sequence[Plan], all_: Sequence[dict[str, Any]]) -> dict[str, Any]:
    bad = [b for b in all_ if b["caused"]]
    return {
        "bursts": len(plans),
        "that_cause_an_alert": len(bad),
        "share_95_upper": round(most(len(bad), len(plans)), 4),
        "rollbacks": sum(b["rollback"] for b in all_),
        "in_full": bad[:20],
    }


def planted_plans(half: str) -> list[Plan]:
    return [drift_plan(half, n, kind, SIZES[kind], 200) for n in range(200) for kind in DRIFTS]


def planted(plans: Sequence[Plan], results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for kind in DRIFTS:
        mine = [r for p, r in zip(plans, results, strict=True) if p.drift == kind]
        hours = [r["hours"] for r in mine if r["hours"] is not None]
        out[kind] = {
            "size": SIZES[kind],
            "found": share(len(hours), len(mine)),
            "hours_until_found_median": round(float(np.median(hours)), 1) if hours else None,
            "verdicts": dict(Counter(r["verdict"] for r in mine)),
            "checks": dict(Counter(c for r in mine for c in r["checks"])),
        }
    return out


BLIND = ("2 people a day", "silent", "no text")


def blind_jobs(half: str) -> list[tuple[str, int, str]]:
    return [(half, n, how) for how in BLIND for n in range(100)]


def fine_without_seeing(jobs: Sequence[tuple[str, int, str]], looks_: Sequence[int]) -> dict[str, int]:
    return {how: sum(n for job, n in zip(jobs, looks_, strict=True) if job[2] == how) for how in BLIND}


def smaller_plans(half: str) -> list[Plan]:
    return [
        drift_plan(half, 1_000 + n, kind, size, people)
        for n in range(100)
        for people in VOLUMES
        for kind, sizes in SMALLER.items()
        for size in sizes
    ]


def smallest_found(plans: Sequence[Plan], results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Share found within a day, by size of the drift and people a day."""
    hits, of = Counter[tuple[str, int, float]](), Counter[tuple[str, int, float]]()
    for p, r in zip(plans, results, strict=True):
        hits[str(p.drift), p.people, p.size] += r["hours"] is not None
        of[str(p.drift), p.people, p.size] += 1
    out: dict[str, Any] = {"slices_each": max(of.values()), "calls_a_day": {n: calls_a_day(n) for n in VOLUMES}}
    for kind, sizes in SMALLER.items():
        part = {(n, s): hits[kind, n, s] / max(1, of[kind, n, s]) for n in VOLUMES for s in sizes}
        out[kind] = {
            "found_by_people_and_size": {n: {str(s): round(part[n, s], 2) for s in sizes} for n in VOLUMES},
            "smallest_found_in_9_of_10": {n: next((s for s in sizes if part[n, s] >= 0.9), None) for n in VOLUMES},
        }
    return out


def calls_a_day(people: int) -> int:
    return round(len(Traffic(Plan("practice", 5, people, days=0)).rows) / 28)


TOO_SMALL = {"language_mix": 0.15, "topic": 0.15, "outcomes": 0.12, "length": 1.3}


def patient_plans(half: str) -> list[Plan]:
    return [
        Plan(half, 50_000 + n, 100, n, days=18, drift=kind, size=size, from_day=2.0)
        for n in range(100)
        for kind, size in TOO_SMALL.items()
    ]


def smaller_ones_take_longer(plans: Sequence[Plan], results: Sequence[float | None]) -> dict[str, Any]:
    """Days until a drift that is too small for one day of traffic is found."""
    out = {}
    for kind, size in TOO_SMALL.items():
        mine = [r for p, r in zip(plans, results, strict=True) if p.drift == kind]
        took = [x for x in mine if x is not None]
        out[kind] = {
            "size": size, "people_a_day": 100, "found_in_14_days": share(len(took), len(mine)),
            "days_median": round(float(np.median(took)), 1) if took else None,
        }  # fmt: skip
    return out


Measure = tuple[Callable[[str], Sequence[Any]], Callable[[Any], Any], Callable[[Any, Any], dict[str, Any]], int]
MEASURES: dict[str, Measure] = {
    "nothing_drifts": (quiet_plans, quiet, nothing_drifts, 1),
    "one_person": (burst_plans, burst, one_person, 1),
    "planted_at_200_people_a_day": (planted_plans, found, planted, len(DRIFTS)),
    "fine_without_seeing": (blind_jobs, unseen, fine_without_seeing, 1),
    "smallest_found": (smaller_plans, found, smallest_found, sum(map(len, SMALLER.values()))),
    "smaller_ones_take_longer": (patient_plans, later, smaller_ones_take_longer, len(TOO_SMALL)),
}


def takes() -> dict[str, Any]:
    """One look at a large slice, all in, as the server's helper does it."""
    t = Traffic(Plan("practice", 1, 500, 1, days=8))
    now = t.until + 7 * DAY
    old, new = [[t.asked(r) for r in t.between(a, b)[0]] for a, b in ((START, t.until), (t.until, now))]
    started = time.perf_counter()
    learnt = Learnt([c for r in old if (c := read(r, t.cut))], t.until, t.told(START, t.until))
    look(learnt, [c for r in new if (c := read(r, t.cut))], now, t.told(t.until, now))
    out: dict[str, Any] = {"calls": [len(old), len(new)], "seconds": round(time.perf_counter() - started, 2)}
    if sys.platform == "linux":  # the most this process ever held, with the made-up traffic in it
        out["megabytes_at_most"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    return out


def commit() -> str:
    git = ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    return subprocess.run(git, capture_output=True, text=True, check=True).stdout.strip()


def fingerprint() -> str:
    """Which checks, traffic and texts these are, however a checkout ends its lines."""
    checks = sorted(Path(drift.__file__).parent.glob("drift*.py"))
    files = [*checks, Path(drift_traffic.__file__), *(FOLDER / f"{h}.json" for h in ("practice", "test"))]
    whole = b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in files)
    return f"sha256:{hashlib.sha256(whole).hexdigest()}"


def one_part(half: str, part: int, of: int) -> dict[str, Any]:
    """Its results, by the place of each plan in the list."""
    out: dict[str, Any] = {}
    with ProcessPoolExecutor(int(os.environ.get("JOBS", os.cpu_count() or 1))) as pool:
        for name, (plans, run, _, block) in MEASURES.items():
            all_ = plans(half)
            mine = [i for i in range(len(all_)) if i // block % of == part - 1]
            out[name] = dict(zip(mine, pool.map(run, [all_[i] for i in mine], chunksize=block), strict=True))
    return {"commit": commit(), "half": half, "checks": fingerprint(), "results": out, "a_look_takes": takes()}


def join(files: Sequence[str]) -> dict[str, Any]:
    parts = [json.loads(Path(f).read_text(encoding="utf-8")) for f in files]
    same = {(p["commit"], p["half"], p["checks"]) for p in parts}
    if len(same) != 1:
        sys.exit("These parts are of different checks, halves or commits.")
    ((commit_, half, checks),) = same
    out: dict[str, Any] = {"commit": commit_, "half": half, "made_up": True, "checks": checks}
    complete = True
    for name, (plans, _, adds_up, _) in MEASURES.items():
        results = {int(i): r for p in parts for i, r in p["results"][name].items()}
        all_ = plans(half)
        complete = complete and len(results) == len(all_)
        out[name] = adds_up([all_[i] for i in sorted(results)], [results[i] for i in sorted(results)])
    out["a_look_takes"] = parts[0]["a_look_takes"]
    return out | ({"bars": against_the_bars(out)} if complete else {"bars": "a part is missing"})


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
    what, *rest = sys.argv[1:]
    if what == "join":
        result = join(rest)
    else:
        if what == "test":
            frozen = json.loads((FOLDER / "frozen.json").read_text(encoding="utf-8"))["checks"]
            if frozen != fingerprint():
                sys.exit("The test half is scored once, with the checks that were frozen before.")
        number, _, of = (rest or ["1/1"])[0].partition("/")
        result = one_part(what, int(number), int(of))
    print(json.dumps(result, ensure_ascii=False, indent=1 if what == "join" else None))
