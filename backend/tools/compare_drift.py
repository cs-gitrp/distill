"""Which way of looking for drift to use: Evidently, the population stability index (PSI), two-sample tests over calls,
or our own tests over people. On the practice half only; how the winner is chosen was written down before
(evals/bars/2026-12-26-phase7-k1-drift.json). For docs/product/adr/0019.

    uv pip install evidently==0.7.23 "pandas<3"      # not a dependency of ours; without the pin it can't be imported
    python tools/compare_drift.py raw.json [slices where nothing drifts, slices of each drift]

The scores go to raw.json, which takes most of an hour. If it is there already, only the limits are worked out again.

All get the same calls, read by our own reader, and look once a day at the last day and the last 7. The others get six
columns: length, language, tools, form of the request, words, and how runs went. Each may have a limit of its own.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import zlib
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
from distill_core.store import DAY
from distill_evals.drift_calls import Call, Told
from distill_evals.drift_learnt import Said
from drift_traffic import Plan
from measure_drift import SIZES, Watched, commit, drift_plan, fingerprint, quiet_plan, share

QUIET_ENOUGH = 1 / 600  # alerts per slice and day
SMALLER = {"length": 1.3, "language_mix": 0.15, "topic": 0.15, "outcomes": 0.12, "new_language": 0.08}
BUCKETS = 512
Columns = dict[str, Any]
Scores = dict[str, float]  # column -> how far apart, where 1 is the usual limit


def columns(pairs: Sequence[tuple[Call, Said]], outcomes: Sequence[Told]) -> Columns:
    return {
        "length": np.array([c.size for c, _ in pairs], dtype=np.float64),
        "language": [name for _, (name, _) in pairs],
        "tools": ["+".join(sorted(c.tools)) or "none" for c, _ in pairs],
        "form": [f"{c.shape} {c.inside}" for c, _ in pairs],
        "words": [" ".join(sorted(words)) or "none" for _, (_, words) in pairs],
        "success": ["good" if t.value else "bad" for t in outcomes],
    }


def buckets(texts: Sequence[str]) -> list[list[int]]:
    return [sorted({zlib.crc32(w.encode()) % BUCKETS for w in t.split()}) for t in texts]


# PSI: 0.2 is the usual limit


def psi(old: Columns, new: Columns) -> Scores:
    out = {}
    for name in old:
        if name == "length":
            edges = np.quantile(old[name], np.linspace(0.1, 0.9, 9))
            sides = [np.bincount(np.searchsorted(edges, x[name]), minlength=10) for x in (old, new)]
        elif name == "words":
            sides = [np.bincount([b for t in buckets(x[name]) for b in t], minlength=BUCKETS) for x in (old, new)]
        else:
            names = sorted({*old[name], *new[name]})
            sides = [np.array([Counter(x[name])[n] for n in names]) for x in (old, new)]
        p, q = (np.maximum(s / max(1, int(s.sum())), 1e-4) for s in sides)
        out[name] = float(((q - p) * np.log(q / p)).sum()) / 0.2
    return out


# two-sample tests that take every call for an opinion of its own: 0.05, shared among the columns, is the usual limit


def by_call(old: Columns, new: Columns) -> Scores:
    limit = -math.log10(0.05 / len(old))
    out = {}
    for name in old:
        a, b = old[name], new[name]
        if name == "length":
            every = np.sort(np.concatenate([a, b]))
            far = np.abs(
                np.searchsorted(np.sort(a), every, "right") / len(a)
                - np.searchsorted(np.sort(b), every, "right") / len(b)
            )
            much = far.max() * math.sqrt(len(a) * len(b) / (len(a) + len(b)))
            surely = max(0.0, (2 * much**2 - math.log(2)) / math.log(10))
        elif name == "words":
            surely = _tail(_reader(buckets(a), buckets(b)))
        else:
            names = sorted({*a, *b})
            table = np.array([[Counter(x)[n] for n in names] for x in (a, b)], dtype=np.float64)
            usual = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / table.sum()
            df = len(names) - 1
            chi = float(((table - usual) ** 2 / usual).sum())
            # Wilson and Hilferty's way to a normal deviate
            surely = _tail(((chi / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))) if df else 0.0
        out[name] = surely / limit
    return out


def _tail(z: float) -> float:
    """How sure: minus the logarithm of the chance, also where that is too small for a float."""
    if z <= 0:
        return 0.0
    if z < 30:
        return -math.log10(math.erfc(z / math.sqrt(2)))
    return (z * z / 2 + math.log(z * math.sqrt(math.pi / 2))) / math.log(10)


def _reader(old: list[list[int]], new: list[list[int]]) -> float:
    """A classifier two-sample test: learns from every other call, and is judged by the rest."""
    count = [np.ones(BUCKETS), np.ones(BUCKETS)]
    for c, side in zip(count, (old, new), strict=True):
        for t in side[::2]:
            c[t] += 1
    weight = np.log(count[1] / (len(new[::2]) + 2)) - np.log(count[0] / (len(old[::2]) + 2))
    a, b = (np.array([weight[t].mean() if t else 0.0 for t in side[1::2]]) for side in (old, new))
    if not len(a) or not len(b):
        return 0.0
    s = np.sort(a)
    above = (np.searchsorted(s, b, "left") + np.searchsorted(s, b, "right")).mean() / (2 * len(a))
    return float((above - 0.5) / math.sqrt((len(a) + len(b) + 1) / (12 * len(a) * len(b))))


# Evidently, as it comes: it picks a test for each column, and its limit


def evidently(old: Columns, new: Columns) -> Scores:
    ev, presets, pd = (import_module(m) for m in ("evidently", "evidently.presets", "pandas"))
    out: Scores = {}
    calls = [n for n in old if n != "success"]
    kinds = {
        "numerical_columns": ["length"],
        "text_columns": ["words"],
        "categorical_columns": ["language", "tools", "form"],
    }
    for names, how in ((calls, kinds), (["success"], {"categorical_columns": ["success"]})):
        if not all(len(x[names[0]]) for x in (old, new)):
            continue
        what = ev.DataDefinition(**how)
        now, before = (
            ev.Dataset.from_pandas(pd.DataFrame({n: x[n] for n in names}), data_definition=what) for x in (new, old)
        )
        for m in ev.Report([presets.DataDriftPreset()]).run(now, before).dict()["metrics"]:
            config = m["config"]
            if "column" not in config:
                continue
            value, limit = float(m["value"]), float(config["threshold"])
            p_value = "p_value" in config["method"] or "p-value" in config["method"]
            sure = math.log(max(value, 1e-300)) / math.log(limit) if p_value else value / limit
            out[config["column"]] = sure
    return out


METHODS: dict[str, Callable[[Columns, Columns], Scores]] = {"psi": psi, "tests over calls": by_call}


def watch(job: tuple[Plan, list[float]]) -> list[dict[str, Any]]:
    """What each method says at each look."""
    plan, at = job
    w = Watched(plan)
    old = columns(list(zip(w.learnt.task, map(w.learnt.own_words, w.learnt.task), strict=True)), w.learnt.outcomes)
    methods = METHODS | ({"evidently": evidently} if find_spec("evidently") else {})
    out = []
    for d in at:
        report = w.at(d)
        now = w.t.until + d * DAY
        said: dict[str, Any] = {"ours": {f.check: 1.0 for f in report.drifted}}
        took = defaultdict[str, float](float)
        for name, method in methods.items():
            scores: Scores = {}
            for days in (1, 7):
                since = max(w.t.until, now - days * DAY)
                rows, _ = w.t.between(since, now)
                pairs = [w.known(r) for r in rows]
                started = time.perf_counter()
                if new := [p for p in pairs if p]:
                    found = method(old, columns(new, w.t.told(since, now)))
                    scores |= {f"{column}, {days} days": x for column, x in found.items() if not math.isnan(x)}
                took[name] += time.perf_counter() - started
            said[name] = scores
        out.append({"day": d, "says": said, "seconds": dict(took)})
    return out


# limits


def alerts(looks: Sequence[Mapping[str, Any]], method: str, limits: Mapping[str, float]) -> set[str]:
    """Columns a person would hear of. Each asks once, however long it goes on, over whichever days."""
    return {
        column.split(",")[0]
        for x in looks
        for column, score in x["says"][method].items()
        if score > limits.get(column, 0.9999)
    }


def quiet_limits(slices: Sequence[Sequence[Mapping[str, Any]]], method: str, allowed: int) -> dict[str, float]:
    """Limits that let through as many false alerts as are allowed. Each column begins at its highest score where
    nothing drifts, and step by step the one goes down whose limit falls most by letting one more slice through."""
    highest: defaultdict[str, list[float]] = defaultdict(list)
    for looks in slices:
        here: defaultdict[str, float] = defaultdict(float)
        for x in looks:
            for column, score in x["says"][method].items():
                here[column] = max(here[column], score)
        for column, score in here.items():
            highest[column].append(score)
    steps = {c: sorted({0.0, *scores}, reverse=True) for c, scores in highest.items()}
    at = dict.fromkeys(steps, 0)

    def limits(more: str = "") -> dict[str, float]:
        return {c: x[at[c] + (c == more)] for c, x in steps.items()}

    while True:
        falls = {c: x[at[c] + 1] / x[at[c]] for c, x in steps.items() if x[at[c]] > 0}
        for c in sorted(falls, key=lambda c: falls[c]):
            if sum(len(alerts(looks, method, limits(c))) for looks in slices) <= allowed:
                at[c] += 1
                break
        else:
            return limits()


def drifts(each: int) -> list[Plan]:
    return [
        drift_plan("practice", n, kind, size, people)
        for n in range(each)
        for sizes, people in ((SIZES, 200), (SMALLER, 100))
        for kind, size in sizes.items()
    ]


def scores(quiet: int, each: int) -> dict[str, Any]:
    """What every method says at every look, before anybody sets a limit."""
    quiet_jobs = [(quiet_plan("practice", n), [float(d) for d in range(1, 29)]) for n in range(quiet)]
    late = [float(d) for d in range(1, 18)]  # 25 of 40 points
    drift_jobs = [(p, late if p.drift == "slow" else [p.from_day + 1]) for p in drifts(each)]
    with ProcessPoolExecutor(int(os.environ.get("JOBS", os.cpu_count() or 1))) as pool:
        still = list(pool.map(watch, quiet_jobs))
        moved = list(pool.map(watch, drift_jobs, chunksize=len(SIZES) + len(SMALLER)))
    return {"commit": commit(), "checks": fingerprint(), "each": each, "still": still, "moved": moved}


def compared(raw: Mapping[str, Any]) -> dict[str, Any]:
    still, moved, each, plans = raw["still"], raw["moved"], raw["each"], drifts(raw["each"])
    days = sum(len(x) for x in still)
    allowed = math.floor(days * QUIET_ENOUGH)
    out: dict[str, Any] = {
        "commit": raw["commit"], "half": "practice", "made_up": True, "checks": raw["checks"],
        "slice_days_where_nothing_drifts": days, "alerts_allowed": allowed, "slices_of_each_drift": each,
        "sizes_at_200_people_a_day": SIZES, "smaller_at_100_people_a_day": SMALLER, "methods": {},
    }  # fmt: skip
    for method in still[0][0]["says"]:
        usual: dict[str, float] = {}
        ways = {"usual limits": usual}
        if method != "ours":
            ways["quiet enough"] = quiet_limits(still, method, allowed)
        seconds = [x["seconds"].get(method, 0.0) for looks in still + moved for x in looks]
        mine: dict[str, Any] = {"seconds_a_look": round(float(np.mean(seconds)), 3)} if method != "ours" else {}
        for way, limits in ways.items():
            false = Counter(c for looks in still for c in alerts(looks, method, limits))
            hits = Counter(
                (p.people, str(p.drift)) for p, looks in zip(plans, moved, strict=True) if alerts(looks, method, limits)
            )
            mine[way] = {
                "false_alerts": sum(false.values()),
                "false_alerts_by_column": dict(false),
                "slices_with_one": sum(bool(alerts(looks, method, limits)) for looks in still),
                "found": round(sum(hits[200, kind] for kind in SIZES) / each / len(SIZES), 4),
                "found_by_kind": {kind: share(hits[200, kind], each) for kind in SIZES},
                "smaller_found": round(sum(hits[100, kind] for kind in SMALLER) / each / len(SMALLER), 4),
                "smaller_by_kind": {kind: share(hits[100, kind], each) for kind in SMALLER},
                "limits": {c: round(x, 3) for c, x in sorted(limits.items())},
            }
        out["methods"][method] = mine
    return out


if __name__ == "__main__":
    os.environ["ITERATIVE_DO_NOT_TRACK"] = "1"  # Evidently's own statistics of who uses it
    file, *sizes = sys.argv[1:]
    if not Path(file).exists():
        n, m = map(int, sizes or ("100", "40"))
        Path(file).write_text(json.dumps(scores(n, m)), encoding="utf-8")
    print(json.dumps(compared(json.loads(Path(file).read_text(encoding="utf-8"))), indent=1))
