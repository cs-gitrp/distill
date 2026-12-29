"""Tries the router (ADR-0029) on questions that many models have answered and that were marked by rule.

    python tools/measure_router.py <folder of jobs> <out.json> [--seed 0] [--without <other folder of jobs>]

The jobs are made by `tools/router_jobs.py`. In each, the best model plays the original, and the best three of those
that write less than half as much play small ones. Where nobody writes that little there is nothing to route, and the
job counts as one in which the router is no better than a draw. A small one's answer is worse where the original was
right and it was not. Then the same thing twenty times: of the questions, 60 in 100, drawn anew, are what was seen in
shadow. The router learns from them, and the other 40 say what it does. Beside it stands one that draws lots, under the
same promise, and one that has to choose before the small one answers, from the question alone.
Questions that are in the `--without` folder too are left out: a third of one exam job had been practised on.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from distill_core.risk import PLACES, Risk, marks
from distill_evals.cache_score import most
from distill_evals.risk import PROMISE, learn_from, numbers, table

ROUNDS, SEEN = 20, 0.6
OF_ANSWER = 6  # the numbers from here on are the answer's
NO_MODEL = {"openrouter"}  # a router itself
Told = list[Any]  # right, cost, tokens written, end of the answer, whether it could be read


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("jobs", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--without", type=Path)
    args = a.parse_args()
    known = {plain(q) for f in args.without.glob("*.json") for q in read(f)["questions"]} if args.without else set()
    jobs = {}
    for file in sorted(args.jobs.glob("*.json")):
        jobs[file.stem] = tried(new_ones(read(file), known), args.seed)
        print(file.stem, json.dumps({k: v for k, v in jobs[file.stem].items() if k != "pairs"}), flush=True)
    result = {
        "commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip(),
        "promise": PROMISE,
        "rounds": ROUNDS,
        "seen_in_shadow": SEEN,
        "seed": args.seed,
        "without": args.without.name if args.without else None,
        "all": together(list(jobs.values())),
        "ms_for_one_answer": how_fast(args.jobs),
        "jobs": jobs,
    }
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in result.items() if k != "jobs"}, indent=1))


def read(file: Path) -> dict[str, Any]:
    job: dict[str, Any] = json.loads(file.read_text(encoding="utf-8"))
    return job


def plain(question: str) -> str:
    return re.sub(r"\W+", "", question.lower())


def new_ones(job: dict[str, Any], known: set[str]) -> dict[str, Any]:
    """The job without the questions somebody has practised on, and each of the rest once."""
    seen, keep = set(known), []
    for i, q in enumerate(job["questions"]):
        if (k := plain(q)) not in seen:
            seen.add(k)
            keep.append(i)
    return {
        "questions": [job["questions"][i] for i in keep],
        "models": {m: [r[i] for i in keep] for m, r in job["models"].items()},
        "left_out": len(job["questions"]) - len(keep),
    }


def tried(job: dict[str, Any], seed: int) -> dict[str, Any]:
    models: dict[str, list[Told]] = {m: r for m, r in job["models"].items() if m not in NO_MODEL}
    right = {m: statistics.fmean(bool(x and x[0]) for x in r) for m, r in models.items()}
    wrote = {m: statistics.fmean((x and x[2]) or 0 for x in r) for m, r in models.items()}
    original = max(sorted(models), key=lambda m: right[m])
    short = [m for m in sorted(models) if m != original and wrote[m] < wrote[original] / 2]
    small = sorted(short, key=lambda m: -right[m])[:3]
    pairs = [
        {"small": m, "right": round(right[m], 4), **rounds(job["questions"], models[original], models[m], seed)}
        for m in small
    ]
    return {
        "questions": len(job["questions"]),
        "left_out": job.get("left_out", 0),
        "original": original,
        "right": round(right[original], 4),
        **(mean_of(pairs) if pairs else {}),
        "pairs": pairs,
    }


def rounds(questions: list[str], original: list[Told], small: list[Told], seed: int) -> dict[str, Any]:
    could_read = np.array([bool(x and x[4]) for x in small])
    worse = np.array([bool(o and o[0]) and not (s and s[0]) for o, s in zip(original, small, strict=True)], dtype=float)
    seen = [marks(q, (s and s[3]) or "", int((s and s[2]) or 0)) for q, s in zip(questions, small, strict=True)]
    words, counts = table(seen), numbers(seen)
    asked, asked_counts = words.copy(), counts.copy()
    asked[:, PLACES:] = 0
    asked_counts[:, OF_ANSWER:] = 0
    price = np.array([[(x and x[1]) or 0.0 for x in one] for one in (original, small)], dtype=float)
    kept, lots, before, bad, bad_lots, bad_before, saved = (list[float]() for _ in range(7))
    broken: list[bool] = []
    for r in range(ROUNDS):
        drawn = np.random.default_rng([seed, r])
        order = drawn.permutation(len(questions))
        cut = int(SEEN * len(order))
        shadow, live = order[:cut], order[cut:]
        learn, unread = shadow[could_read[shadow]], int((~could_read[shadow]).sum())
        if not len(learn):  # nothing to learn from: the original answers everything, whoever routes
            for none in (kept, lots, before, bad, bad_lots, bad_before):
                none.append(0.0)
            broken.append(False)
            continue
        names = [str(i) for i in learn]
        got = learn_from(words[learn], counts[learn], worse[learn], names, unread)
        early = learn_from(asked[learn], asked_counts[learn], worse[learn], names, unread).risk
        by_question = could_read[live] & (_doubt(early, asked[live], asked_counts[live]) < early.limit)
        keeps = could_read[live] & (_doubt(got.risk, words[live], counts[live]) < got.risk.limit)
        by_lot = could_read[live] & (drawn.random(len(live)) < _share_by_lot(got.worse, got.may_be_worse))
        n = len(live)
        kept.append(float(keeps.mean()))
        lots.append(float(by_lot.mean()))
        before.append(float(by_question.mean()))
        bad_before.append(float(worse[live][by_question].sum() / n))
        bad.append(float(worse[live][keeps].sum() / n))
        bad_lots.append(float(worse[live][by_lot].sum() / n))
        broken.append(_surely_more(int(worse[live][keeps].sum()), n))
        if price[:, live].sum(1).min() > 0:
            saved.append(float(1 - (price[1][live].sum() + price[0][live][~keeps].sum()) / price[0][live].sum()))
    return {
        "worse_if_it_answered_all": round(float((worse * could_read).mean()), 4),
        "could_not_be_read": round(float((~could_read).mean()), 4),
        "keeps": _round(kept),
        "a_draw_keeps": _round(lots),
        "keeps_by_the_question_alone": _round(before),
        "worse": _round(bad),
        "worse_by_a_draw": _round(bad_lots),
        "worse_by_the_question_alone": _round(bad_before),
        "rounds_over_the_promise": sum(b > PROMISE for b in bad),
        "rounds_surely_over": sum(broken),
        "cost_saved": _round(saved) if saved else None,
    }


def _doubt(risk: Risk, words: Any, counts: Any) -> Any:
    """`Risk.of` for many at once. That the two agree is a test."""
    steps = np.clip((counts - np.array(risk.usual)) / np.array(risk.spread), -4, 4)
    even = np.column_stack([steps[:, :6] / 3, steps[:, 6:] / 2, (steps[:, 6] ** 2 - 1) / 2])
    return risk.first + words @ np.array(risk.words) + even @ np.array(risk.numbers)


def _share_by_lot(worse: int, may_be: int) -> float:
    """How many answers a draw may leave to the small one, by the same bound on the same pairs."""
    return 0.0 if may_be < 0 else 1.0 if worse <= may_be else (may_be + 1) / (worse + 1)


def _surely_more(k: int, n: int) -> bool:
    """Whether so many worse answers rule the promise out: the lower end of the one-sided 95% interval is above it."""
    return k > 0 and 1 - most(n - k, n) > PROMISE


def _round(values: list[float]) -> float:
    return round(statistics.fmean(values), 4)


def mean_of(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ("keeps", "a_draw_keeps", "keeps_by_the_question_alone", "worse", "worse_by_a_draw")
    out = {k: _round([p[k] for p in pairs]) for k in keys}
    return {**out, "times_a_draw": round(out["keeps"] / out["a_draw_keeps"], 3) if out["a_draw_keeps"] else None}


def together(jobs: list[dict[str, Any]]) -> dict[str, Any]:
    pairs = [p for j in jobs for p in j["pairs"]]
    held = [j for j in jobs if j["pairs"]]
    times = [j["times_a_draw"] for j in held if j["times_a_draw"]]
    return {
        "jobs": len(jobs),
        "jobs_without_a_pair": len(jobs) - len(held),
        "pairs": len(pairs),
        "most_worse_in_a_job": max(j["worse"] for j in held),
        "rounds_over_the_promise": sum(p["rounds_over_the_promise"] for p in pairs) / (ROUNDS * len(pairs)),
        "rounds_surely_over": sum(p["rounds_surely_over"] for p in pairs) / (ROUNDS * len(pairs)),
        "times_a_draw": round(math.exp(statistics.fmean(map(math.log, times))), 3),
        "jobs_better_than_a_draw": sum(t > 1 for t in times),
        "keeps": _round([j["keeps"] for j in held]),
        "a_draw_keeps": _round([j["a_draw_keeps"] for j in held]),
        "keeps_by_the_question_alone": _round([j["keeps_by_the_question_alone"] for j in held]),
    }


def how_fast(folder: Path) -> dict[str, float]:
    """One answer at a time, as the gateway asks, with long questions: 8,000 letters are read of any."""
    questions = [q for f in sorted(folder.glob("*.json")) for q in read(f)["questions"]]
    some = random.Random(0).sample(questions, 300)  # noqa: S311
    long = [(q + "\n" + "\n".join(some))[-9000:] for q in some]
    seen = [marks(q, q[-400:], 100) for q in some]
    risk = learn_from(table(seen), numbers(seen), np.arange(300) % 7 == 0, [str(i) for i in range(300)]).risk
    took = []
    for q in long:
        start = time.perf_counter()
        risk.keeps(q, q[-400:], 100)
        took.append((time.perf_counter() - start) * 1000)
    took.sort()
    return {"middle": round(took[150], 3), "95_in_100": round(took[285], 3)}


if __name__ == "__main__":
    main()
