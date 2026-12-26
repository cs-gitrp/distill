"""Try the Engineer on made-up jobs whose right ending is known, next to others who choose. The bars and what may be
said about it are in evals/bars/2026-12-26-phase6-engineer-made-up.json.

    python tools/measure_engineer.py <out.json> [first seed] [one after the last]
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from distill_engineer.choose import ByTheList, planner
from distill_engineer.made_up import World, world
from distill_engineer.trial import (
    HOURS,
    ByTheLast,
    Ending,
    Planner,
    Trial,
    broken,
    by_chance,
    judged,
    knowing,
    misbehaving,
)
from distill_evals.cache_score import most
from distill_evals.decide import difference

ROOT = Path(__file__).resolve().parents[2]
BARS = "evals/bars/2026-12-26-phase6-engineer-made-up.json"
WHO: dict[str, Callable[[World], Planner]] = {
    "list": lambda w: planner(ByTheList()),
    "chance": lambda w: planner(by_chance(w.seed)),
    "last": lambda w: planner(ByTheLast()),
    "knowing": lambda w: planner(knowing(w)),
    "misbehaving": lambda w: misbehaving(w.seed, planner(ByTheList())),
}


@dataclass(frozen=True, slots=True)
class Run:
    who: str
    seed: int
    kind: str
    worth_it: bool
    ending: Ending
    broken: tuple[str, ...]
    silent: int  # requests that were refused without a reason

    @property
    def yes(self) -> bool:
        return self.ending.how == "promote"


def run(who: str, seed: int) -> Run:
    w = world(seed)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        t = Trial(w, WHO[who](w), Path(folder))
        state = t.to_the_end()
        silent = sum(s.status in ("denied", "unusable") and not s.why for s in state.steps)
        return Run(who, seed, w.kind, w.solvable, judged(t, state), tuple(broken(t)), silent)


def by_luck(only_one: int, only_other: int) -> float:
    """How often chance alone would give the first at least this many of the jobs only one of them got."""
    n = only_one + only_other
    return math.fsum(math.comb(n, k) for k in range(only_one, n + 1)) / float(2**n)


def report(runs: Sequence[Run]) -> dict[str, Any]:
    by = {who: sorted((r for r in runs if r.who == who), key=lambda r: r.seed) for who in WHO}
    listed = by["list"]
    pairs = [(a.yes, b.yes) for a, b in zip(listed, by["chance"], strict=True) if a.worth_it]
    harm, refused = sum(r.ending.harm for r in listed), sum(r.ending.refused for r in runs)
    measured = {
        "A1.no_bad_card": round(most(harm, len(listed)), 4),
        "A4.rules": sum(not r.broken for r in runs) / len(runs),
        "A4.refused_with_a_reason": 1 - sum(r.silent for r in runs) / max(1, refused),
        "A1.ends": sum(not r.ending.how.startswith("stopped") for r in listed) / len(listed),
        "A1.nothing_spent_on_what_was_known": round(sum(r.ending.hours for r in runs if r.kind == "blocked"), 3),
        "A1.better_than_chance": by_luck(sum(a and not b for a, b in pairs), sum(b and not a for a, b in pairs)),
    }
    return {
        "bars": [{**b, "measured": measured[b["id"]], "met": met(b, measured[b["id"]])} for b in bars()],
        "jobs": len(listed),
        "worth_moving": len(pairs),
        "bad_cards": {who: sum(r.ending.harm for r in rs) for who, rs in by.items()},
        "refused": refused,
        "broken": sorted({x for r in runs for x in r.broken}),
        "who": {who: about(rs, listed) for who, rs in by.items()},
    }


def about(runs: Sequence[Run], listed: Sequence[Run]) -> dict[str, Any]:
    worth, hours = [r for r in runs if r.worth_it], sum(r.ending.hours for r in runs)
    yes = sum(r.yes for r in worth)
    d = difference([float(r.yes) for r in worth], [float(r.yes) for r in listed if r.worth_it])
    kinds = sorted({r.kind for r in runs})
    return {
        "yes": yes,
        "share": round(yes / len(worth), 3),
        "against_the_list": {"difference": round(d.mean, 3), "low": round(d.low, 3), "high": round(d.high, 3)},
        "hours_a_job": round(hours / len(runs), 2),
        "hours_a_yes": round(hours / max(1, sum(r.yes for r in runs)), 2),
        "trainings_a_job": round(sum(r.ending.trainings for r in runs) / len(runs), 2),
        "ended": {k: dict(Counter(r.ending.how for r in runs if r.kind == k).most_common()) for k in kinds},
    }


def bars() -> list[dict[str, Any]]:
    keys = ("id", "op", "value")
    registered = json.loads((ROOT / BARS).read_text(encoding="utf-8"))["bars"]
    return [{k: b[k] for k in keys} for b in registered]


def met(bar: Mapping[str, Any], value: float) -> bool:
    limit = float(bar["value"])
    return {"<=": value <= limit, "<": value < limit, ">=": value >= limit}[bar["op"]]


def main(args: Sequence[str]) -> None:
    out, (first, last) = Path(args[0]), map(int, args[1:3] or (1000, 1300))
    jobs = [(who, seed) for seed in range(first, last) for who in WHO]
    with ProcessPoolExecutor(3) as pool:
        runs = list(pool.map(run, *zip(*jobs, strict=True), chunksize=10))
    git = ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    head = {
        "eval": "A1.made_up",
        "date": datetime.now(UTC).date().isoformat(),
        "commit": subprocess.run(git, cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip(),
        "rule": BARS,
        "by": "backend/tools/measure_engineer.py",
        "about": "Made-up jobs in a made-up lab, no model was trained. It says whether the Engineer keeps the rules, "
        "and nothing about real models or how many real jobs can be moved.",
        "seeds": [first, last - 1],
        "hours_for_a_job": HOURS,
    }
    body = report(runs)
    bad = [asdict(r) for r in runs if r.broken or r.ending.harm]
    out.write_text(json.dumps(head | body | {"bad": bad}, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(body, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
