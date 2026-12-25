"""Run the rollback drill (S8) many times and save it for the web app.

    python tools/export_drill.py

The rollout code is the real one; the student's replies are drawn at random with a planted share the app can't read.
Each drill first lets 60 good replies through at the 5% step, then breaks the student. Saved: how long 1,000 of them
took for each share, and for the larger ones a drill to replay (the first seed, whatever it looks like). The small
shares are the hard part: 1% is only twice what is allowed. Also saved: how often a model that fails exactly as often as
allowed is stopped by mistake.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from distill_control.rollout import Limits, Rollout, Seen, Stage

OUT = Path(__file__).resolve().parents[2] / "frontend" / "web" / "data" / "drill.json"
GOOD, MOST, DRILLS = 60, 5_000, 1_000
REPLAYED = (0.05, 0.10, 0.20)
WEAK = (0.01, 0.015, 0.02)


def drill(broken: float, seed: int) -> dict[str, Any]:
    r = random.Random(seed)  # noqa: S311 (not for secrets)
    rollout = Rollout("documind/rewrite", "sabotaged", approval="card", steps=(0.05, 0.25))
    rollout.start(0.0, "card")
    replies = []
    for n in range(MOST):
        readable = n < GOOD or r.random() >= broken
        replies.append(int(readable))
        rollout.saw(Seen(at=float(n), readable=readable, seconds=0.4))
        if rollout.stage is Stage.ROLLED_BACK:
            return {"replies": replies, "after": n + 1 - GOOD, "why": rollout.history[-1].why}
    return {"replies": replies, "after": None, "why": None}


def stopped_by_mistake(failing: float, replies: int) -> int:
    """How many of the drills stop a model that never breaks a limit."""
    stopped = 0
    for seed in range(DRILLS):
        r = random.Random(seed)  # noqa: S311
        rollout = Rollout("documind/rewrite", "healthy", approval="card", steps=(0.05,))
        rollout.start(0.0, "card")
        for _ in range(replies):
            rollout.saw(Seen(at=0.0, readable=r.random() >= failing, seconds=0.4))
        stopped += rollout.stage is Stage.ROLLED_BACK
    return stopped


def many(share: float) -> dict[str, Any]:
    took = sorted(d["after"] or MOST for d in (drill(share, s) for s in range(DRILLS)))

    def within(part: float) -> int | None:
        return t if (t := took[int(DRILLS * part)]) < MOST else None  # None: not within the replies it was given

    caught = sum(t < MOST for t in took)
    return {
        "broken": share,
        "caught": caught,
        "drills": DRILLS,
        "median": within(0.5),
        "nine_in_ten_within": within(0.9),
    }


if __name__ == "__main__":
    limits = Limits()
    failing = limits.schema_failures
    made: dict[str, Any] = {
        "good_first": GOOD,
        "allowed": failing,
        "step": 0.05,
        "drills": [many(s) | drill(s, 0) for s in REPLAYED],
        "weak": {"replies": MOST, "drills": [many(s) for s in WEAK]},
        "mistakes": {
            "failing": failing,
            "replies": 1_000,
            "stopped": stopped_by_mistake(failing, 1_000),
            "drills": DRILLS,
        },
    }
    for d in (*made["drills"], *made["weak"]["drills"], made["mistakes"]):
        print({k: v for k, v in d.items() if k != "replies"})
    OUT.write_text(json.dumps(made, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
