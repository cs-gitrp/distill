"""Run the rollback drill (S8) many times and save it for the web app.

    python tools/export_drill.py

The rollout code is the real one; the student's replies are drawn at random with a planted share the app can't read.
Each drill first lets 60 good replies through at the 5% step, then breaks the student. Saved: one drill to replay for
each share (the first seed, whatever it looks like) and how long 1,000 of them took. Also saved: how often a model that
fails exactly as often as allowed is stopped by mistake.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from distill_control.rollout import Limits, Rollout, Seen, Stage

OUT = Path(__file__).resolve().parents[2] / "frontend" / "web" / "data" / "drill.json"
GOOD, MOST, DRILLS = 60, 5_000, 1_000
SHARES = (0.05, 0.10, 0.20)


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


if __name__ == "__main__":
    out = []
    for share in SHARES:
        took = sorted(d["after"] or MOST for d in (drill(share, s) for s in range(DRILLS)))
        first = drill(share, 0)
        out.append(
            {
                "broken": share,
                "caught": sum(t < MOST for t in took),
                "drills": DRILLS,
                "median": took[DRILLS // 2],
                "nine_in_ten_within": took[int(DRILLS * 0.9)],
                **first,
            }
        )
        print({k: v for k, v in out[-1].items() if k != "replies"})
    limits = Limits()
    mistakes = {
        "failing": limits.schema_failures,
        "replies": 1_000,
        "stopped": stopped_by_mistake(limits.schema_failures, 1_000),
        "drills": DRILLS,
    }
    print(mistakes)
    made = {"good_first": GOOD, "allowed": limits.schema_failures, "step": 0.05, "drills": out, "mistakes": mistakes}
    OUT.write_text(json.dumps(made, separators=(",", ":")) + "\n", encoding="utf-8")
