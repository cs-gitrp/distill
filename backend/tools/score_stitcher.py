"""Score the run stitcher on recorded calls whose run ids are hidden from it.

    python tools/score_stitcher.py <calls.jsonl> <dev|all|test>

How it counts is fixed in evals/bars/2026-12-24-phase1-c3-method.json and its corrections.
`dev` is the first 60 runs, `all` every run of the first recording, which is there to learn from.
The `test` part, from the second recording, is scored once.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from distill_core.events import CaptureEvent, Keep
from distill_learning.stitch import Stitcher

DEV, TEST = 60, 300
AGENT_STEP = "plan"


def hidden(row: dict[str, Any]) -> CaptureEvent:
    """The call with everything the app said about it taken off."""
    known = {k: v for k, v in row.items() if k in CaptureEvent.__dataclass_fields__}
    bodies = {k: v.encode() if (v := row.get(k)) is not None else None for k in ("request_body", "response_body")}
    known |= bodies | {"keep": Keep(row["keep"]), "usage_tail": b""}
    for k in ("run_id", "task", "links"):
        known.pop(k, None)
    return CaptureEvent(**known)


def score(rows: Iterable[dict[str, Any]], part: str) -> dict[str, Any]:
    calls = sorted((r for r in rows if r["status"] == 200 and r["completed"]), key=lambda r: r["at"])
    stitcher = Stitcher(b"score" * 8)
    given: dict[str, set[str]] = defaultdict(set)
    truth: dict[str, list[str]] = defaultdict(list)
    tasks: dict[str, set[str]] = defaultdict(set)
    of: dict[str, str] = {}
    for r in calls:
        group = stitcher.run_for(hidden(r)) or f"none-{r['request_id']}"
        given[group].add(r["request_id"])
        of[r["request_id"]] = group
        if r["run_id"]:
            truth[r["run_id"]].append(r["request_id"])
            tasks[r["run_id"]].add(r["task"])
    agent = [run for run in truth if AGENT_STEP in tasks[run]]
    simple = [run for run in truth if AGENT_STEP not in tasks[run]]
    runs = {"dev": agent[:DEV], "all": agent, "test": agent[DEV : DEV + TEST]}[part]

    def groups(run: str) -> set[str]:
        return {of[c] for c in truth[run]}

    def exact(run: str) -> bool:
        return all(given[g] == set(truth[run]) for g in groups(run))

    wrong = [run for run in runs if not exact(run)]
    lost = {r["request_id"] for r in calls if r["keep"] != "content"}
    return {
        "part": part,
        "runs": len(runs),
        "enough": len(runs) == {"dev": DEV, "all": len(agent), "test": TEST}[part],
        "exact": len(runs) - len(wrong),
        "share": round(1 - len(wrong) / len(runs), 4) if runs else None,
        "split": sum(len(groups(run)) > 1 for run in wrong),
        "merged": sum(any(given[g] - set(truth[run]) for g in groups(run)) for run in wrong),
        "wrong_and_a_text_was_lost": sum(bool(lost & set(truth[run])) for run in wrong),
        "calls_per_run": dict(sorted(Counter(len(truth[run]) for run in runs).items())),
        "calls": len(calls),
        "calls_without_a_run": sum(not r["run_id"] for r in calls),
        "agent_runs_recorded": len(agent),
        "simple_mode": {"runs": len(simple), "exact": sum(map(exact, simple))},
        "wrong_runs": wrong[:20],
    }


if __name__ == "__main__":
    path, part = Path(sys.argv[1]), sys.argv[2]
    if part not in ("dev", "all", "test"):
        sys.exit("say dev, all or test")
    with path.open(encoding="utf-8") as f:
        print(json.dumps(score((json.loads(line) for line in f), part), indent=1))
