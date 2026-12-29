"""A whole agent on a public exam (D3, EVALS §8.1, ADR-0028): who sits it, what a conversation costs, what came out.

A conversation is one row: which task, which try, solved or not, and the tokens the agent read and wrote. Nothing here
knows tau2; `learning/kaggle/tau2_play.py` plays and `tools/tau2_exam.py` puts the two together.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from distill_evals.decide import Difference, Gate, difference
from distill_evals.exam import Closed
from distill_evals.tries import paired

Row = Mapping[str, Any]
Outcome = Literal["passed", "missed", "undecided"]


def tries(rows: Sequence[Row], many: int) -> dict[str, list[bool]]:
    """Task -> how each try went. All or nothing: a task with a try missing would count for less than the others."""
    found: dict[str, dict[int, bool]] = defaultdict(dict)
    for r in rows:
        if r["trial"] in found[r["task"]]:
            raise Closed(f"try {r['trial'] + 1} of a task was played twice")
        found[r["task"]][r["trial"]] = bool(r["solved"])
    short = sum(set(tried) != set(range(many)) for tried in found.values())
    if short or not found:
        raise Closed(f"{short} of {len(found)} tasks don't have their {many} tries")
    return {task: [found[task][k] for k in range(many)] for task in sorted(found)}


def pick(candidates: Mapping[str, Sequence[Row]], many: int = 1) -> str:
    """The candidate that solved more of the practice tasks, the one named first if level. So the cheaper goes first."""
    played = {name: tries(rows, many) for name, rows in candidates.items()}
    if len({tuple(tasks) for tasks in played.values()}) != 1:
        raise Closed("the candidates practised on different tasks")
    return max(played, key=lambda name: sum(map(sum, played[name].values())))


def by_the_token(rows: Sequence[Row], price: Mapping[str, float], off: float) -> float:
    """USD for one conversation at a company that charges for tokens and gives a discount (`off`, a share) on what it
    has just read. Every token our own server had read before gets it, although the company doesn't promise that."""
    read, known, wrote = (sum(r[f"agent_{k}"] for r in rows) for k in ("in", "read_before", "out"))
    return float(((read - off * known) * price["in"] + wrote * price["out"]) / 1e6 / len(rows))


def by_the_hour(seconds: float, conversations: int, usd_per_hour: float) -> float:
    """USD for one conversation on a rented machine that is always as busy as it was when this was measured."""
    return seconds / 3600 * usd_per_hour / conversations


@dataclass(frozen=True, slots=True)
class Result:
    outcome: Outcome
    bars: tuple[Gate, ...]
    conditions: tuple[Gate, ...]  # these can only take a success away
    against_teacher: Difference  # the share of solved tries of each task
    against_untrained: Difference  # the first try of each task


def judged(
    teacher: Mapping[str, Sequence[bool]],
    student: Mapping[str, Sequence[bool]],
    untrained: Mapping[str, Sequence[bool]],
    usd: tuple[float, float],  # for one conversation: the teacher, the student
    registered: Mapping[str, Any],
) -> Result:
    """The answer by the bars as they were registered (evals/bars/2026-12-29-phase3-tau2.json)."""
    limit = {b["id"]: b["value"] for b in (*registered["bars"], *registered["conditions"])}
    if not teacher.keys() == student.keys() == untrained.keys():
        raise Closed("the three didn't sit the same tasks")
    every = {len(t) for played in (teacher, student) for t in played.values()}
    if every != {4}:
        raise Closed("the bars are about four tries of every task")
    one, four = (paired(student, teacher, k)[:2] for k in (1, 4))
    first = [float(t[0]) for t in student.values()], [float(untrained[task][0]) for task in student]
    ahead, learnt = difference(*one), difference(*first)
    can = sum(one[1]) / len(one[1])
    gap = (sum(four[1]) - sum(four[0])) / len(four[0])
    bars = (
        _least("D3.pass1", ahead.mean, limit["D3.pass1"]),
        _most("D3.cost", usd[1] / usd[0], limit["D3.cost"]),
        _most("D3.pass4", gap, limit["D3.pass4"]),
    )
    more = limit["D3.training_did_it"]
    conditions = (
        _least("D3.teacher_can", can, limit["D3.teacher_can"]),
        Gate("D3.training_did_it", learnt.low, f"more than {more:g}", learnt.low > more),
    )
    met = all(b.ok for b in bars)
    outcome: Outcome = "undecided"  # next to a teacher that can't do the job, neither a success nor a failure counts
    if conditions[0].ok and not (met and not conditions[1].ok):
        outcome = "passed" if met else "missed"
    return Result(outcome, bars, conditions, ahead, learnt)


def _least(name: str, value: float, limit: float) -> Gate:
    return Gate(name, value, f"at least {limit:g}", value >= limit - 1e-9)


def _most(name: str, value: float, limit: float) -> Gate:
    return Gate(name, value, f"at most {limit:g}", value <= limit + 1e-9)
