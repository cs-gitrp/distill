"""Which of several trained students sits the exam (ADR-0025). The goldens are for one of them, once.

Each is tried on the development questions in the very form it would run in: packed, served and asked like that. The
rule is announced with the training, before any student exists, and the job that holds the goldens applies it itself.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from distill_evals.decide import Gate, Rule
from distill_evals.exam import Closed
from distill_evals.rungs import best, on_development, rates

LIMITS = ("cost", "p95 time")
CHOICE = (
    "Each student is tried on the development questions in the form it would run in. One that finds the exact answer "
    "less often than the raw question does is out, and so is one over the time or the cost limit at one and the same "
    "load. Of those left, one that meets every development condition goes first, then the one that finds the exact "
    "answer more often, then the right part of the document. Only that one sees the goldens. If none is left, they "
    "stay closed and the result is `stopped`."
)


def running_at(loads: Sequence[dict[str, Any]], most_s: float) -> dict[str, Any]:
    """The load a student is judged at, for its cost and its speed alike: the busiest one at which 95% of the answers
    still come within the limit. When there is none, the quietest, so that the speed condition fails and shows why."""
    fast = [x for x in loads if x["p95_s"] <= most_s]
    return max(fast, key=lambda x: x["questions_per_s"]) if fast else min(loads, key=lambda x: x["in_flight"])


def costs(per_s: float, tokens: Mapping[str, float], price: Mapping[str, Any], hour: float) -> dict[str, float]:
    """USD for one question. The student pays for a machine that is always as busy as when it was measured;
    `break_even_a_day` says from how many questions a day renting it around the clock is cheaper at all."""
    old = (tokens["in"] * price["in"] + tokens["out"] * price["out"]) / 1e6
    new = hour / 3600 / per_s
    return {"original": old, "student": new, "ratio": new / old, "break_even_a_day": math.ceil(24 * hour / old)}


def tried(
    plan: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], who: str, right: Sequence[bool], loads: Sequence[Any]
) -> tuple[Gate, ...]:
    """One student on the development questions. `rows` are rewrite_score's, `right` its must-pass cases."""
    rule, original, prices = Rule.of(plan["rule"]), plan["original"], plan["prices"]
    if [x["in_flight"] for x in loads] != list(plan["served"]["loads"]):
        raise Closed(f"{who} was not timed at every load, so nobody knows the busiest it can take")
    at = running_at(loads, rule.latency * original["p95_s"])
    paid = costs(at["questions_per_s"], original["tokens"], prices["original"], prices["machine"]["usd_per_hour"])
    return on_development(
        rates(rows, who, plan["places"]),
        rates(rows, "teacher", plan["places"]),
        right,
        paid["ratio"],
        at["p95_s"] / original["p95_s"],
        rule,
        plan["extra_margin"],
    )


def out(gates: Sequence[Gate], raw: float) -> str | None:
    """Why this student doesn't sit the exam, or None. `raw` is how far the raw question is from the original on the
    exact answer, as the condition `exact` counts it."""
    by = {g.name: g for g in gates}
    exact = by["exact"].value
    if exact is None or exact < raw:
        return "it finds the exact answer less often than the raw question does"
    over = [name for name in LIMITS if not by[name].ok]
    return f"over the limit for {' and '.join(over)}" if over else None


def choose(gates: Mapping[str, Sequence[Gate]], raw: float) -> str:
    """The student that sits the exam, or `Closed` when none may."""
    why = {name: out(g, raw) for name, g in gates.items()}
    left = {name: g for name, g in gates.items() if not why[name]}
    if not left:
        raise Closed(f"the plan stops here: {'; '.join(f'{n}: {w}' for n, w in why.items())}. The result is `stopped`")
    return best(left)


def raw_behind(plan: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> float:
    raw, teacher = (rates(rows, who, plan["places"])["exact"] for who in ("raw", "teacher"))
    if raw is None or teacher is None:
        raise Closed("no development question has an exact answer to find")
    return round(raw[0] - teacher[0], 9)
