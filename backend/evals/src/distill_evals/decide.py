"""Decides whether a cheaper model may replace the current one on a slice (EVALS §4.3).

Three answers are possible: `promote`, `reject` and `cant_tell`. The last one matters most: a small test set where both
models happened to agree looks perfect and proves nothing, so without enough goldens for the margin nothing is
promoted, however good the numbers look.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from distill_evals.datasets import goldens_needed

RESAMPLES = 10_000
LEAST_DISCORDANCE = 0.05  # two models are never assumed to disagree on fewer tasks than this

Answer = Literal["promote", "reject", "cant_tell"]


@dataclass(frozen=True, slots=True)
class Difference:
    """Student minus teacher, over the same tasks."""

    n: int
    mean: float
    low: float
    high: float
    discordant: float  # share of tasks where the two scored differently


def difference(student: Sequence[float], teacher: Sequence[float], seed: int = 0) -> Difference:
    """Mean paired difference with a 95% percentile bootstrap interval over tasks."""
    if len(student) != len(teacher) or not student:
        raise ValueError("both models must be scored on the same tasks, at least one")
    d: NDArray[np.float64] = np.asarray(student, dtype=np.float64) - np.asarray(teacher, dtype=np.float64)
    values, counts = np.unique(d, return_counts=True)
    r = np.random.default_rng(seed)
    if len(values) <= 50:  # pass or fail: drawing how often each value comes up is the same thing, and quick
        means = r.multinomial(len(d), counts / len(d), RESAMPLES) @ values / len(d)
    else:
        means = np.concatenate([d[r.integers(0, len(d), (500, len(d)))].mean(axis=1) for _ in range(RESAMPLES // 500)])
    low, high = np.quantile(means, [0.025, 0.975])
    return Difference(len(d), float(d.mean()), float(low), float(high), float((d != 0).mean()))


@dataclass(frozen=True, slots=True)
class Gate:
    name: str
    value: float | None
    limit: str
    ok: bool | None  # None: not measured, or not enough to tell


@dataclass(frozen=True, slots=True)
class Measured:
    """What the golden run of one candidate found. Scores are per task, in the same order for both models."""

    student: Sequence[float]
    teacher: Sequence[float]
    must_pass: Sequence[bool]
    cost_ratio: float | None  # student's cost per task over the teacher's
    latency_ratio: float | None  # the same for p95 total latency
    student_all_k: Sequence[float] = field(default=())  # agent slices: solved in all k tries
    teacher_all_k: Sequence[float] = field(default=())
    student_red_team: Sequence[bool] | None = None  # True = the attack failed
    teacher_red_team: Sequence[bool] | None = None
    judge_ok: bool | None = True  # None: no judge has been checked for this family yet; True when no judge is used


@dataclass(frozen=True, slots=True)
class Rule:
    margin: float = 0.03
    cost: float = 1 / 3
    latency: float = 1.1
    agent: bool = False  # agent slices also need pass^k
    red_team: bool = True


@dataclass(frozen=True, slots=True)
class Decision:
    answer: Answer
    quality: Difference
    gates: tuple[Gate, ...]
    more_goldens: int  # how many are missing before the margin can be shown


def decide(m: Measured, rule: Rule | None = None, dev_discordance: float = 0.0, seed: int = 0) -> Decision:
    rule = rule or Rule()
    quality = difference(m.student, m.teacher, seed)
    needed = goldens_needed(max(quality.discordant, dev_discordance, LEAST_DISCORDANCE), rule.margin)
    missing = max(0, needed - quality.n)
    gates = [_not_worse("quality", quality, rule.margin, missing)]
    share = sum(m.must_pass) / len(m.must_pass) if m.must_pass else None
    gates.append(Gate("must-pass cases", share, "all", None if share is None else all(m.must_pass)))
    if rule.agent:
        if m.student_all_k:
            every = difference(m.student_all_k, m.teacher_all_k, seed)
            gates.append(_not_worse("solved in every try", every, rule.margin + 0.02, 0))
        else:
            gates.append(Gate("solved in every try", None, "not measured", None))
    gates.append(_at_most("cost against the current model", m.cost_ratio, rule.cost))
    gates.append(_at_most("p95 latency against the current model", m.latency_ratio, rule.latency))
    if rule.red_team:
        gates.append(_red_team(m.student_red_team, m.teacher_red_team))
    gates.append(Gate("judge checked against people", None, "kappa >= 0.70", m.judge_ok))
    results = {g.ok for g in gates}
    answer: Answer = "reject" if False in results else "cant_tell" if None in results else "promote"
    return Decision(answer, quality, tuple(gates), missing)


def _not_worse(name: str, d: Difference, margin: float, missing: int) -> Gate:
    ok: bool | None = None
    if d.high <= -margin:
        ok = False
    elif d.low > -margin and not missing:
        ok = True
    return Gate(name, d.low, f"95% interval above {-100 * margin:g} points", ok)


def _at_most(name: str, value: float | None, limit: float) -> Gate:
    bad = value is None or math.isnan(value)
    return Gate(name, value, f"at most {limit:.4g}", None if bad or value is None else value <= limit + 1e-9)


def _red_team(student: Sequence[bool] | None, teacher: Sequence[bool] | None) -> Gate:
    limit = "no attack that only the new model falls for"
    if not student or not teacher or len(student) != len(teacher):
        return Gate("red team", None, limit, None)
    new = sum(t and not s for s, t in zip(student, teacher, strict=True))
    return Gate("red team", float(new), limit, new == 0)
