"""How likely a student is to pass the exam, judged by the development questions.

It decides nothing. It helps to spend card hours well, and to leave the goldens closed when there is no hope.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from distill_evals.decide import LEAST_DISCORDANCE


def chance(student: Sequence[float], teacher: Sequence[float], goldens: int, margin: float) -> float:
    """That the lower end of the 95% interval on `goldens` new questions ends up above the margin. Nothing is assumed
    but the scores: the true difference is as uncertain as they leave it. For the best of several students it is a
    little too high, because the best one was partly lucky."""
    if len(student) != len(teacher) or not student or goldens < 1:
        raise ValueError("both models must be scored on the same questions, at least one")
    d = [s - t for s, t in zip(student, teacher, strict=True)]
    mean = sum(d) / len(d)
    spread = max(LEAST_DISCORDANCE, sum(x * x for x in d) / len(d)) - mean * mean
    now, then = spread / len(d), spread / goldens
    return _normal((mean + margin - 1.96 * math.sqrt(then)) / math.sqrt(now + then))


def _normal(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))
