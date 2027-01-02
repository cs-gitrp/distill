"""How alike two models' replies to the same request are, and whether that is still as in the exam (ADR-0011).

A reply can be read, come in time and be wrong. Nobody sees that from the reply alone, and asking a judge needs
people's labels first. But the exam has shown how alike the small model's answers and the original's usually are. So
some requests that the small model answered are put to the original afterwards, and the two answers are compared the
same way.

This compares words, not meaning. Two answers that say the same in other words are little alike, in the exam as in
life, so only the difference between the two says something. The original isn't always right either: this notices that
something has changed, not who is wrong.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from distill_core.replies import read_object

WORD = re.compile(r"[\w\u0900-\u097f]+")
SLACK = 0.01  # so much lower than in the exam the mean place may be for good
FEWEST = 5  # looks that can say anything


def alike(one: str, other: str, reads: Mapping[str, Any]) -> dict[str, float]:
    """From 0 (nothing in common) to 1 (the same words) for each field that the app reads."""
    a, b = read_object(one) or {}, read_object(other) or {}
    return {name: round(_shared(a.get(name), b.get(name)), 2) for name in reads}


def _shared(a: Any, b: Any) -> float:
    if not (isinstance(a, str) and isinstance(b, str)):
        return float(a == b)
    x, y = Counter(WORD.findall(a.casefold())), Counter(WORD.findall(b.casefold()))
    both = x.total() + y.total()
    return 2 * (x & y).total() / both if both else 1.0


@dataclass(frozen=True, slots=True)
class Usual:
    """How alike the two were in the exam, in one field: every answer's value, in order."""

    values: tuple[float, ...]

    def place(self, value: float) -> float:
        """Where an answer would have stood among those of the exam: 0 is less alike than any, 0.5 the middle."""
        return (bisect_left(self.values, value) + bisect_right(self.values, value)) / 2 / len(self.values)

    def lower_by(self, places: Sequence[float]) -> float:
        """How surely these places are lower than the exam's, in standard errors. The exam is a sample too."""
        n = len(places)
        return self.lower(sum(places) / n, n) if n >= FEWEST else 0.0

    def lower(self, mean: float, n: int) -> float:
        return (0.5 - SLACK - mean) / math.sqrt((1 / n + 1 / len(self.values)) / 12)

    def counted(self) -> list[list[float]]:
        """For the evidence card: each value and how often it came."""
        return [[v, n] for v, n in sorted(Counter(self.values).items())]

    @classmethod
    def load(cls, counted: Iterable[Sequence[float]]) -> Usual:
        """Raises ValueError for anything that `counted` doesn't write."""
        values = tuple(v for v, n in counted for _ in range(int(n)))
        if not values or list(values) != sorted(values) or not (0 <= values[0] and values[-1] <= 1):
            raise ValueError("this doesn't say how alike two models were in an exam")
        return cls(values)


def usual(exam: Sequence[Mapping[str, float]], reads: Mapping[str, Any]) -> dict[str, Usual]:
    return {name: Usual(tuple(sorted(e[name] for e in exam))) for name in reads} if exam else {}
