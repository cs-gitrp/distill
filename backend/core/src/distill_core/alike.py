"""How alike two models' replies to the same request are, and when they have drifted apart (ADR-0011).

A reply can be read, come in time and be wrong. Nobody sees that from the reply alone, and asking a judge needs
people's labels first. But the exam has shown how alike the small model's answers and the original's usually are. So
some requests that the small model answered are put to the original afterwards, and the two answers are compared the
same way.

This compares words, not meaning. Two answers that say the same in other words count as apart, in the exam as in life,
so only the difference between the two says something. The original isn't always right either: this notices that
something has changed, not who is wrong.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from distill_core.replies import read_object

WORD = re.compile(r"[\w\u0900-\u097f]+")
TENTH = 0.1
LEAST, MOST = 0.05, 0.5  # that share of answers may be far apart, whatever the exam says
SLACK = 0.02


@dataclass(frozen=True, slots=True)
class Far:
    """When two answers count as far apart in one field, and how often they may be."""

    at_most: float  # as alike as this, or less
    allowed: float

    def __call__(self, alike: float) -> bool:
        return alike <= self.at_most


def alike(one: str, other: str, reads: Mapping[str, Any]) -> dict[str, float]:
    """From 0 (nothing in common) to 1 (the same words) for each field that the app reads."""
    a, b = read_object(one) or {}, read_object(other) or {}
    return {name: _shared(a.get(name), b.get(name)) for name in reads}


def _shared(a: Any, b: Any) -> float:
    if not (isinstance(a, str) and isinstance(b, str)):
        return float(a == b)
    x, y = Counter(WORD.findall(a.casefold())), Counter(WORD.findall(b.casefold()))
    both = x.total() + y.total()
    return 2 * (x & y).total() / both if both else 1.0


def from_exam(seen: Sequence[Mapping[str, float]], reads: Mapping[str, Any]) -> dict[str, Far]:
    """What the exam says for each field: far apart is the least alike tenth of its answers, or simply another answer
    where a field is a yes or a no. Twice that share is allowed, and a little more. A field in which the two differ so
    often that this would allow every second answer can't tell anything, and is left out."""
    out = {}
    for name, kind in reads.items() if seen else ():
        values = sorted(s[name] for s in seen)
        at_most = 0.0
        if kind != "yes_or_no":
            differ = [v for v in values if v < 1]
            at_most = min(values[math.ceil(TENTH * len(values)) - 1], differ[-1] if differ else 0.0)
        far = sum(v <= at_most for v in values) / len(values)
        if (allowed := max(LEAST, 2 * far + SLACK)) <= MOST:
            out[name] = Far(round(at_most, 4), round(allowed, 4))
    return out
