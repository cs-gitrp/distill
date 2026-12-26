"""How the wordings of the answer cache are scored: `evals/bars/2026-12-26-phase4-l1-cache.json`."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from distill_evals.cache_pairs import Pair

BAR = 0.01
GRID = [n / 1000 for n in range(500, 1000, 5)]


def most(k: int, n: int, sure: float = 0.95) -> float:
    """Upper end of the one-sided Clopper-Pearson interval: the largest share that still gives k or fewer in n often
    enough to be believed."""
    if k >= n:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(60):
        p = (low + high) / 2
        few = math.fsum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))
        low, high = (p, high) if few > 1 - sure else (low, p)
    return high


def threshold(pairs: Sequence[Pair], alike: Sequence[float], fits: Sequence[bool]) -> float | None:
    """The registered way: the lowest value of the grid that keeps every near-miss out, raised by a quarter of what is
    left up to 1. None when no value does."""
    wrong = [a for p, a, f in zip(pairs, alike, fits, strict=True) if f and not p.may_share]
    lowest = next((t for t in GRID if not any(a >= t for a in wrong)), None)
    return None if lowest is None else round(lowest + (1 - lowest) / 4, 4)


def report(pairs: Sequence[Pair], hit: Sequence[bool]) -> dict[str, Any]:
    both = list(zip(pairs, hit, strict=True))
    same, near = [x for x in both if x[0].may_share], [x for x in both if not x[0].may_share]
    wrong = [p for p, h in near if h]
    families, broken = {p.family for p, _ in near}, {p.family for p in wrong}
    return {
        "near_misses": len(near),
        "false_hits": len(wrong),
        "false_hit_share": round(len(wrong) / len(near), 4),
        "false_hit_share_95_upper": round(most(len(wrong), len(near)), 4),
        "questions": len(families),
        "questions_with_a_false_hit": len(broken),
        "questions_with_a_false_hit_95_upper": round(most(len(broken), len(families)), 4),
        "other_wordings_hit": _of(same),
        "other_wordings_hit_by_language": _by(lambda p: p.language, same),
        "false_hits_by_kind": _by(lambda p: p.kind, near),
        "false_hits_by_language": _by(lambda p: p.language, near),
        "false_hits_in_full": [{"kind": p.kind, "cached": p.cached, "asked": p.asked} for p in wrong],
    }


def answer(share: float, upper: float) -> str:
    if upper < BAR:
        return "passed"
    return "can't tell" if share < BAR else "missed"


Scored = Sequence[tuple[Pair, bool]]


def _of(some: Scored) -> str:
    return f"{sum(hit for _, hit in some)}/{len(some)}"


def _by(what: Callable[[Pair], str], some: Scored) -> dict[str, str]:
    return {name: _of([x for x in some if what(x[0]) == name]) for name in sorted({what(p) for p, _ in some})}
