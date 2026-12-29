"""How a way of telling the same question in other words is scored: `evals/bars/2026-12-26-phase4-l1-cache.json`. The
only one we built passed and was no use (ADR-0012)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from distill_evals.cache_pairs import Pair

BAR = 0.01


def most(k: int, n: int, sure: float = 0.95) -> float:
    """Upper end of the one-sided Clopper-Pearson interval: the largest share that still gives k or fewer in n often
    enough to be believed."""
    if k >= n:
        return 1.0
    ways = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in range(k + 1)]
    low, high = 0.0, 1.0
    for _ in range(60):
        p = (low + high) / 2  # in logarithms: from 1,030 on, the ways to pick half of them are more than a float holds
        few = math.fsum(math.exp(w + i * math.log(p) + (n - i) * math.log1p(-p)) for i, w in enumerate(ways))
        low, high = (p, high) if few > 1 - sure else (low, p)
    return high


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
