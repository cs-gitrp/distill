"""How far apart two times are, and how sure that is, when people are counted and not their calls.

What one person did on one day is one unit. The same person on several days tells less than as many different ones, and
days differ by themselves: both make a change less sure.
"""

from __future__ import annotations

import math
import zlib
from array import array
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from distill_evals.drift_calls import Call, Told

DAY = 86_400.0
SEVERAL = 3  # people; what the app does for so many is no slip of a test
LEAST_SPREAD = 0.075  # that of a share of 1 in 12: with fewer, chance has a longer tail than Student's t knows of
FOLDS = 4
RARE = 0.005  # what fewer than 1 in 200 had is something the model hardly knows
Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class Units:
    """What each person did on each day, which is what is counted."""

    of: Ints  # call -> unit
    who: Ints  # unit -> person
    day: Ints  # unit -> day
    people: int
    days: int

    @classmethod
    def of_calls(cls, calls: Sequence[Call] | Sequence[Told], end: float) -> Units:
        """Days are counted back from `end`, so a day is 24 hours of the clock like the one just gone."""
        units: dict[tuple[str, int], int] = {}
        who: dict[str, int] = {}
        of = [units.setdefault((c.who, int((end - c.at) // DAY)), len(units)) for c in calls]
        whose = [who.setdefault(w, len(who)) for w, _ in units]
        day = np.array([d for _, d in units], dtype=np.int64)
        return cls(np.array(of, dtype=np.int64), np.array(whose, dtype=np.int64), day, len(who), len(np.unique(day)))

    def average(self, x: Floats) -> Floats:
        n = np.bincount(self.of, minlength=len(self.who))
        return np.asarray(np.bincount(self.of, weights=x, minlength=len(self.who)) / n, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class Change:
    before: float
    now: float
    se: float
    chance: float

    @property
    def by(self) -> float:
        return self.now - self.before


def change(y0: Floats, u0: Units, y1: Floats, u1: Units) -> Change:
    """The difference of two averages over units, and how likely one as large would be without drift."""
    v0 = float(y0.var(ddof=1))  # without drift the new ones spread like the old ones do
    own = max(v0, LEAST_SPREAD) * _repeated(y1, u1.who) / len(y1)
    learnt = v0 * _repeated(y0, u0.who) / len(y0)
    days = _between_days(y0, u0.day) * (1 / u1.days + 1 / u0.days)
    total = own + learnt + days
    df = total**2 / (own**2 / (u1.people - 1) + learnt**2 / (u0.people - 1) + days**2 / max(1, u0.days - 1))
    before, now, se = float(y0.mean()), float(y1.mean()), math.sqrt(total)
    return Change(before, now, se, chance((now - before) / se, df))


def chance(t: float, df: float) -> float:
    """Two-sided tail of Student's t, after Wallace (1959): right to a few percent of itself, also far out."""
    z = (8 * df + 1) / (8 * df + 3) * math.sqrt(df * math.log1p(t * t / df))
    return math.erfc(z / math.sqrt(2))


def _repeated(y: Floats, who: Ints) -> float:
    """How much less the same people on several days tell than as many different ones."""
    d = y - y.mean()
    alone = float(d @ d)
    together = np.bincount(who, weights=d)
    return max(1.0, float(together @ together) / alone) if alone > 0 else 1.0


def _between_days(y: Floats, day: Ints) -> float:
    """The spread of the days themselves, without what comes from having other people on each."""
    _, of, n = np.unique(day, return_inverse=True, return_counts=True)
    d, total = len(n), len(y)
    if d < 2 or total <= d:
        return 0.0
    means = np.bincount(of, weights=y) / n
    within = float(((y - means[of]) ** 2).sum()) / (total - d)
    between = float((n * (means - y.mean()) ** 2).sum()) / (d - 1)
    return max(0.0, (between - within) / ((total - float((n**2).sum()) / total) / (d - 1)))


# words: which texts does a simple reader tell from the old ones?


@dataclass(frozen=True, slots=True)
class Bags:
    """The different words of each unit, one after the other."""

    word: Ints
    of: Ints  # word -> unit
    fold: Ints  # unit -> fold, the same for all that one person says
    units: Units

    def only(self, keep: NDArray[np.bool_]) -> Bags:
        renamed = np.cumsum(keep) - 1
        mine = keep[self.of]
        u = self.units
        kept = Units(renamed[:0], u.who[keep], u.day[keep], len(np.unique(u.who[keep])), len(np.unique(u.day[keep])))
        return Bags(self.word[mine], renamed[self.of[mine]], self.fold[keep], kept)


def bags(calls: Sequence[Call], said: Sequence[tuple[str, ...]], units: Units, vocabulary: dict[str, int]) -> Bags:
    whole: defaultdict[int, set[str]] = defaultdict(set)
    fold = np.zeros(len(units.who), dtype=np.int64)
    for c, words, u in zip(calls, said, units.of.tolist(), strict=True):
        whole[u].update(words)
        fold[u] = zlib.crc32(c.who.encode()) % FOLDS
    word, of = array("q"), array("q")
    for u, theirs in whole.items():
        word.extend(vocabulary.setdefault(w, len(vocabulary)) for w in sorted(theirs))
        of.extend([u] * len(theirs))
    return Bags(np.array(word, dtype=np.int64), np.array(of, dtype=np.int64), fold, units)


def unlike(old: Bags, new: Bags, size: int) -> tuple[Floats, Floats]:
    """Which of the new units read unlike the old ones, by a reader that knows the old ones and three quarters of the
    new people, and has never seen this person: by words that were rare before, and by any words.

    It gives each word a weight, by how much more common it is in the new texts, and a unit the average of its words.
    Unlike is what scores higher than 19 of 20 old ones. What only one person says never counts for anybody else.
    """
    rare, any_ = np.zeros(len(new.fold)), np.zeros(len(new.fold))
    for f in range(FOLDS):
        sides, count, people = (old, new), [], []
        for b in sides:
            count.append(np.bincount(b.word[b.fold[b.of] != f], minlength=size).astype(np.float64))
            people.append(max(1.0, float((b.fold != f).sum())))
        usual = (count[0] + count[1] + 0.5) / (people[0] + people[1] + 1)
        before, now = ((c + usual) / (n + 1) for c, n in zip(count, people, strict=True))
        weight = np.log(now) - np.log(before)
        weight[count[0] + count[1] < SEVERAL] = 0.0
        for out, w in ((any_, weight), (rare, np.where(before <= RARE, weight, 0.0))):
            score = [_average(b, w, b.fold == f) for b in sides]
            if len(score[0]) and len(score[1]):
                out[new.fold == f] = above(score[0], score[1]) > 0.95
    return rare, any_


def _average(b: Bags, weight: Floats, mine: NDArray[np.bool_]) -> Floats:
    theirs = mine[b.of]
    total = np.bincount(b.of[theirs], weights=weight[b.word[theirs]], minlength=len(mine))
    many = np.bincount(b.of[theirs], minlength=len(mine))
    return np.asarray((total / np.maximum(many, 1))[mine], dtype=np.float64)


def above(others: Floats, mine: Floats) -> Floats:
    """The share of the others each one lies above. Equal ones count half."""
    s = np.sort(others)
    both = np.searchsorted(s, mine, "left") + np.searchsorted(s, mine, "right")
    return np.asarray(both / (2 * len(s)), dtype=np.float64)
