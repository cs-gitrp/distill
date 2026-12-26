"""The time a slice's model learnt from, made ready to be compared with."""

from __future__ import annotations

import zlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from functools import cached_property

import numpy as np

from distill_evals.drift_calls import PIECE, Call, Told, language, pieces_of, plain
from distill_evals.drift_counting import DAY, SEVERAL, Floats, Units, bags, unlike

LEAST_PEOPLE = 20  # on either side
LEAST_DAYS = 7  # the model has to have learnt from, or nobody knows how much its days differ
FEW = 6  # pieces, and a fifth of them all: a name that is scrubbed by now and wasn't then changes up to five
NEARLY_ALL = 0.95
Said = tuple[str, tuple[str, ...]]  # the language of a call, and its different words


class Learnt:
    """The slice's calls the model learnt from and was examined on, made ready to compare with.

    `whole` says whether all of that time is still on record. When a part is past its keeping time, a tool that isn't
    in the rest may well have been in it, so nothing can be called never seen any more. `part` is the share of all calls
    that these are, when only a sample was read.
    """

    def __init__(
        self,
        calls: Sequence[Call],
        until: float,
        outcomes: Sequence[Told] = (),
        whole: bool = True,
        part: float = 1.0,
    ) -> None:
        self.until, self.whole, self.outcomes, self.part = until, whole, list(outcomes), part
        self.task = list(calls)
        self.calls = [c for c in calls if c.inside]
        self.uncut = [c for c in self.calls if not c.cut]
        pieces = [pieces_of(c.text) for c in one_each(self.uncut)]
        self.seen = frozenset().union(*pieces)
        self.always = self._always(pieces)
        self.units = Units.of_calls(self.calls, until)
        self._same: dict[str, str] = {}
        self.said = [self.own_words(c) for c in self.calls]
        self.sizes = np.sort(np.array([c.size for c in self.calls], dtype=np.float64))
        self.vocabulary: dict[str, int] = {}
        self.bags = bags(self.calls, [w for _, w in self.said], self.units, self.vocabulary)
        self.unlike = self._unlike() if self.enough else (np.zeros(0), np.zeros(0))

    @property
    def enough(self) -> bool:
        return self.units.people >= LEAST_PEOPLE and self.units.days >= LEAST_DAYS

    def _always(self, pieces: Sequence[frozenset[str]]) -> frozenset[str]:
        """What the app writes into every call, apart from the words the slice is known by."""
        if len(pieces) < LEAST_PEOPLE:
            return frozenset()
        always, without = frozenset.intersection(*pieces), defaultdict[str, set[str]](set)
        for c in self.uncut if always else ():
            for p in always - pieces_of(c.text):
                without[p].add(c.who)
        return frozenset(p for p in always if len(without[p]) < SEVERAL)

    def never_had(self, pieces: Iterable[str]) -> frozenset[str]:
        """Those of the pieces that next to nobody's calls had, on no day. None at all when the app is known to write
        something else every day, like the news."""
        new = frozenset(pieces) - self.seen
        if len(new) < FEW or self._changes_daily:
            return frozenset()
        had = defaultdict[str, set[str]](set)
        for c in self.uncut:
            for p in new & pieces_of(c.text):
                had[p].add(c.who)
        return frozenset(p for p in new if len(had[p]) < SEVERAL)

    @cached_property
    def _changes_daily(self) -> bool:
        by = defaultdict[int, list[Call]](list)
        for c in self.uncut:
            by[int((self.until - c.at) // DAY)].append(c)
        days = [[pieces_of(c.text) for c in one_each(calls, 40)] for calls in by.values()]
        on = Counter(p for day in days for p in frozenset().union(*day))
        return any(sum(on[p] == 1 for p in shared(day)) >= FEW for day in days if len(day) >= LEAST_PEOPLE)

    def own_words(self, c: Call) -> Said:
        """The language and the words of a call, without what the app writes around every question."""
        w = plain(c.text)
        if self.always:
            app = [False] * len(w)
            for i in range(len(w) - PIECE + 1):
                if " ".join(w[i : i + PIECE]) in self.always:
                    app[i : i + PIECE] = [True] * PIECE
            w = [x for x, theirs in zip(w, app, strict=True) if not theirs]
        # one string for each word, however many calls it is in: long texts would fill the memory otherwise
        return language(" ".join(w)), tuple(self._same.setdefault(x, x) for x in set(w) - {"0"})

    def _unlike(self) -> tuple[Floats, Floats]:
        """Each of the model's own days read as if it were today, to know what an ordinary day looks like."""
        out = np.zeros(len(self.units.who)), np.zeros(len(self.units.who))
        for d in np.unique(self.units.day):
            today = self.units.day == d
            for whole, part in zip(
                out, unlike(self.bags.only(~today), self.bags.only(today), len(self.vocabulary)), strict=True
            ):
                whole[today] = part
        return out


def one_each(calls: Sequence[Call], most: int = 200) -> list[Call]:
    """One call of each of up to `most` people, whoever they are."""
    by = {c.who: c for c in calls}
    return [by[w] for w in sorted(by, key=lambda w: zlib.crc32(w.encode()))[:most]]


def shared(pieces: Sequence[frozenset[str]]) -> list[str]:
    count = Counter(p for ps in pieces for p in ps)
    return [p for p, n in count.items() if n >= NEARLY_ALL * len(pieces)]
