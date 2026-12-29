"""Which of the small model's answers the app gets, and which ones the original gives after all (ADR-0029).

The small model answers first. A number then says how much its answer, to this question, looks like those that were
worse than the original's. From a limit on, the original answers instead. So this can only take answers away from the
small model: what the app gets becomes no worse by it, only dearer and slower for the ones that are passed on.

The number comes from the words of the question, the last words of the answer and a few lengths, weighed by a table that
was learnt from pairs of answers to the same questions (`distill_evals.risk`). It is plain arithmetic, done in the
gateway while a person waits, so nothing here needs a library or a second model.
"""

from __future__ import annotations

import math
import re
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import chain, pairwise
from typing import Any

WORD = re.compile(r"[^\W\d_]+|\d|[^\w\s]")
DIGIT, NUMBER, OTHER = re.compile(r"\d"), re.compile(r"\d+"), re.compile(r"[^\x00-\x7f]")
PLACES = 4096  # a word's place in the table is its checksum, so no list of words is kept
WORDS, NEAR, SIGNS, END = 600, 5000, 8000, 400  # how much of a long question is read, from its end, and of an answer
NUMBERS = 8
VERSION = 1


@dataclass(frozen=True, slots=True)
class Marks:
    """What is looked at. No word can be read out of it, only that some of them had this place."""

    words: Mapping[int, float]
    numbers: tuple[float, ...]


def marks(question: str, answer: str, written: int) -> Marks:
    """`written`: how many tokens the small model needed, thinking included, as its server counts them."""
    part = question[-SIGNS:]
    size = max(1, len(part))
    return Marks(
        {**_placed(part[-NEAR:], 0), **_placed(answer[-END:], PLACES)},
        (
            math.log1p(len(question)),
            math.log1p(question.count("\n")),
            len(DIGIT.findall(part)) / size,
            math.log1p(len(NUMBER.findall(part))),
            len(OTHER.findall(part)) / size,
            math.log1p(part.count("?")),
            math.log1p(max(0, written)),
            math.log1p(len(answer)),
        ),
    )


def _placed(text: str, first: int) -> dict[int, float]:
    """Each word and each two in a row, once, together of length 1."""
    words = WORD.findall(text.lower())[-WORDS:]
    sums = {word: zlib.crc32(word.encode()) for word in set(words)}
    after = {word: f" {word}".encode() for word in sums}  # the sum of "a b" goes on from the sum of "a"
    counted: dict[int, float] = {}
    for one in chain(sums.values(), [zlib.crc32(after[b], sums[a]) for a, b in set(pairwise(words))]):
        place = first + one % PLACES
        counted[place] = counted.get(place, 0.0) + 1.0
    length = math.sqrt(sum(v * v for v in counted.values())) or 1.0
    return {place: v / length for place, v in counted.items()}


def evened(numbers: Sequence[float], usual: Sequence[float], spread: Sequence[float]) -> list[float]:
    """The numbers as steps from the usual one, none of them so far out that it decides alone. How much was written gets
    a second column: both very little and very much can be a bad sign."""
    steps = [min(4.0, max(-4.0, (x - u) / s)) for x, u, s in zip(numbers, usual, spread, strict=True)]
    return [s / 3 for s in steps[:6]] + [s / 2 for s in steps[6:]] + [(steps[6] ** 2 - 1) / 2]


@dataclass(frozen=True, slots=True)
class Risk:
    """Learnt for one small model on one job. It says nothing about another."""

    words: tuple[float, ...]
    numbers: tuple[float, ...]
    first: float
    usual: tuple[float, ...]
    spread: tuple[float, ...]
    limit: float  # an answer at the limit is passed on

    def of(self, question: str, answer: str, written: int) -> float:
        seen = marks(question, answer, written)
        even = evened(seen.numbers, self.usual, self.spread)
        by_words = math.fsum(self.words[place] * v for place, v in seen.words.items())
        return self.first + by_words + math.fsum(w * v for w, v in zip(self.numbers, even, strict=True))

    def keeps(self, question: str, answer: str, written: int) -> bool:
        return self.of(question, answer, written) < self.limit

    def record(self) -> dict[str, Any]:
        """For a file. The table is mostly noughts to five places, so only the others are written."""
        return {
            "version": VERSION,
            "words": {str(i): round(w, 5) for i, w in enumerate(self.words) if round(w, 5)},
            "numbers": list(self.numbers),
            "first": self.first,
            "usual": list(self.usual),
            "spread": list(self.spread),
            "limit": self.limit if math.isfinite(self.limit) else ("all" if self.limit > 0 else "none"),
        }

    @classmethod
    def read(cls, record: Mapping[str, Any]) -> Risk:
        if record.get("version") != VERSION:
            raise ValueError(f"a risk table of version {record.get('version')}, and this reads version {VERSION}")
        words = [0.0] * (2 * PLACES)
        for place, w in record["words"].items():
            words[int(place)] = float(w)
        limit = record["limit"]
        if isinstance(limit, str):
            limit = {"all": math.inf, "none": -math.inf}[limit]
        numbers, usual, spread = (tuple(map(float, record[k])) for k in ("numbers", "usual", "spread"))
        if len(numbers) != NUMBERS + 1 or len(usual) != NUMBERS or len(spread) != NUMBERS or min(spread) <= 0:
            raise ValueError("a risk table with parts missing")
        if not all(map(math.isfinite, (*words, *numbers, *usual, *spread, float(record["first"])))):
            raise ValueError("a risk table with a number that is none")
        return cls(tuple(words), numbers, float(record["first"]), usual, spread, float(limit))
