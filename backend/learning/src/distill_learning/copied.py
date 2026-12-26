"""Whether instructions hold text from the conversations they were improved on (ADR-0024).

A model that improves instructions likes to paste an example into them. With real people's conversations that is a leak:
the instructions are sent with everybody's request. With made-up ones it is learning the exercise by heart.

What many people say belongs to nobody, so the rule counts people. A piece is copied when it is in the conversations of
fewer than `MANY` different people, not among the words that were given to start with, and either

- `RUN` words in a row, or
- one word of three letters or digits and more that is not an ordinary English word, or is one that many people are
  called ("mark", "can"): a name, a number, a code.

It can't see a sentence said again in other words, a common word that means one person in one chat, or a short number.
"""

from __future__ import annotations

import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from distill_learning.names import NOBODY, RARELY

RUN = 5  # words
MANY = 5  # people
SHORT = 3  # letters: below that a word says too little


class _Plain(dict[int, str]):
    """Letters, their marks and digits stay; what can't be seen goes; everything else parts two words. `\\w` would cut a
    Hindi word at every vowel sign."""

    def __missing__(self, code: int) -> str:
        kind = unicodedata.category(chr(code))
        self[code] = chr(code) if kind[0] in "LMN" else "" if kind == "Cf" else " "
        return self[code]


_PLAIN = _Plain()


def words(text: str) -> list[str]:
    return unicodedata.normalize("NFKC", text).casefold().translate(_PLAIN).split()


def runs(text: str) -> set[str]:
    w = words(text)
    return {" ".join(w[i : i + RUN]) for i in range(len(w) - RUN + 1)}


@dataclass(frozen=True, slots=True)
class Copied:
    """How much was copied. The pieces themselves are never written anywhere: they may be somebody's."""

    runs: int
    words: int

    def __bool__(self) -> bool:
        return bool(self.runs or self.words)


class Said:
    """Everything the improving model could have seen, by who said it."""

    def __init__(self, texts: Iterable[tuple[str, str]], given: Iterable[str]) -> None:
        """`texts` is (person, text); `given` are the app's own words and what the improving model was told."""
        by: defaultdict[str, list[str]] = defaultdict(list)
        for person, text in texts:
            by[person].append(" ".join(words(text)))
        self._by = [f" {' | '.join(said)} " for said in by.values()]
        given = list(given)
        self._given_words = {w for text in given for w in words(text)}
        self._given_runs = {r for text in given for r in runs(text)}

    def in_(self, *texts: str) -> Copied:
        some = {r for t in texts for r in runs(t)} - self._given_runs
        single = {w for t in texts for w in words(t) if len(w) >= SHORT} - self._given_words - NOBODY - RARELY
        return Copied(sum(map(self._of_few, some)), sum(map(self._of_few, single)))

    def _of_few(self, piece: str) -> bool:
        people = sum(f" {piece} " in said for said in self._by)
        return 0 < people < MANY
