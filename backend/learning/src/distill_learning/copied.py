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
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from distill_learning.word_lists import NOBODY, RARELY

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


def _long(text: str) -> set[str]:
    return {w for w in words(text) if len(w) >= SHORT}


def _pieces(texts: Iterable[str]) -> set[str]:
    return {piece for t in texts for piece in runs(t) | _long(t)}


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
        self._by = {person: f" {' | '.join(said)} " for person, said in by.items()}
        self._shown: defaultdict[str, set[str]] = defaultdict(set)  # piece -> whose chat it was made from
        given = list(given)
        self._given_words = {w for text in given for w in words(text)}
        self._given_runs = {r for text in given for r in runs(text)}

    def show(self, person: str, text: str, own: Sequence[str]) -> None:
        """The improving model was shown this as well, which another model made of what `person` said: a reply, or what
        was searched for in the end. Words of the instructions that model was given (`own`) come from nobody."""
        new = _pieces([text]) - _pieces(own)
        for piece in new:
            self._shown[piece].add(person)

    def in_(self, *texts: str) -> Copied:
        some = {r for t in texts for r in runs(t)} - self._given_runs
        single = {w for t in texts for w in _long(t)} - self._given_words - NOBODY - RARELY
        return Copied(sum(map(self._of_few, some)), sum(map(self._of_few, single)))

    def _of_few(self, piece: str) -> bool:
        people = {person for person, said in self._by.items() if f" {piece} " in said} | self._shown.get(piece, set())
        return 0 < len(people) < MANY
