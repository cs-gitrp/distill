"""How words are spelled. A module of its own because the tools that make the lists of `word_lists.py` need it."""

from __future__ import annotations

import re
from collections.abc import Iterable

SAME_SOUND = [
    pair.split(":")
    for pair in "ei:e ai:e ay:e ey:e au:o ou:o ee:i oo:u eh:ah w:v ph:f chh:ch z:j q:k x:ksh iy:y ie:e".split()
]
DOUBLE = re.compile(r"(.)\1+")


def fold(word: str) -> str:
    """One spelling for the many ways the same Hindi word is typed: "byaaj", "byaj"; "pehli", "pahlee"."""
    word = word.lower()
    for typed, one in SAME_SOUND:
        word = word.replace(typed, one)
    return DOUBLE.sub(r"\1", word)


def made_from(words: Iterable[str]) -> set[str]:
    """Words for who does something: "preparer" from "prepare", "implementers", "mitigator", "requestor"."""
    verbs = [w for w in words if not w.endswith(("s", "ing", "ed", "er", "y"))]  # not "kissing"
    out = {w.removesuffix("e") + end for w in verbs for end in ("er", "ers")}
    return out | {w.removesuffix("e") + end for w in verbs if w.endswith(("ate", "t")) for end in ("or", "ors")}
