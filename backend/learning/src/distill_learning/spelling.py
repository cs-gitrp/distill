"""One spelling for Hindi typed in Latin letters. A module of its own because the tool that makes the lists needs it."""

from __future__ import annotations

import re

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
