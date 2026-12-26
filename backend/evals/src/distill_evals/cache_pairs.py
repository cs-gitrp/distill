"""The pairs that say which questions may share a cached answer: other wordings of a question, which may, and questions
that only look like it, which may not. See `evals/cache/README.md`.

A question and everything written around it stay in one half, so nothing the rules were tuned on comes back in the test.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[4] / "evals" / "cache"
LANGUAGES = ("english", "hinglish", "hindi")
SEED = "answer cache, 26 Dec 2026"
SAME = "same"
KINDS = {
    "number", "date", "amount", "unit", "negation", "comparison", "opposite", "name", "order", "language", "subject",
    "who", "person", "scope",
}  # fmt: skip


@dataclass(frozen=True, slots=True)
class Pair:
    cached: str  # answered before
    asked: str  # comes now
    kind: str  # SAME, or how it differs
    language: str
    family: str

    @property
    def may_share(self) -> bool:
        return self.kind == SAME


def half(name: str, folder: Path = FOLDER) -> list[Pair]:
    """The `practice` or the `test` half."""
    if name not in ("practice", "test"):
        raise ValueError(f"there is no half called {name!r}")
    out: list[Pair] = []
    for language in LANGUAGES:
        families = list(read(folder / f"{language}.txt", language))
        random.Random(f"{SEED}/{language}").shuffle(families)  # noqa: S311 - a draw anybody can repeat
        cut = len(families) // 2
        out += [p for family in (families[:cut] if name == "practice" else families[cut:]) for p in family]
    return out


def read(path: Path, language: str) -> Iterator[list[Pair]]:
    """One family after the other."""
    for block in path.read_text(encoding="utf-8").strip().split("\n\n"):
        first, *rest = block.splitlines()
        if not first.startswith("? "):
            raise ValueError(f"{path.name}: a family starts with its question, not with {first!r}")
        asked = first[2:]
        yield [Pair(asked, text, kind, language, asked) for kind, text in map(_line, rest)]


def _line(line: str) -> tuple[str, str]:
    mark, _, text = line.partition(" ")
    kind = SAME if mark == "=" else mark.removesuffix(":")
    if not text or (kind != SAME and (kind not in KINDS or not mark.endswith(":"))):
        raise ValueError(f"not a pair: {line!r}")
    return kind, text


def fingerprint(folder: Path = FOLDER) -> str:
    """Of the pairs themselves, however a checkout ends its lines."""
    whole = b"\0".join((folder / f"{n}.txt").read_bytes().replace(b"\r\n", b"\n") for n in LANGUAGES)
    return f"sha256:{hashlib.sha256(whole).hexdigest()}"
