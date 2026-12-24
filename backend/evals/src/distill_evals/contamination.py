"""Keeps test data out of training sets (C8).

Each registered test set is a file of hashes in `evals/exclusions/`, so the list can be public without giving the
questions away. A row is refused when it holds
- a registered text word for word, inside a longer message or not;
- most of one (`MOST` of its 3-word pieces), which catches small rewording. Real paraphrases need the embedding check;
- any 13 words in a row from a registered document (one piece in `SAMPLE` is kept, so a sentence or two is enough).
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

LONG = 13
SHORT = 3
MOST = 0.8
SAMPLE = 8
WORD = re.compile(r"[\w\u0900-\u097f]+")


def words(text: str) -> list[str]:
    return WORD.findall(unicodedata.normalize("NFKC", text).casefold())


def _hash(piece: Sequence[str]) -> str:
    return hashlib.blake2b(" ".join(piece).encode(), digest_size=6).hexdigest()


def pieces(w: Sequence[str], n: int) -> set[str]:
    return {_hash(w[i : i + n]) for i in range(len(w) - n + 1)}


def _kept(h: str) -> bool:
    return int(h[-2:], 16) % SAMPLE == 0


@dataclass(frozen=True, slots=True)
class Registered:
    """One test set: its short texts (questions) and its long ones (documents)."""

    name: str
    source: str
    texts: tuple[tuple[int, str, frozenset[str]], ...]  # words, hash of the whole, its 3-word pieces
    documents: frozenset[str] = frozenset()

    @classmethod
    def of(cls, name: str, source: str, texts: Iterable[str], documents: Iterable[str] = ()) -> Registered:
        rows = {(len(w), _hash(w), frozenset(pieces(w, SHORT))) for t in texts if (w := words(t))}
        parts = frozenset(h for d in documents for h in pieces(words(d), LONG) if _kept(h))
        return cls(name, source, tuple(sorted(rows, key=lambda r: r[:2])), parts)

    def save(self, folder: Path) -> Path:
        path = folder / f"{self.name}.json"
        body = {
            "name": self.name,
            "source": self.source,
            "texts": [[n, whole, " ".join(sorted(p))] for n, whole, p in self.texts],
            "documents": " ".join(sorted(self.documents)),
        }
        path.write_text(json.dumps(body, indent=0) + "\n", encoding="utf-8", newline="\n")
        return path

    @classmethod
    def load(cls, path: Path) -> Registered:
        d = json.loads(path.read_text(encoding="utf-8"))
        texts = tuple((n, whole, frozenset(p.split())) for n, whole, p in d["texts"])
        return cls(d["name"], d["source"], texts, frozenset(d["documents"].split()))


@dataclass(frozen=True, slots=True)
class Hit:
    row: int
    test_set: str
    why: str  # "text", "reworded" or "document"


@dataclass(slots=True)
class Guard:
    sets: Sequence[Registered]
    _whole: dict[int, dict[str, str]] = field(init=False)

    def __post_init__(self) -> None:
        if not any(s.texts or s.documents for s in self.sets):
            raise ValueError("no test data is registered, so nothing could be caught")
        self._whole = {}
        for s in self.sets:
            for n, whole, _ in s.texts:
                self._whole.setdefault(n, {})[whole] = s.name

    @classmethod
    def from_folder(cls, folder: Path) -> Guard:
        return cls([Registered.load(p) for p in sorted(folder.glob("*.json"))])

    def check(self, rows: Iterable[Sequence[str]]) -> list[Hit]:
        """Every row that holds test data. A row is the texts of one training example."""
        return [hit for i, row in enumerate(rows) if (hit := self._row(i, row))]

    def _row(self, i: int, texts: Sequence[str]) -> Hit | None:
        for text in texts:
            w = words(text)
            for n, known in self._whole.items():
                # a text of one or two words ("Thank you") would be found everywhere: only a whole message counts
                found = known.keys() & (pieces(w, n) if n >= SHORT else {_hash(w)} if len(w) == n else set())
                if found:
                    return Hit(i, known[min(found)], "text")
            short, long = pieces(w, SHORT), {h for h in pieces(w, LONG) if _kept(h)}
            for s in self.sets:
                if any(p and len(p & short) >= MOST * len(p) for _, _, p in s.texts):
                    return Hit(i, s.name, "reworded")
                if long & s.documents:
                    return Hit(i, s.name, "document")
        return None
