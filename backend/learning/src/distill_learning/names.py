"""Finds people's names with GLiNER, the model that won the comparison in `tools/spikes/name_models.py`.

Needs `gliner==0.2.31 tiktoken protobuf` and torch, which nothing else in this package does. They are large, so only the
jobs that scrub install them.
"""

from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from typing import Any

MODEL = "urchade/gliner_multi_pii-v1"
THRESHOLD = 0.5
WINDOW, OVERLAP = 600, 100  # characters; the model reads a limited number of words at once
REMEMBERED = 4096


def windows(text: str, size: int = WINDOW, overlap: int = OVERLAP) -> list[tuple[int, str]]:
    """Pieces that overlap, so a name on an edge is whole in one of them. Cut at spaces where there are any."""
    out, at = [], 0
    while True:
        end = min(at + size, len(text))
        if end < len(text) and (space := text.rfind(" ", at + overlap + 1, end)) != -1:
            end = space
        out.append((at, text[at:end]))
        if end == len(text):
            return out
        back = text.find(" ", end - overlap, end)
        at = back + 1 if back != -1 else end - overlap


class NameFinder:
    def __init__(self, model: Any = None) -> None:
        if model is None:
            from gliner import GLiNER  # type: ignore[import-not-found,unused-ignore]

            model = GLiNER.from_pretrained(MODEL)
        self._model = model
        self._seen: OrderedDict[bytes, list[tuple[int, int]]] = OrderedDict()  # hashes and positions, never text

    def __call__(self, text: str) -> list[tuple[int, int]]:
        if not re.search(r"[^\W\d_]{2}", text):
            return []
        key = hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()
        if key in self._seen:  # an agent sends the same system prompt and history with every step
            self._seen.move_to_end(key)
            return self._seen[key]
        spans = {
            (at + e["start"], at + e["end"])
            for at, piece in windows(text)
            for e in self._model.predict_entities(piece, ["person"], threshold=THRESHOLD)
        }
        self._seen[key] = sorted(spans)
        if len(self._seen) > REMEMBERED:
            self._seen.popitem(last=False)
        return self._seen[key]
