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
REMEMBERED = 20_000  # pieces
# The model calls every word for a person a name: "you", "user", "staff". Replacing those garbles an app's instructions
# and hides nobody, so a finding made only of these is dropped. Nothing that is also somebody's name belongs here.
ROLES = frozenset(
    """
    i me my mine myself we us our ours ourselves you your yours yourself yourselves he him his himself she her hers
    herself they them their theirs themselves who whom whose someone somebody anyone anybody everyone everybody nobody
    user users assistant assistants system human humans person persons people individual individuals customer customers
    client clients employee employees staff worker workers member members owner owners author authors reader readers
    applicant applicants candidate candidates tenant tenants landlord patient patients doctor doctors nurse nurses
    teacher teachers student students parent parents child children kid kids baby babies infant infants adult adults
    man men woman women boy boys girl girls mother father brother sister son daughter wife husband spouse family
    manager managers admin admins administrator administrators operator operators vendor vendors supplier suppliers
    contractor contractors professional professionals expert experts agent agents officer officers citizen citizens
    aap tum tumhara aapka mera meri mujhe hum hamara unka uska iska
    मैं मेरा मेरी मुझे हम हमारा आप आपका आपकी तुम वह वे उनका उसका लोग व्यक्ति ग्राहक मरीज़ डॉक्टर बच्चे बच्चा
    a an the and or of for with this that these those any all each every other new
    """.split()
)
SPLIT = re.compile(r"[\s.,;:!?()\[\]{}\"“”/|*_#-]+")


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


def is_role(text: str) -> bool:
    """Whether this is a word for people in general, not a name."""
    words = [w for part in SPLIT.split(text.casefold()) if (w := re.sub(r"['’](?:s|re|ll|ve|d|m)?$", "", part))]
    return bool(words) and all(w in ROLES for w in words)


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
        return sorted({(at + a, at + b) for at, piece in windows(text) for a, b in self._in_piece(piece)})

    def _in_piece(self, piece: str) -> list[tuple[int, int]]:
        """Remembered by piece: an app's prompt always begins the same way, and an agent repeats its history."""
        key = hashlib.sha256(piece.encode("utf-8", "surrogatepass")).digest()
        if key in self._seen:
            self._seen.move_to_end(key)
            return self._seen[key]
        found = self._model.predict_entities(piece, ["person"], threshold=THRESHOLD)
        spans = [(e["start"], e["end"]) for e in found if not is_role(piece[e["start"] : e["end"]])]
        self._seen[key] = spans
        if len(self._seen) > REMEMBERED:
            self._seen.popitem(last=False)
        return spans
