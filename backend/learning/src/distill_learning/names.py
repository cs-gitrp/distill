"""Finds people's names with GLiNER, the model that won the comparison in `tools/spikes/name_models.py`.

Needs `gliner==0.2.31 tiktoken protobuf` and torch, which nothing else in this package does. They are large, so only the
jobs that scrub install them.
"""

from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

MODEL = "urchade/gliner_multi_pii-v1"
REVISION = "1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d"  # it reads raw text: a changed one must not come in by itself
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
    teacher teachers student students parent parents child children kid kids babies infant infants adult adults
    man men woman women boy boys girl girls mother father brother sister son daughter wife husband spouse family
    manager managers admin admins administrator administrators operator operators vendor vendors supplier suppliers
    contractor contractors professional professionals expert experts agent agents officer officers citizen citizens
    aap tum tumhara aapka mera meri mere mujhe hum hamara unka uska iska naam bhai bhaiya didi
    मैं मैंने मेरा मेरी मेरे मुझे हम हमने हमें हमारा हमारी हमारे आप आपने आपको आपका आपकी आपके तुम तुम्हें तुम्हारा तुम्हारी तुम्हारे
    वह वे यह ये इस उस इन उन इसका इसकी इसके उसका उसकी उसके उनका उनकी उनके अपना अपनी अपने कौन कोई सभी
    लोग लोगों व्यक्ति व्यक्तियों व्यक्तिगत ग्राहक ग्राहकों मरीज़ मरीज मरीज़ों मरीजों डॉक्टर डॉक्टरों नर्स बच्चे बच्चा बच्ची बच्चों
    कर्मचारी कर्मचारियों उपयोगकर्ता उपयोगकर्ताओं करदाता करदाताओं निवेशक निवेशकों छात्र छात्रों किशोरों वयस्क वयस्कों
    पति पत्नी जीवनसाथी रिश्तेदार रिश्तेदारों परिवार किराएदार किरायेदार सहायक
    अगर यदि और या कि जो जब तो भी का की के को से में पर एक दो अन्य अलग दूसरा दूसरी दूसरे पहला पहली पहले साल महीने उदाहरण नमस्ते
    a an the and or of for with this that these those any all each every other new
    """.split()
)
LITTLE = frozenset(
    """
    you i we he she it they there here the a an this that these those all any each every no not my your his her our
    their its in on by to of for from at with up down into over under as be if when where who what how
    van der den von de del bin ibn
    """.split()
)
# Common English words that nobody is called, and those that are a name of few people. How that was found out is in
# tools/ordinary_words.py and ADR-0015
_LISTS = (Path(__file__).parent / "ordinary_words.txt").read_text(encoding="utf-8")
NOBODY, RARELY, LESS_COMMON = (frozenset(part.split()) for part in re.split(r"^\[.*\]$", _LISTS, flags=re.M)[1:])
NO_NAME = ROLES | LITTLE | NOBODY
# Little words inside a description, as in "I am a renter" and "both spouses"
AROUND = frozenset("i'm am is are was were aren't isn't don't ex non yr yrs both else".split())
# not "my": a mother may write "my divine is five"
BEFORE = re.compile(r"\b(?:an?|the|this|that|these|those|each|every|any|no|another|some|other)\s+$", re.I)
A_CODE = re.compile(r"(?=.*\d)[A-Z]{1,3}(?:[.-][A-Z0-9]{1,4})+")  # "PR.PS-02", a paragraph of a standard
# "Baby" is a first name in Kerala, but not in "the baby" or "my baby"
A_BABY = re.compile(r"\b(?:an?|the|this|that|every|each|new|newborn|my|your|his|her|our|their) baby(?:['’]s)?", re.I)

# People who say what they are called, mostly in small letters, which the model often misses
A_WORD = r"[^\W\d_]+(?:['’.-][^\W\d_]+)*"
WORDS = rf"({A_WORD}(?: {A_WORD}){{0,2}})"
SAID = [
    re.compile(p, re.I)
    for p in (
        rf"\b(?:my|his|her) (?:full |first |last )?name(?: is|['’]s) {WORDS}",
        rf"\b(?:mer[aie]|[iu]s?n?k[aie]) (?:poora |pura )?naam {WORDS} (?:hai|h|tha)\b",
        rf"\bmain {WORDS} (?:bol|baat kar) rah[ai]\b",
        rf"(?:^|[,.;:!?]\s)\s*{WORDS} ke naam\b",
        rf"(?:^|[,.;:!?]\s)\s*{WORDS} k[aie] (?:pan|aadhaa?r|number|phone|mobile|account|upi|email)\b",
    )
]
NOT_A_NAME = NO_NAME | set("kya kaun kis galat sahi nahi nahin bhi toh to abhi yahan wahan pe par mein me aur".split())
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


def _bare(words: str) -> list[str]:
    return [w for part in SPLIT.split(words.casefold()) if (w := re.sub(r"['’](?:s|re|ll|ve|d|m)?$", "", part))]


def is_nobody(text: str) -> bool:
    """Whether this has only words that nobody is called, or that mean people in general."""
    words = _bare(text)
    return bool(words) and all(w in NO_NAME for w in words)


def is_description(text: str, start: int, end: int) -> bool:
    """Whether the model took a description for a name: "senior leadership", "my neighbor", "children under 6".

    Unlike in `is_nobody`, words count that few people are called, because of what is around them: they are in small
    letters, but for the first of several, and there are several or "a" or "the" stands before the one. A word alone is
    left to the model: "young called me" may be about somebody."""
    found = text[start:end]
    if A_CODE.fullmatch(found):
        return True
    words = [re.sub(r"'s?$", "", w) for w in re.split(r"[\s\u2010-\u2015]+", found.replace("’", "'"))]
    words = [w for part in words for w in ([part] if part.casefold() in AROUND else SPLIT.split(part)) if w]

    def ordinary(w: str, first: bool) -> bool:
        low = w.casefold()
        if w.isdigit() or low in NO_NAME or low in AROUND:
            return True
        return (w.islower() or (first and w[1:].islower())) and (low in RARELY or low in LESS_COMMON)

    several = len(words) > 1
    if not words or not all(ordinary(w, several and n == 0) for n, w in enumerate(words)):
        return False
    return several or bool(BEFORE.search(text[max(0, start - 12) : start]))


def introduced(text: str) -> list[tuple[int, int]]:
    """Names by the words around them: "my name is lucky bisht", "mera naam ... hai", "... ke naam se"."""
    out = []
    for m in (m for pattern in SAID for m in pattern.finditer(text)):
        end = m.start(1)
        for w in re.finditer(r"\S+", m[1]):
            if w[0].casefold() in NOT_A_NAME or (m[1][0].isupper() and w[0].islower()):
                break
            end = m.start(1) + w.end()
        if end > m.start(1):
            out.append((m.start(1), end))
    return out


class NameFinder:
    def __init__(self, model: Any = None) -> None:
        if model is None:
            from gliner import GLiNER  # type: ignore[import-not-found,unused-ignore]

            model = GLiNER.from_pretrained(MODEL, revision=REVISION)
        self._model = model
        self._seen: OrderedDict[bytes, list[tuple[int, int]]] = OrderedDict()  # hashes and positions, never text

    def __call__(self, text: str) -> list[tuple[int, int]]:
        if not re.search(r"[^\W\d_]{2}", text):
            return []
        found = {(at + a, at + b) for at, piece in windows(text) for a, b in self._in_piece(piece)}
        babies = [m.span() for m in A_BABY.finditer(text)]
        return sorted({*introduced(text), *((a, b) for a, b in found if not any(x <= a and b <= y for x, y in babies))})

    def _in_piece(self, piece: str) -> list[tuple[int, int]]:
        """Remembered by piece: an app's prompt always begins the same way, and an agent repeats its history."""
        key = hashlib.sha256(piece.encode("utf-8", "surrogatepass")).digest()
        if key in self._seen:
            self._seen.move_to_end(key)
            return self._seen[key]
        found = self._model.predict_entities(piece, ["person"], threshold=THRESHOLD)
        places = [(e["start"], e["end"]) for e in found]
        spans = [(a, b) for a, b in places if not is_nobody(piece[a:b]) and not is_description(piece, a, b)]
        self._seen[key] = spans
        if len(self._seen) > REMEMBERED:
            self._seen.popitem(last=False)
        return spans
