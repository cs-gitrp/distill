"""Finds people's names with GLiNER, the model that won the comparison in `tools/spikes/name_models.py`.

Needs `gliner==0.2.31 tiktoken protobuf` and torch, which nothing else in this package does. They are large, so only the
jobs that scrub install them.
"""

from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from itertools import pairwise
from typing import Any

from distill_learning.word_lists import (
    A_NAME_WORD,
    ALSO_ROLES,
    ALSO_WORDS,
    AROUND,
    AS_A_WORD,
    CALLED,
    HARDLY,
    HINDI_LITTLE,
    LESS_COMMON,
    LITTLE,
    NO_FAMILY,
    NO_NAME,
    NO_ROLE,
    NOBODY,
    PEOPLE,
    RARELY,
    ROLE_HARDLY,
    ROLE_OR_NOBODY,
    ROLES,
    builds,
    in_hindi,
    is_hindi,
    is_little_hindi,
    is_mostly_name,
    is_prefixed,
    of_nature,
    too,
)
from distill_learning.word_or_name import SMALL, Around, with_care

MODEL = "urchade/gliner_multi_pii-v1"
REVISION = "1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d"  # it reads raw text: a changed one must not come in by itself
THRESHOLD = 0.5
HALF = 0.05  # from here on it half sees somebody: not enough to hide, and maybe enough for a doubt
WINDOW, OVERLAP = 600, 100  # characters; the model reads a limited number of words at once
REMEMBERED = 20_000  # pieces
# not "my": a mother may write "my divine is five"
BEFORE = re.compile(r"\b(?:an?|the|this|that|these|those|each|every|any|no|another|some|other)\s+$", re.I)
NO_VOWEL = re.compile("[B-DF-HJ-NP-TV-XZ]{3,}s?")  # "PDP"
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
    )
]
HAS_A_NAME = [  # so can a thing: "policy ka number"
    re.compile(p, re.I)
    for p in (
        rf"(?:^|[,.;:!?]\s)\s*{WORDS} ke naam\b",
        rf"(?:^|[,.;:!?]\s)\s*{WORDS} k[aie] (?:pan|aadhaa?r|number|phone|mobile|account|upi|email)\b",
    )
]
THINGS = NO_NAME | HARDLY | ROLE_HARDLY
NOT_A_NAME = ROLES | ALSO_ROLES | LITTLE
NOT_A_NAME |= set("kya kaun kis galat sahi nahi nahin bhi toh to abhi yahan wahan pe par mein me aur".split())
# Two words in small letters, where a name often begins
TWO_SMALL = re.compile(
    r"(?:^|[.,;:!?\n] ?|\b(?i:of|for|by|with|from|to|is|and|about|against|ask|tell|call|hi|hello|hey|dear|mrs?|ms|miss"
    r"|dr|friend|brother|sister|son|daughter|wife|husband|mother|father|mom|mum|dad|cousin|uncle|aunt|neighbou?r|colleague"
    r"|flatmate|roommate|tenant|landlord|patient|customer|client|guest|member|named?|called|naam|main|mein"
    r"|beti|beta|bete|bhai|behen|didi|im|i['’]m|am|did|does|has) )"
    r"([a-z]{3,}) ([a-z]{3,})(?![\w@/'’-])"
)
BEGINS = re.compile(r"(?:^|[.!?:|>\n•*\"“(\[])\s*$")  # a sentence
FIRST_NAME = re.compile(r"(?<![\w'’-])([A-Z][a-z]{2,}) \Z")
DOES = re.compile(r"(?:['’]s| (?:is|was|has|had|says|said|asks|asked|wants|told|called|signed|sent|lives|works)\b)")
ONE_OF = re.compile(r"\b(?:(an?|each|every|any|no|another|per)|the|this|that)\s+$", re.I)
GOES_ON = re.compile(
    r"\s*(?:$|[.,;:!?)\n]|['’]s\b)|\s+(?:is|are|was|were|has|have|had|of|in|on|at|to|for|and|or|by|as|from|with|who|that|shall"
    r"|will|must|may|can|could|should|would|does|did)\b"
)
INITIAL = re.compile(r"\b[A-Z]\.")
TITLED = re.compile(r"\b(?:mrs?|ms|miss|mx|dr|prof|shri|shree|smt|kumari)\.?\s+$", re.I)
SHORT = re.compile("['’](?:s|re|ll|ve|d|m)?$")  # "you're"
CUT = re.compile(r"(?<=[a-z])(?:-\s+|\xad\s*)(?=[a-z])")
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
    return [w for part in SPLIT.split(words.casefold()) if (w := SHORT.sub("", part))]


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
    if (
        A_CODE.fullmatch(found) or NO_VOWEL.fullmatch(found) or (found[:1].isdigit() and not re.search("[A-Z]", found))
    ):  # "3 young tenants"
        return True
    words = re.split(r"[\s\u2010-\u2015]+", found.replace("’", "'"))
    words = [w if w.casefold() in AROUND else SHORT.sub("", w) for w in words]
    words = [w for part in words for w in ([part] if part.casefold() in AROUND else SPLIT.split(part)) if w]

    def ordinary(w: str, first: bool) -> bool:
        low = w.casefold()
        if w.isdigit() or low in NO_NAME or low in AROUND:
            return True
        return (w.islower() or (first and w[1:].islower())) and (
            low in RARELY or low in LESS_COMMON or low in ROLE_HARDLY or low in ALSO_ROLES or is_prefixed(low)
        )

    several = len(words) > 1
    if not words or not all(ordinary(w, several and n == 0) for n, w in enumerate(words)):
        return False
    return several or bool(BEFORE.search(text[max(0, start - 12) : start]))


def is_role(text: str, start: int, end: int) -> bool:
    """ "the Fire Warden", "a mason": a word for people behind "a" or "the". If somebody is called that too, only if it
    is one word behind "a", or a sentence goes on as it does behind a noun: "the Mason lease" may be about somebody."""
    words = [w.casefold() for w in A_NAME_WORD.findall(text[start:end])]
    if not words or not (one := ONE_OF.search(text[max(0, start - 12) : start])):
        return False
    if not all(w in NO_NAME or too(w) or w in LESS_COMMON for w in words) or words[-1] not in ROLE_OR_NOBODY:
        return False
    return words[-1] in NO_NAME or (len(words) == 1 and bool(one[1])) or bool(GOES_ON.match(text, end))


def is_group(found: str) -> bool:
    """ "IRS agents", "staff with cybersecurity duties": the one word that isn't on a list is no name either."""
    words = found.split()
    if len(words) < 2 or words[-1].casefold() not in NO_NAME:
        return False
    if words[-1].endswith("s") and all(w.isupper() and len(w) < 7 for w in words[:-1]) and not words[-1].isupper():
        return True
    return len(words) > 2 and found.islower() and words[0] in NO_NAME and words[-1] not in PEOPLE


def is_title(found: str) -> bool:
    """ "Senior Tenant Officer", "Night Team": words on the lists, the last of them for what somebody is or one hardly
    anybody is called, and no first name before it. In "Branch Operations Manager" there may be one, because nobody is
    called what stands right before the last word."""
    *words, last = [w.casefold() for w in A_NAME_WORD.findall(found)] or [""]
    if not words or last in LITTLE or not (last in NO_NAME or last in ROLE_HARDLY or last in HARDLY):
        return False
    if not all(w in NO_NAME or too(w) or w in LESS_COMMON for w in words):
        return False
    return words[-1] in NO_ROLE - LITTLE or not any(w in CALLED or w in ALSO_WORDS or of_nature(w) for w in words)


def narrowed(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """What of a finding can be a name. Of "kamal ka phool" (lotus flower) that is not "ka", and the words around it
    decide about the others (`scrub.py`)."""
    if text.endswith("(s)", start, end):  # "qualifying person(s)"
        end -= 3
    while start and text[start - 1].isalpha() and text[start].isalpha():  # the model saw "usiness Leader"
        start -= 1
    whole = CUT.sub("", text[start:end])  # "a qualify-⏎ing person" in a document
    if len(whole) < end - start and (is_nobody(whole) or is_description(whole, 0, len(whole))):
        return []
    if TITLED.search(text[max(0, start - 12) : start]) or INITIAL.search(text[start:end]):  # "Mr Seller", "A. Seller"
        return [(start, end)]
    if text[start:end].casefold() in NO_ROLE and Around(text).clearly(start, end):
        return [(start, end)]  # "my nephew Marvellous": some are called what we know nobody to be called
    if is_nobody(text[start:end]) or is_description(text, start, end) or is_role(text, start, end):
        return []
    if is_group(text[start:end]) or is_title(text[start:end]):
        return []
    words = [(m.start(), m.end(), m[0].casefold()) for m in A_NAME_WORD.finditer(text, start, end)]
    last = words[-1][0] if words else 0  # "tenant hope", but "Julia Child"
    names = [(a, b) for a, b, w in words if w not in NO_NAME and (w not in ALSO_ROLES or a == last)]
    # A Hindi word with a capital beside a name belongs to it: "Raj Kumari"
    capitals = len(names) == len(words) > 1 and all(text[a:b].istitle() for a, b in names)
    if words and in_hindi(text, start, end):
        # Only the words sentences are built with. That something is another Hindi word is no reason to leave it: a list
        # made without half of the Indians we know of let 0.6% of that half through (ADR-0015)
        after = {a: then for (a, _, _), (_, _, then) in pairwise(words)}
        after[words[-1][0]] = then[0].casefold() if (then := A_NAME_WORD.match(text, end + 1)) else ""
        names = [(a, b) for a, b in names if not is_little_hindi(text[a:b].casefold(), after[a])]
    full = len(names) > 1 and not any(w in HINDI_LITTLE or builds(w) for _, _, w in words)  # not "kamal ka phool"
    if full or (names and capitals):
        return [(start, end)]
    if len(names) < len(words) and all(too(text[a:b].casefold()) for a, b in names):
        around, before = Around(text), {a: one for (_, _, one), (a, _, _) in pairwise(words)}

        def is_left(a: int, b: int) -> bool:
            """Not "two or more persons", "families with young children"."""
            low = text[a:b]
            called = not low.islower() or low in CALLED or of_nature(low)
            return not around.is_word(a, b) and (called or (before.get(a) in PEOPLE and low not in NO_FAMILY))

        return [place for place in names if is_left(*place)]
    return [(start, end)]


def asked_again(text: str) -> tuple[str, list[tuple[int, int]]]:
    """The model often misses people whose names are typed in small letters. This gives the text with capitals on words
    that may be one, and where they are: what is more a name than a word, "is blessing in today", "card mein suman ka
    naam", and an English word before one that isn't, "the claim of gold banda". Not the first in a text that takes care
    of its capitals, such as a document."""
    around = Around(text)
    places = [
        m.span()
        for m in ([] if with_care(text) else SMALL.finditer(text))
        if (m[0] in CALLED or is_mostly_name(m[0]))
        and (is_mostly_name(m[0]) if in_hindi(text, *m.span()) else m[0] in CALLED)
        and around.is_person(*m.span())
    ]
    for m in TWO_SMALL.finditer(text):
        one, two = m[1], m[2]
        word = one in AS_A_WORD or one in CALLED or of_nature(one)
        if not word or two in AS_A_WORD or two in LESS_COMMON or two in NO_NAME or two in NO_FAMILY:
            continue
        if not (is_hindi(two) and in_hindi(text, m.start(1), m.end(2))):  # "sona girvi", gold as a security
            places.append((m.start(1), m.end(2)))
    letters = list(text)
    for a, b in places:
        for m in A_NAME_WORD.finditer(text, a, b):
            letters[m.start()] = text[m.start()].upper()
    return "".join(letters), places


def with_first_name(text: str, start: int, end: int) -> int:
    """Where a name begins of which the model saw only the last word: "Praise Joseph is my neighbour"."""
    if m := FIRST_NAME.search(text[max(0, start - 30) : start]):
        begins = BEGINS.search(text[: start - len(m[0])][-9:])
        known = m[1].lower() in AS_A_WORD and not (begins and m[1].lower() in NOBODY)  # not "Yesterday Joseph called"
        if known and (not begins or DOES.match(text, end)):  # nor "Call Joseph"
            return start - len(m[0])
    return start


def introduced(text: str) -> list[tuple[int, int]]:
    """Names by the words around them: "my name is lucky bisht", "mera naam ... hai", "... ke naam se"."""
    out = []
    found = [(m, NO_NAME) for pattern in SAID for m in pattern.finditer(text)]
    for m, nobody in found + [(m, THINGS) for pattern in HAS_A_NAME for m in pattern.finditer(text)]:
        end = m.start(1)
        said = list(re.finditer(r"\S+", m[1]))
        for w, then in zip(said, [*said[1:], None], strict=True):
            if w[0].casefold() in NOT_A_NAME or (m[1][0].isupper() and w[0].islower()):
                break
            if w[0].casefold() in nobody and not w[0].istitle():  # "wrong", but "evidence makoni"
                if not then or (low := then[0].casefold()) in nobody or too(low) or low in LESS_COMMON:
                    break
            end = m.start(1) + w.end()
        if end > m.start(1):
            out.append((m.start(1), end))
    return out


Seen = tuple[int, int, float]  # from where to where, and how sure the model is that this is somebody


class NameFinder:
    def __init__(self, model: Any = None) -> None:
        if model is None:
            from gliner import GLiNER  # type: ignore[import-not-found,unused-ignore]

            model = GLiNER.from_pretrained(MODEL, revision=REVISION)
        self._model = model
        self._seen: OrderedDict[bytes, list[Seen]] = OrderedDict()  # hashes and positions, never text

    def __call__(self, text: str) -> list[tuple[int, int]]:
        if not re.search(r"[^\W\d_]{2}", text):
            return []
        found = self._ask(text)
        again, places = asked_again(text)
        if places:
            found |= {(a, b) for a, b in self._ask(again) if any(a <= x and y <= b for x, y in places)}
            # of "victor" and "victor uzoma" only the second, or the family name is forgotten
            found = {(a, b) for a, b in found if not any(x <= a and b <= y and (x, y) != (a, b) for x, y in found)}
        found = {(with_first_name(text, a, b) if " " not in text[a:b] else a, b) for a, b in found}
        babies = [m.span() for m in A_BABY.finditer(text)]
        return sorted({*introduced(text), *((a, b) for a, b in found if not any(x <= a and b <= y for x, y in babies))})

    def seen(self, text: str) -> list[Seen]:
        """Everything the model sees somebody in, sure or not, with how sure it is. It isn't asked again for this: the
        answers are those from looking for names."""
        again, places = asked_again(text)
        found = self._answers(text)
        if places:
            found += [s for s in self._answers(again) if any(s[0] <= x and y <= s[1] for x, y in places)]
        best = dict[tuple[int, int], float]()
        for a, b, how in found:
            best[a, b] = max(how, best.get((a, b), 0.0))
        return sorted((a, b, how) for (a, b), how in best.items())

    def _ask(self, text: str) -> set[tuple[int, int]]:
        return {(a, b) for a, b, how in self._answers(text) if how >= THRESHOLD}

    def _answers(self, text: str) -> list[Seen]:
        if not re.search(r"[^\W\d_]{2}", text):
            return []
        return [(at + a, at + b, how) for at, piece in windows(text) for a, b, how in self._in_piece(piece)]

    def _in_piece(self, piece: str) -> list[Seen]:
        """Remembered by piece: an app's prompt always begins the same way, and an agent repeats its history."""
        key = hashlib.sha256(piece.encode("utf-8", "surrogatepass")).digest()
        if key in self._seen:
            self._seen.move_to_end(key)
            return self._seen[key]
        found = self._model.predict_entities(piece, ["person"], threshold=HALF)
        places = [(e["start"], e["end"], float(e.get("score", 1.0))) for e in found]
        spans = [(x, y, how) for a, b, how in places for x, y in narrowed(piece, a, b)]
        self._seen[key] = spans
        if len(self._seen) > REMEMBERED:
            self._seen.popitem(last=False)
        return spans
