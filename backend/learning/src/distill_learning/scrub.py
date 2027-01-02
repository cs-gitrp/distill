"""Take the personal details out of one request and its reply, before anything is stored.

Two copies come out: one with tags for people to look at, one with natural stand-ins for training. If anything is
unclear (an unknown shape, a name finder that fails, a detail still there at the end) nothing is kept.
"""

from __future__ import annotations

import json
import logging
import re
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterable, Iterator
from itertools import pairwise
from typing import Any

from distill_core.store import Scrubbed

from distill_learning.doubts import TAG, Doubt, Doubts
from distill_learning.exchange import Unreadable, mended, read_reply, read_request
from distill_learning.names import introduced, is_nobody
from distill_learning.pii_rules import MONTHS, UNLOCKS, Span, find, mentioned, ordinary, rare, without_overlaps
from distill_learning.stand_ins import JOINED_ON, TITLES, Known, StandIns, plain, split_name
from distill_learning.word_lists import (
    ALSO_ROLES,
    ALSO_WORDS,
    CALLED,
    LESS_COMMON,
    LITTLE,
    NO_NAME,
    ROLES,
    of_nature,
    too,
)
from distill_learning.word_or_name import Around, is_term, spoken_of

log = logging.getLogger(__name__)
Names = Callable[[str], list[tuple[int, int]]]
Visit = Callable[[str, str | None], str]

REMEMBERED = 1000  # runs, and 50 names for each on average

# Fields of a tool call or tool result that say what they hold. Capitals, "_" and "-" make no difference.
FIELDS = [
    (
        "PERSON",
        re.compile(
            r"(?:full|first|last|middle|given|family|sur|customer|patient|tenant|landlord|owner|holder|accountholder"
            r"|cardholder|fathers?|mothers?|spouse|nominee|applicant|guardian|beneficiary|borrower|passenger|guest|contact"
            r"|employee|student|member|client|buyer|seller|driver|doctor|recipient|sender|payee|payer|lessor|lessee"
            r"|maiden|preferred|attendee|candidate|signatory|witness)?name|nominee"
        ),
    ),
    ("ADDRESS", re.compile(r".*addr(?:ess(?:es)?)?(?:line|street)?\d{0,2}|street(?:name)?|(?:house|flat)n(?:o|umber)")),
    ("BIRTH_DATE", re.compile(r".*(?:dob|dateofbirth|birthdate|birthday)")),
]
# The whole field name has to fit, so "max_tokens", "next_page_token", "sort_key" and "pin_code" (a postcode) stay
SECRET_FIELD = re.compile(
    r"(?:.*(?:password|passwd|passphrase|passcode|passkey|pwd|secret|credential"
    r"|(?:api|access|auth|secret|private|signing|encryption)key(?:id)?)"
    r"|(?:.*(?:user|db|smtp|mail|login|admin|root|wifi))?pass|pw|creds?|bearer|jwt|(?:set)?cookie|session(?:id|key)"
    r"|(?:.*(?:access|auth|authentication|authorization|api|refresh|bearer|session|security|login|bot|id|csrf|user"
    r"|device))?token"
    r"|(?:basic|http|proxy|digest)?auth|(?:proxy)?authorization"
    r"|.*(?:openai|anthropic|gemini|google|groq|mistral|cohere|openrouter|deepseek|huggingface|hf|aws|azure|gcp|github"
    r"|gitlab|slack|twilio|sendgrid|mailgun|stripe|razorpay|paypal|maps|firebase|supabase|cloudflare"
    r"|ssh|gpg|pgp|rsa|master|root|admin|app|webhook|consumer|license|activation)(?:key|token)"
    r"|.*otp(?:code|number)?|.*(?:cvv2?|cvc2?|cvn)(?:code|number)?"
    r"|(?:atm|upi|card|debit|credit|user|login|[mtx]|security|account|new|old|current|confirm|sim|transaction)?pin(?:number|no)?"
    r"|(?:seed|recovery|secret)phrase|mnemonic(?:phrase)?|security(?:question)?answer"
    r"|(?:.*(?:verification|verify|security|login|auth|authentication|authorization|access|onetime|sms|2fa|mfa|totp|activation|backup"
    r"|recovery|reset))code)"
    r"(?:confirm(?:ation)?|again|repeat|verify|hash|hint|value|field|input|textbox|box)*s?\d{0,2}"
)
# Fields that say nothing themselves: what they hold is told by the label beside them or the field around them
VAGUE = re.compile(
    r"(?:(?:document|doc|id|identity|proof|kyc)(?:value|number|num|no|id)?|value|number|no|code"
    r"|(?:home|work|office|main|primary|secondary|alternate|other|local|national|international|subscriber|formatted|raw)"
    r"(?:number|no)?)"
)
WIDE = {"text", "input", "content", "data", "answer"}  # so do these, but only a label that says "secret" counts
LONG = 80  # a longer label or answer is writing about something, like a page with the title "Password"
LABEL = re.compile(
    r"(?:document|doc|id|identity|proof|kyc|input)?type|name|key|field|label|id|param(?:eter)?|selector|element"
    r"|title|question|prompt"
)
NOT_POSTAL = re.compile(r"[^\s,]*[.:@][^\s,]*|0x[\da-f]+", re.I)  # an email, IP or web address
SCHEMA = ("string", "integer", "number", "boolean", "array", "object")
# Set by the developer or the provider, never typed by a person
FIXED = {"role", "type", "model", "finish_reason", "id", "tool_call_id"}
PROTOCOL = {
    "choices",
    "message",
    "messages",
    "content",
    "delta",
    "tool_calls",
    "function",
    "arguments",
    "name",
    "tools",
}
SPEAKERS = {"user", "assistant", "system", "developer"}
KEY = "a field name"  # checked for numbers and emails, but not read as a sentence
SPACED = re.compile(r"[^\W_]+(?:[^\w\n]{1,2}[^\W_]+)*")  # "5010 0234-5678", but not numbers from two lines
WORD = re.compile(r"(?:[^\W_]|[\u0900-\u0963\u0966-\u097f])+")
NUMBERED = re.compile(r"(\D{3,}?)\d{1,4}")  # rohansharma99
LONGEST = 300  # letters and digits; anything longer, like a private key, is only looked for by its shape
SAID_AS_SECRET = re.compile(rf"(?:{UNLOCKS})\W{{0,3}}(?:(?:is|was|to|hai)\W{{1,3}})?$", re.I)
QUOTES = "\"'`“”‘’"

NEVER_ALONE = NO_NAME | TITLES | MONTHS | set("january february march april may june july august".split())
MAY = frozenset("april august june may".split())
# "the deposit is", but not "the sharma lease"
USED_AS_A_WORD = re.compile(
    r"\b(?i:a|an|the|each|every|any) ([a-z]{3,})"
    r"(?=[.,;:!?)]|\s*$| (?:is|are|was|has|of|in|on|to|for|and|or|by|as|at|from|with|shall|will|must|may|can|that)\b)",
    re.M,
)


class Scrubber:
    """Matches `distill_core.store.Scrubber`."""

    def __init__(self, names: Names, key: bytes) -> None:
        self._names = names
        self._key = key
        self._runs: OrderedDict[str, Known] = OrderedDict()

    def __call__(self, run: str, request: bytes, reply: bytes) -> tuple[Scrubbed, Scrubbed] | None:
        try:
            sides = read_request(request), read_reply(reply)
            return self._scrub(run, sides)
        except Unreadable as e:
            log.info("not kept: %s", e)
        except Exception as e:
            log.warning("not kept: the scrubber failed (%s)", type(e).__name__)  # the message could quote the text
        return None

    def find(self, text: str) -> list[Span]:
        """Everything that would be replaced in one piece of text."""
        return self.look([text])[text, None]

    def look(self, sides: Iterable[Any]) -> Found:
        """Everything that would be replaced in these texts or JSON values, which belong to one request."""
        return self.weigh(sides)[0]

    def weigh(self, sides: Iterable[Any]) -> tuple[Found, Doubts]:
        """Everything that would be replaced, and everything that isn't sure."""
        spans: Found = {}

        def look(text: str, field: str | None) -> str:
            if (text, field) not in spans:
                spans[text, field] = self._find(text, field)
            return text

        for side in sides:
            _walk(side, look)
        _find_again(spans, self._names)
        doubts = {key: found for key, hidden in spans.items() if (found := self._doubts(*key, hidden))}
        return spans, doubts

    def _doubts(self, text: str, field: str | None, hidden: list[Span]) -> list[Doubt]:
        return []

    def _scrub(self, run: str, sides: tuple[dict[str, Any], dict[str, Any]]) -> tuple[Scrubbed, Scrubbed] | None:
        spans, doubts = self.weigh(sides)
        people = sorted(v for _, k, v in _values(spans) if k == "PERSON")
        stand_ins = StandIns(self._key, run, people, self._known(run))
        out = []
        for side in sides:
            tags, unsure = set[str](), set[str]()

            def swap(
                make: Callable[[str, str], str], shown: bool, tags: set[str] = tags, unsure: set[str] = unsure
            ) -> Visit:
                def visit(text: str, field: str | None) -> str:
                    parts, at = [], 0
                    those, about = spans[text, field], doubts.get((text, field), [])
                    unsure.update(d.kind for d in about)
                    if shown and about:  # people don't read what may be somebody's either
                        maybe = [Span(d.start, d.end, TAG[d.kind]) for d in about if not d.hidden and d.kind in TAG]
                        those = without_overlaps([*those, *maybe])
                    for s in those:
                        parts += [text[at : s.start], make(s.kind, text[s.start : s.end])]
                        tags.add(s.kind)
                        at = s.end
                    return "".join([*parts, text[at:]])

                return visit

            display, train = _walk(side, swap(stand_ins.tag, True)), _walk(side, swap(stand_ins.value, False))
            texts = [json.dumps(mended(x), ensure_ascii=False) for x in (display, train)]
            out.append(Scrubbed(texts[0], texts[1], tuple(sorted(tags)), tuple(sorted(unsure))))

        originals = {
            plain(v)
            for _, kind, v in _values(spans)
            if kind not in ("PERSON", "ADDRESS", "BIRTH_DATE") and len(plain(v)) >= 8 and not v.isalpha()
        }
        begins: dict[str, list[str]] = {}
        for o in originals:
            begins.setdefault(o[:8], []).append(o)
        for copy in (plain(x) for side in out for x in (side.display, side.train)):
            if any(copy.startswith(o, i) for i in range(len(copy) - 7) for o in begins.get(copy[i : i + 8], ())):
                log.warning("not kept: a detail was still there after scrubbing")
                return None
        return out[0], out[1]

    def _known(self, run: str) -> Known:
        """What earlier requests of this run said about names. The runs longest unused are forgotten."""
        known = self._runs.setdefault(run, Known())
        self._runs.move_to_end(run)
        names = sum(map(len, self._runs.values()))
        while len(self._runs) > REMEMBERED or (len(self._runs) > 1 and names > 50 * REMEMBERED):
            names -= len(self._runs.popitem(last=False)[1])
        return known

    def _find(self, text: str, field: str | None) -> list[Span]:
        if known := _holds_here(field, text):
            return [Span(0, len(text), known)]
        if field == KEY:
            return find(text)
        # the field counts as the words before the text: {"account_number": "5010..."} reads "account number: 5010..."
        said = f"{re.sub(r'(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|[_-]+', ' ', field)}: " if field else ""
        found = [Span(max(s.start - len(said), 0), s.end - len(said), s.kind) for s in find(said + text)]
        names = [Span(a, b, "PERSON") for a, b in dict.fromkeys([*self._names(text), *spoken_of(text)])]
        whole = without_overlaps([*(s for s in found if s.end > 0), *names])
        # "Bhai rohan.gill@upi" can be one finding: without the address only "Bhai" is left, which is nobody
        as_found = set(names)
        return [s for s in whole if s.kind != "PERSON" or s in as_found or not is_nobody(text[s.start : s.end])]


Found = dict[tuple[str, str | None], list[Span]]  # by text and the field it stands in


def _values(spans: Found) -> set[tuple[str | None, str, str]]:
    """Field, kind and wording of everything found."""
    return {(field, s.kind, text[s.start : s.end]) for (text, field), found in spans.items() for s in found}


def _holds(field: str | None) -> str | None:
    """What a field holds, if its name alone says so."""
    name = re.sub(r"[\W_]", "", field or "").lower()
    if SECRET_FIELD.fullmatch(name):
        return "SECRET"
    return next((kind for kind, shape in FIELDS if shape.fullmatch(name)), None)


def _holds_here(field: str | None, text: str) -> str | None:
    """The same, unless the text shows that it is something else after all."""
    known = _holds(field)
    if not known or not text.strip() or text.strip().lower() in ("yes", "no", "true", "false", "none", "null"):
        return None
    if known == "ADDRESS" and NOT_POSTAL.fullmatch(text.strip()):
        return None
    if known == "SECRET" and re.search(r"tokens\W*$", field or "", re.I) and re.fullmatch(r"[\d.,]+", text):
        return None  # how many, not which
    is_a_field = re.fullmatch(rf"{UNLOCKS}|otp|pin", text, re.I)  # {"name": "password", "value": ...}
    return None if is_a_field or (known == "PERSON" and _holds(text)) else known


class _Wanted:
    """Details to look for, as letters and digits only."""

    def __init__(self, details: Collection[str]) -> None:
        self.details = frozenset(details)
        self.begins = {w[:12] for w in details}
        self.longest = max(map(len, details), default=0)


class _Flat:
    """A text as its words, to look details up in however they are spaced and capitalised."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.words = [(m.start(), m.end(), plain(m[0])) for m in WORD.finditer(text)]
        self.around = Around(text)

    def places(self, wanted: _Wanted) -> Iterator[tuple[int, int, str]]:
        """Every place of these, where it isn't a part of a longer word or number.

        The words are joined one by one and looked up, so the time doesn't grow with how many details are wanted.
        """
        for i, (start, _, _) in enumerate(self.words):
            joined = ""
            for j in range(i, len(self.words)):
                _, end, word = self.words[j]
                joined += word
                if joined in wanted.details:
                    yield start, end, joined
                if len(joined) >= wanted.longest or (len(joined) >= 12 and joined[:12] not in wanted.begins):
                    break


def _find_again(spans: Found, finder: Names) -> None:
    """What was recognised in one place is hidden everywhere, also where nothing next to it says what it is."""
    values = _values(spans)
    words = {w for text, _ in spans for w in USED_AS_A_WORD.findall(text)}
    said = {w.lower() for text, _ in spans for a, b in introduced(text) for w in WORD.findall(text[a:b])}
    flats = {text: _Flat(text) for text, _ in spans}
    clear = set[str]()  # words that somewhere speak of somebody clearly
    for (text, _), found in spans.items():
        for s in (s for s in found if s.kind == "PERSON"):
            places = [(m.start(), m.end()) for m in WORD.finditer(text, s.start, s.end)]
            clear.update(text[a:b].lower() for a, b in places if flats[text].around.is_person(a, b, surely=False))
    names, stands = _names_again(values, words, said, clear, flats.values(), finder)
    details = _details_again(values)
    kinds = {kind for text, field in spans for kind in mentioned(f"{field or ''}: {text}")}
    for (text, field), found in spans.items():
        flat = flats[text]
        whole = _holds(field) == "PERSON"
        people = sorted([*(s for s in found if s.kind == "PERSON" and (whole or stands(flat, s))), *names(flat)])
        joined: list[Span] = []
        for s in people:  # "Sharma" inside "ROHAN SHARMA" is not a second person
            if joined and s.start < joined[-1].end:
                joined[-1] = Span(joined[-1].start, max(s.end, joined[-1].end), "PERSON")
            else:
                joined.append(s)
        others = [s for s in found if s.kind != "PERSON"]
        spans[text, field] = without_overlaps([*others, *details(flat), *rare(text, kinds), *joined])


Again = Callable[[_Flat], list[Span]]


def _details_again(values: set[tuple[str | None, str, str]]) -> Again:
    """Numbers are recognised however they are spaced, a password or a short code only exactly as it was written.

    A password of letters only is hidden again where it can't be mistaken: if it has 8 letters or a capital inside, or
    else behind the word "password" or in quotes. Left out is what is too short or too common to mean the same thing
    elsewhere: a three-digit code, a year, a town, a word like "required".
    """
    wanted: dict[str, tuple[str, str | None]] = {}  # letters and digits -> kind, and the wording if that has to match
    short_words = set[str]()
    for _, kind, value in values:
        same = plain(value)
        if kind == "PERSON" or len(same) > LONGEST or re.fullmatch(r"(?:19|20)\d\d", value):
            continue
        if value.isalpha():
            if kind == "SECRET" and not ordinary(value):
                wanted[same] = kind, value
                if len(value) < 8 and (value.islower() or value.isupper() or value.istitle()):
                    short_words.add(value)
            continue
        if kind == "ADDRESS" and not re.search(r"\d", value) and len(value.split()) < 3:
            continue
        if len(same) >= (4 if kind == "SECRET" else 6):
            number = same.isdigit() and len(same) >= 6
            wanted[same] = kind, value if kind == "SECRET" and not number else None
        if kind == "PHONE" and len(same) > 10:
            wanted.setdefault(same[-10:], (kind, None))  # without the country code

    def fits(text: str, start: int, end: int, wording: str | None) -> bool:
        if wording is None:
            return SPACED.fullmatch(text, start, end) is not None
        written, before, after = text[start:end], text[max(0, start - 30) : start], text[end : end + 1]
        if written not in wording or written not in short_words:
            return written in wording
        return bool(SAID_AS_SECRET.search(before) or (before and after and before[-1] in QUOTES and after in QUOTES))

    lookup = _Wanted(wanted)

    def places(flat: _Flat) -> list[Span]:
        found = ((start, end, *wanted[same]) for start, end, same in flat.places(lookup))
        return [Span(start, end, kind) for start, end, kind, wording in found if fits(flat.text, start, end, wording)]

    return places


def _names_again(
    values: set[tuple[str | None, str, str]],
    words_here: set[str],
    introduced_as: set[str],
    clear: set[str],
    flats: Collection[_Flat],
    finder: Names,
) -> tuple[Again, Callable[[_Flat, Span], bool]]:
    """A name found once is hidden wherever it appears, in full or by one of its words.

    - In full ("Rohan Sharma") it is hidden in any capitals and spacing: ROHAN SHARMA, rohan_sharma, rohansharma99.
    - One word of it is hidden in any capitals too (Sharma, SHARMA, sharma), unless it is an ordinary word as well.
      What is written onto its end stays: "Sharmaji", "रोहनने".
    - Ordinary words are those of the lists in `names.py`, in English and Hindi, and any this request itself uses after
      "a" or "the". For them it counts what is known in this request. Somebody surely has that name if they were
      introduced by it, it was found with a family name, or the words around it clearly speak of somebody once.
    - Then the word is hidden wherever nothing says that it is only the word: with a capital, but at the start of a
      sentence only if no little word follows ("Mark said", not "Mark the page"), and in small letters where
      `word_or_name.py` doesn't see the word.
    - If the name model only saw it somewhere and nothing else speaks for a person ("hours of sunshine", "Talent helps
      at the start"), it is hidden where the words around it are clear, and with a capital inside a sentence.
    - A month ("May") is hidden only where it is clear. Titles and little words (Dr, van) are never hidden alone.
    - A tool's "name" field is as often the name of a file or a product. Unless the name model sees a person in it, its
      words count as ordinary ones, and those in small letters are left out.

    Gives what finds these names again, and what says whether a first finding stands.
    """
    full, alone = dict[str, set[tuple[str, ...]]](), set[str]()
    unsure_words = set[str]()
    people, surely, likely, only_if_clear = set[str](), set[str](), set[str](), set[str]()

    def careful(low: str) -> bool:
        return low in words_here or low in unsure_words or too(low) or low in NO_NAME

    for field, kind, value in values:
        if kind != "PERSON":
            continue
        bare = (split_name(w)[1] for w in re.split(r"[\s_]+", value))
        words = [w for w in bare if plain(w) and plain(w) not in TITLES]
        if len(words) > 1 and not is_nobody(value):
            parts = tuple(map(plain, words))
            full.setdefault("".join(parts), set()).add(parts)
        unsure = field is not None and _holds(field) == "PERSON" and not finder(value)
        lows = {w.lower() for w in words}
        if len(words) > 1 and value.islower() and words[0] not in CALLED and all(map(too, lows)):
            continue  # "roz subah": words, and no first name before them
        strangers = {w for w in lows if not (careful(w) or w in LESS_COMMON)}  # no words: "Moyo"
        first = {w.lower() for w, then in pairwise(words) if then.lower() in strangers}  # "Evidence Makoni"
        for w in {*words, *WORD.findall(" ".join(words))}:
            low = w.lower()
            if len(w) < 3 or (unsure and w.islower()) or (low in ALSO_ROLES and w != words[-1]):  # "Doctor Shah"
                continue
            named = low in introduced_as or (low in ALSO_WORDS and _two_names(words))
            named = named or (low in first if low in NO_NAME else bool(strangers - {low}))
            if low in NEVER_ALONE or low in NO_NAME:
                if (
                    unsure
                    or low in ROLES
                    or low in TITLES
                    or not (low in MAY or named or (low in clear and len(words) == 1))
                ):
                    continue
                if low in MAY:
                    only_if_clear.add(low)
            alone.add(plain(w))
            if unsure:
                unsure_words.add(low)
                continue
            people.add(low)
            if named or low in clear or not careful(low):
                surely.add(low)
            elif low in CALLED or of_nature(low):
                likely.add(low)
    # What this request itself has as a term somewhere ("Respect, Courage, Care") is one elsewhere too
    terms = {
        flat.text[a:b].lower()
        for flat in flats
        for a, b, same in flat.words
        if same in people and same not in surely and flat.text[a].isupper() and is_term(flat.text, a, b)
    }

    def is_name(flat: _Flat, start: int, end: int) -> bool:
        text, around = flat.text, flat.around
        word = text[start:end]
        low = word.lower()
        if low in only_if_clear:
            return around.is_person(start, end, surely=False)
        if not careful(low):
            return True
        if word.islower() or word.isupper():
            known = low in surely or low in likely
            return low in people and around.is_person(start, end, surely=known and word.islower())
        begins = re.search(r"(?:^|[.!?:|>\n•*\"“(\[]|\s[-–—])\s*$", text[max(0, start - 9) : start])
        follows = re.match(r"\s+([a-z]+)", text[end : end + 20])
        if low in surely or low in unsure_words:
            return not (begins and follows and follows[1] in LITTLE)
        if begins and follows and (low not in likely or follows[1] in LITTLE):
            return around.is_person(start, end, surely=False)
        return low not in terms

    def stands(flat: _Flat, found: Span) -> bool:
        """Whether a first finding is somebody, now that the whole request is known."""
        text = flat.text
        words = [(m.start(), m.end()) for m in WORD.finditer(text, found.start, found.end)]
        lows = [text[a:b].lower() for a, b in words]
        # Not `careful`: a name on no list stands where the model saw it, "a rohan" or not
        if not words or not all(w in unsure_words or too(w) or w in NO_NAME for w in lows):
            return True
        if len(words) > 1:
            small = text[found.start : found.end].islower()
            return not small or not any(flat.around.is_word(a, b) for a, b in words)
        # What the model saw counts, unless the words around say otherwise: "is shields on the list"
        a_word = lows[0] in unsure_words or lows[0] in terms or flat.around.is_word(*words[0])
        return is_name(flat, *words[0]) or not (a_word or is_term(text, *words[0]))

    def is_whole(text: str, joined: str) -> bool:
        one_word = WORD.fullmatch(text) and len(joined) >= 8  # "rohansharma" is nobody else, "joan" is not Jo An
        return bool(one_word) or tuple(map(plain, re.split(r"[\s_.,-]{1,3}", text))) in full.get(joined, ())

    wanted = _Wanted(full.keys() | alone)

    def places(flat: _Flat) -> list[Span]:
        text, found = flat.text, list[Span]()
        for start, end, same in flat.places(wanted):
            if (same in full and is_whole(text[start:end], same)) or (same in alone and is_name(flat, start, end)):
                found.append(Span(start, end, "PERSON"))
        for start, end, _ in flat.words:
            tail = JOINED_ON.fullmatch(text, start, end) or NUMBERED.fullmatch(text, start, end)
            if tail and (same := plain(tail[1])) in wanted.details:
                stop = tail.end(1)
                if (same in full and is_whole(tail[1], same)) or (same in alone and is_name(flat, start, stop)):
                    found.append(Span(start, stop, "PERSON"))
        return found

    return places, stands


def _two_names(words: list[str]) -> bool:
    """ "Mark Rose", but not "Bright Star": both are first names."""
    return len(words) > 1 and all(w.lower() in CALLED for w in words)


def _labelled(node: dict[str, Any], key: str) -> str | None:
    """What the fields beside this one say it is: {"name": "password", "value": ...}, {"id_type": "PAN", "id": ...}."""
    if key.lower() in WIDE and len(str(node[key])) > LONG:
        return None
    beside = ((_letters(k), v) for k, v in node.items() if k != key and isinstance(v, str) and len(v) <= LONG)
    labels = [v for k, v in beside if LABEL.fullmatch(k)]
    if secret := next((v for v in labels if _holds(v) == "SECRET"), None):
        return secret
    if key.lower() in WIDE or not labels:
        return None
    return next((v for v in labels if _holds(v)), " ".join(labels))


def _letters(field: str) -> str:
    return re.sub(r"[\W_]", "", field).lower()


def _headings(node: dict[str, Any]) -> list[str]:
    """The column names of a table given beside its rows, as databases answer: {"columns": [...], "rows": [[...]]}."""
    for k in ("columns", "headers", "header", "fields", "cols"):
        if isinstance(heads := node.get(k), list):
            return [str(h.get("name", "") if isinstance(h, dict) else h) for h in heads]
    return []


def _row(row: list[Any], visit: Visit, field: str | None, heads: list[str]) -> list[Any]:
    """The cells of a table row, each read under the name of its column, or a plain list, with no names."""
    fields = [h if h != v else field for h, v in zip(heads, row, strict=False)]
    fields += [field] * (len(row) - len(fields))
    if len(row) == 2 and isinstance(row[0], str) and _holds(row[0]) == "SECRET":  # ["Cookie", "sid=1"]
        fields[1] = row[0]
    return [_walk(v, visit, f, False) for v, f in zip(row, fields, strict=True)]


def _walk(
    node: Any, visit: Visit, field: str | None = None, envelope: bool = True, heads: list[str] | None = None
) -> Any:
    """Rebuild a JSON value with every piece of text passed through `visit`.

    `envelope` is the chat format itself, where some fields are fixed words; inside tool arguments nothing is. There,
    everything inside a field that says what it holds is taken for that: {"address": {"line1": ...}}.
    """
    if isinstance(node, dict):
        fixed = set[str]()
        if envelope:
            fixed = FIXED if node.get("role") in SPEAKERS else FIXED | {"name"}  # elsewhere it's the name of a tool
        described = node.get("type")  # {"password": {"type": "string"}} describes a field and holds nothing
        is_schema = any(
            t in SCHEMA for t in (described if isinstance(described, list) else [described]) if t is not None
        )
        around = None if envelope or (is_schema and "value" not in node) else _holds(field)
        heads = None if envelope else _headings(node)

        def named(k: str) -> str | None:
            if is_schema and k == "type":
                return k
            if around == "SECRET" or (around and not _holds(k)):
                return field
            vague = VAGUE.fullmatch(_letters(k))
            if envelope or not (vague or k.lower() in WIDE):
                return k
            return _labelled(node, k) or ((field or k) if vague else k)

        return {
            k if k in FIXED or (envelope and k in PROTOCOL) else visit(k, KEY): (
                v if k in fixed and isinstance(v, str | None) else _walk(v, visit, named(k), envelope, heads)
            )
            for k, v in node.items()
        }
    if isinstance(node, list):
        rows = not envelope and node and all(isinstance(row, list) for row in node)
        if rows and not heads and len(node) > 1 and all(isinstance(h, str) for h in node[0]):
            heads = node[0]  # the first row names the columns
        if rows and heads:
            return [_row(row, visit, field, heads) for row in node]
        return [_walk(v, visit, field, True) for v in node] if envelope else _row(node, visit, field, [])
    if isinstance(node, str):
        inside = None if _holds(field) == "SECRET" else _json_inside(node)
        if inside is None:
            return visit(node, field)
        return json.dumps(_walk(inside, visit, field, envelope=False), ensure_ascii=False)
    if isinstance(node, int | float) and not isinstance(node, bool) and (_holds(field) or abs(node) >= 10**5):
        text = str(int(node) if isinstance(node, float) and node.is_integer() else node)
        new = visit(text, field)
        return node if new == text else type(node)(new) if new.lstrip("-").isdigit() else new
    return node


def _json_inside(text: str) -> Any:
    """Tool arguments and results are JSON written as text, where escapes can hide a name."""
    if not text.lstrip("\ufeff \t\r\n").startswith(("{", "[")):
        return None
    try:
        return mended(json.loads(text.lstrip("\ufeff")))
    except (ValueError, RecursionError):
        return None
