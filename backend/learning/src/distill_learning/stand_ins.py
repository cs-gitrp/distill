"""What a personal detail is replaced with.

Training text gets a stand-in of the same shape that reads naturally. Where a kind of number has a rule every real one
follows, the stand-in breaks it, so it can't be anyone's. Bank accounts, voter ids, the numbers called ID_NUMBER and
other countries' licences and passports have no such rule that we know of: there it is only made up. The same detail
gets the same stand-in throughout a run, worked out from a secret key, so no list of originals is ever kept.
"""

from __future__ import annotations

import hashlib
import hmac
import random
import re
from collections import Counter
from collections.abc import Iterable

from distill_learning.pii_rules import COUNTRY, SAME, iban_check, luhn

GIVEN = (
    "Aarav Aditi Akash Amrita Anil Bhavna Chetan Deepa Ekta Faisal Gauri Hemant Isha Jatin Kabir Kiran Lata Madhav "
    "Mahesh Naina Neeraj Omkar Pallavi Parth Rekha Ritu Sachin Sameer Tanvi Uday Varun Vidya Waseem Yamini Zubin"
).split()
FAMILY = (
    "Agarwal Bhatt Chopra Dalal Desai Gandhi Goswami Hegde Jain Kamath Kapoor Lobo Mahajan Malik Mishra Naidu Oberoi "
    "Pandey Parekh Qureshi Rathod Saxena Shetty Sinha Thakur Tiwari Trivedi Vaidya Walia Zaveri"
).split()
GIVEN_HI = "आकाश अदिति अनिल अमृता गौरी चेतन जतिन दीपा नीरज पल्लवी महेश रेखा वरुण विद्या सचिन हेमंत".split()
FAMILY_HI = "अग्रवाल कपूर गांधी गोस्वामी चोपड़ा जैन ठाकुर तिवारी त्रिवेदी देसाई पांडे भट्ट महाजन मिश्रा सक्सेना सिन्हा".split()

NAGARI = re.compile(r"[\u0900-\u0963\u0966-\u097f]")  # without the marks that end a sentence
# Said with a name and not part of it, so they stay as they are
TITLES = frozenset(
    "mr mrs ms miss mx dr prof professor doctor sir madam shri shree sri smt kumari ji saab sahab sahib bhai didi "
    "श्री श्रीमती डॉ जी".split()
)
# Written onto the end of a name, which stays recognisable: "Sharmaji", "Ashaben", "रोहनने"
JOINED_ON = re.compile(r"(.{3,}?)(ji|jee|saab|sahab|bhai|ben|garu|जी|ने|को|का|की|के|से|में|पर)", re.I)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# Never replaced with something that looks usable
GONE = {"SECRET": "[removed]", "ADDRESS": "[address]", "BIRTH_DATE": "[date of birth]"}

LENGTH = {
    "PHONE": 7, "AADHAAR": 12, "CARD": 13, "PAN": 10, "GSTIN": 15, "IFSC": 11, "VEHICLE": 7, "PASSPORT": 8, "SSN": 9,
    "IBAN": 15, "VOTER_ID": 10, "DRIVING_LICENCE": 5, "ID_NUMBER": 6,
}  # fmt: skip


def plain(value: str) -> str:
    """Letters and digits only, so that "98765 43210" and "9876543210" are the same detail."""
    return "".join(c for c in value.translate(SAME).lower() if c.isalnum() or NAGARI.match(c))


def split_name(word: str) -> tuple[str, str, str]:
    """A word of a name, and what stands around it: ("(", "Rohan", "'s,")."""
    whole = re.fullmatch(r"([^\w\u0900-\u097f]*)(.*?)((?:['’]s)?[^\w\u0900-\u0963\u0966-\u097f]*)", word, re.S)
    return (whole[1], whole[2], whole[3]) if whole else ("", word, "")


def name_words(name: str) -> list[str]:
    """The words of a name in one form, given name first and without titles: "Sharma, Mr. Rohan" is rohan, sharma."""
    words = [w for w in re.split(r"[\s_]+", name) if plain(w)]
    if len(words) > 1 and words[0].endswith(","):
        words = [*words[1:], words[0]]
    plains = [plain(split_name(w)[1]) for w in words]
    return [w for w in plains if w not in TITLES] or plains


class Known:
    """What a run has said about names so far, as keyed hashes only: which words are surnames, and whose they are.

    The steps of a run are separate requests: one says "Rohan Sharma" and the next only "Sharma".
    """

    def __init__(self) -> None:
        self.family: dict[str, bool] = {}  # a word keeps the part it had when it was first seen
        self.whose: dict[str, set[str]] = {}  # word -> the people whose full name has it
        self.person: dict[str, str] = {}  # full name -> the hash that person goes by
        self.alone: set[str] = set()  # words that stood alone before anyone's full name had them

    def __len__(self) -> int:
        return len(self.family) + len(self.person)


class StandIns:
    """`people` are the names found in the texts at hand: they tell which words are surnames, and whose a word is."""

    def __init__(self, key: bytes, run: str, people: Iterable[str] = (), known: Known | None = None) -> None:
        self._key = hmac.new(key, f"stand-in|{run}".encode(), hashlib.sha256).digest()
        self._known = Known() if known is None else known
        people = list(people)
        self._words = {w for name in people for w in name_words(name)}
        full = {tuple(words) for name in people if len(words := self._bare_words(name)) > 1}
        self._joined = {"".join(words): words for words in full}
        alone = dict[str, bool]()  # and whether a title says it is a surname: "Mr. Sharma"
        for name in people:
            if len(words := self._bare_words(name)) == 1:
                said = [plain(split_name(w)[1]) for w in name.split() if plain(w)]
                alone[words[0]] = alone.get(words[0], False) or (len(said) > 1 and said[0] in TITLES)
        given, family = {words[0] for words in full}, {w for words in full for w in words[1:]}
        for w in given ^ family:
            self._known.family.setdefault(self._digest("PERSON", w), w in family)
        for w in alone.keys() - given - family:
            self._known.family.setdefault(self._digest("PERSON", w), alone[w])
        self._whose: dict[str, set[str]] = {}  # in this request, which counts before what the run said earlier
        shared = {w for w, n in Counter(w for words in full for w in set(words)).items() if n > 1}
        for parts in full:
            person = self._person(parts, shared)
            for w in parts:
                self._whose.setdefault(self._digest("PERSON", w), set()).add(person)
        for h, who in self._whose.items():
            self._known.whose.setdefault(h, set()).update(who)
        self._known.alone.update(h for w in alone if (h := self._digest("PERSON", w)) not in self._known.whose)

    def _bare_words(self, name: str) -> list[str]:
        return [self._bare(w) for w in name_words(name)]

    def _bare(self, word: str) -> str:
        """ "Sharmaji" is Sharma, if there is a Sharma. A Balaji stays one."""
        m = JOINED_ON.fullmatch(word)
        return m[1] if m and (m[1] in self._words or self._digest("PERSON", m[1]) in self._known.family) else word

    def _person(self, words: tuple[str, ...], shared: set[str]) -> str:
        """The hash someone goes by: that of the single word the run knew them by before, or else of the full name."""
        name = self._digest("PERSON", "".join(words))
        if name not in self._known.person:
            only_theirs = [self._digest("PERSON", w) for w in words if w not in shared]
            before = [h for h in only_theirs if h in self._known.alone and h not in self._known.whose]
            self._known.person[name] = before[0] if len(before) == 1 else name
        return self._known.person[name]

    def _who(self, value: str) -> str:
        words = self._bare_words(value)
        name = self._digest("PERSON", "".join(words))
        if len(words) > 1 or name in self._known.person:  # also "rohansharma"
            return self._known.person.get(name, name)
        people = self._whose.get(name) or self._known.whose.get(name, set())
        return next(iter(people)) if len(people) == 1 else name

    def _digest(self, kind: str, value: str) -> str:
        same = plain(value)
        if kind == "PHONE":
            same = same[-10:]  # with or without the country code
        return hmac.new(self._key, f"{kind}|{same}".encode(), hashlib.sha256).hexdigest()

    def tag(self, kind: str, value: str) -> str:
        if kind in GONE:
            return f"<{kind}>"
        code = self._who(value) if kind == "PERSON" else self._digest(kind, value)
        return f"<{kind}_{code[:4]}>"

    def value(self, kind: str, value: str) -> str:
        if kind in GONE:
            return GONE[kind]
        if kind == "PERSON":
            return self._name(value)
        r = random.Random(self._digest(kind, value))  # noqa: S311 - seeded by a keyed hash, not used as a secret
        if kind == "EMAIL":
            return f"{r.choice(GIVEN).lower()}.{r.choice(FAMILY).lower()}{r.randint(10, 99)}@example.com"
        if kind == "UPI":
            return f"{r.choice(GIVEN).lower()}{r.randint(100, 999)}@examplebank"
        return self._number(kind, value, r)

    def _name(self, value: str) -> str:
        words = re.split(r"(\s+|_+)", value)
        parts = [i for i, w in enumerate(words) if plain(w)]
        named = [i for i in parts if plain(split_name(words[i])[1]) not in TITLES]
        for i in named:
            before, word, after = split_name(words[i])
            if self._bare(plain(word)) != plain(word) and (m := JOINED_ON.fullmatch(word)):
                word, after = m[1], m[2] + after
            if len(named) == 1 and plain(word) in self._joined:  # "rohansharma"
                first, *rest = self._joined[plain(word)]
                new = self._word(first, False) + "".join(self._word(w, True) for w in rest)
            else:  # the first is the given name, except in "Mr. Sharma"
                new = self._word(word, i != named[0] or (len(named) == 1 and i != parts[0]))
            new = new.lower() if word.islower() else new.upper() if word.isupper() and len(word) > 2 else new
            words[i] = before + new + after
        return "".join(words)

    def _word(self, word: str, family: bool) -> str:
        """Picked word by word, so "Rohan" and "Rohan Sharma" stay the same person. `family` is only a guess, for a word
        that no full name has told us about."""
        hindi, same, code = NAGARI.search(word), plain(word), self._digest("PERSON", word)
        family = self._known.family.get(code, family)
        names = (FAMILY_HI if family else GIVEN_HI) if hindi else (FAMILY if family else GIVEN)
        r = random.Random(code)  # noqa: S311
        while plain(new := r.choice(names)) == same:
            pass
        return new[0] if len(same) == 1 and not hindi else new

    @staticmethod
    def _phone(value: str, d: str, new: list[str]) -> None:
        """Keep the country, and make the rest a number nobody there can have."""
        national = 0
        code = ""
        if value.lstrip("(").startswith(("+", "00")):
            zeros = 0 if "+" in value else 2
            country = COUNTRY.match(d, zeros)
            code = country[0] if country else ""
            national = zeros + len(code)
        elif len(d) > 10:
            national = len(d) - 10
            code = "1" if d[0] == "1" else ""
        if not code and len(d) == 10 and (d[0] in "2345" or not re.fullmatch(r"[\d \-]+", value)):
            code = "1"
        new[:national] = d[:national]
        if code == "91" and len(d) - national == 11 and d[national] == "0":  # +91 (0)22 ...
            new[national] = "0"
            national += 1
        if code == "1" and len(d) - national == 10:
            new[national] = str(2 + int(new[national]) % 8)
            new[national + 3 : national + 8] = "55501"  # 555-0100 to 555-0199 are kept for films and books
        elif code in ("", "91"):
            new[national : national + 2] = "10"  # no number or area code in India starts so
        else:
            new[national : national + 2] = "00"  # nowhere does a number go on with two zeros after the country code

    def _number(self, kind: str, value: str, r: random.Random) -> str:
        """Same length and spacing, other digits and letters, and one feature no real number of its kind has."""
        chars = [c for c in value if c.isalnum()]
        # drawn from the end, so that a phone number gets the same digits with and without its country code
        out = [str(r.randint(0, 9)) if c.isdigit() else r.choice(LETTERS) for c in reversed(chars)][::-1]
        if len(out) < LENGTH.get(kind, 0):
            pass  # what is left of a number that overlaps another find: there is no rule to break
        elif kind == "PHONE":
            self._phone(value.translate(SAME), "".join(chars).translate(SAME), out)
        elif kind == "AADHAAR":
            out[0] = "1"  # never issued with a leading 0 or 1
        elif kind == "CARD":
            out[-1] = next(d for d in "0123456789" if luhn("".join(out[:-1]) + d) != 0)
        elif kind == "PAN":
            out[3] = "X"  # not a holder type
        elif kind == "GSTIN":
            out[:2] = "00"  # not a state
            out[5] = out[13] = "X"  # the 14th letter is always Z
        elif kind == "IFSC":
            out[:5] = "ZZZZ0"
        elif kind == "SSN":
            out[:3] = "000"  # never issued
        elif kind == "IBAN":
            out[:2] = chars[:2]
            while iban_check("".join(out)) == 1:
                out[-1] = str(r.randint(0, 9))
        elif kind == "VOTER_ID":
            out[:3] = "ZZZ"
        elif kind == "DRIVING_LICENCE" and re.match(r"[A-Za-z]{2}\d", "".join(chars)):
            out[:2] = "ZZ"  # not a state
        elif kind == "VEHICLE":
            if chars[0].isdigit():
                out[:4] = "00BH"  # the series of all India starts with a year
            else:
                out[:2] = "ZZ"
        elif kind == "PASSPORT":
            out[1] = "0"
        elif kind == "ID_NUMBER" and out[0].isdigit():
            out[0] = "0"
        new = iter(out)
        text = "".join(next(new) if c.isalnum() else c for c in value)
        if re.search(r"[०-९]", value):
            text = "".join(chr(ord("०") + int(c)) if c in "0123456789" else c for c in text)
        return text.lower() if value.islower() else text
