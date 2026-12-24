"""What a personal detail is replaced with.

Training text gets a stand-in that reads naturally and can never belong to anyone: numbers are built to break the rule
every real one follows. The same detail gets the same stand-in throughout a run, worked out from a secret key, so no
list of originals is ever kept.
"""

from __future__ import annotations

import hashlib
import hmac
import random
import re

from distill_learning.pii_rules import luhn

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

NAGARI = re.compile(r"[\u0900-\u097f]")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# Never replaced with something that looks usable
GONE = {"SECRET": "[removed]", "ADDRESS": "[address]", "BIRTH_DATE": "[date of birth]"}

LENGTH = {
    "PHONE": 10, "AADHAAR": 12, "CARD": 13, "PAN": 10, "GSTIN": 15, "IFSC": 11, "VEHICLE": 7, "PASSPORT": 8,
}  # fmt: skip


def plain(value: str) -> str:
    """Letters and digits only, so that "98765 43210" and "9876543210" are the same detail."""
    digits = {ord("०") + i: str(i) for i in range(10)}
    return "".join(c for c in value.translate(digits).lower() if c.isalnum() or NAGARI.match(c))


class StandIns:
    def __init__(self, key: bytes, run: str) -> None:
        self._key = hmac.new(key, f"stand-in|{run}".encode(), hashlib.sha256).digest()

    def _digest(self, kind: str, value: str) -> str:
        return hmac.new(self._key, f"{kind}|{plain(value)}".encode(), hashlib.sha256).hexdigest()

    def tag(self, kind: str, value: str) -> str:
        return f"<{kind}>" if kind in GONE else f"<{kind}_{self._digest(kind, value)[:4]}>"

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
        words = re.split(r"(\s+)", value)
        parts = [i for i, w in enumerate(words) if plain(w)]
        for i in parts:
            word, hindi = words[i], NAGARI.search(words[i])
            family = i != parts[0]
            names = (FAMILY_HI if family else GIVEN_HI) if hindi else (FAMILY if family else GIVEN)
            # picked per word, so "Rohan" and "Rohan Sharma" stay the same person
            r = random.Random(self._digest("PERSON", word))  # noqa: S311
            new = r.choice([n for n in names if plain(n) != plain(word)])
            if len(plain(word)) == 1 and not hindi:
                new = new[0] + ("." if word.endswith(".") else "")
            words[i] = new.lower() if word.islower() else new.upper() if word.isupper() and len(word) > 2 else new
        return "".join(words)

    def _number(self, kind: str, value: str, r: random.Random) -> str:
        """Same length and spacing, other digits and letters, and one feature no real number of its kind has."""
        chars = [c for c in value if c.isalnum()]
        out = [str(r.randint(0, 9)) if c.isdigit() else r.choice(LETTERS) for c in chars]
        if len(out) < LENGTH.get(kind, 0):
            pass  # what is left of a number that overlaps another find: there is no rule to break
        elif kind == "PHONE":
            national = max(len(out) - 10, 0)
            out[:national] = chars[:national]
            out[national] = "1"  # no Indian subscriber number starts with 1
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
        elif kind == "VEHICLE":
            out[:2] = "ZZ"
        elif kind == "PASSPORT":
            out[1] = "0"
        new = iter(out)
        text = "".join(next(new) if c.isalnum() else c for c in value)
        if re.search(r"[०-९]", value):
            text = "".join(chr(ord("०") + int(c)) if c in "0123456789" else c for c in text)
        return text.lower() if value.islower() else text
