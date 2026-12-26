"""What two questions must have in common before one may get the other's answer (the guard of the answer cache).

A model that compares meanings puts "after 24 hours" next to "after 48 hours", and "did Asha pay Rohan" next to "did
Rohan pay Asha": to it they are nearly the same. So code reads the wording first. Two questions fit when they are in the
same language and have the same words, but for those that change nothing ("please", "the") and for a few ways of saying
the same ("how can I" and "how do I"). Numbers, units and names count as words, so a single other digit is enough to
keep two questions apart.

Only English, Hinglish and Hindi are read, told by their small words. Nothing else has been measured, so a question in
another language, or a long one, never fits any other.

What is wrongly refused here costs one call to the model. What is wrongly let through gives somebody a wrong answer.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

LONGEST = 200  # letters


@dataclass(frozen=True, slots=True)
class Wording:
    language: str
    words: tuple[str, ...]  # those that count, in the order they came
    amounts: tuple[str, ...]  # of them: numbers with their units
    names: tuple[str, ...]  # of them: written with a capital, or with a digit or a sign inside


def fits(a: Wording, b: Wording) -> bool:
    return (
        a.language == b.language
        and a.amounts == b.amounts
        and a.names == b.names
        and Counter(a.words) == Counter(b.words)
    )


def _set(text: str) -> frozenset[str]:
    return frozenset(text.split())


# Words that tell the language. No word is in two of the lists.
SMALL = {
    "en": _set(
        "a an the of are was were does did how what which who whom when where why can could may must should will would "
        "i my you your we our it its this that these those in at on for from with and or if there be tell please"
    ),
    "hinglish": _set(
        "hai hain tha thi hoga hogi ka ki ke ko se mein ne pe kya kaise kitna kitne kitni kab kahan kaun kaunsa kis "
        "kisne kyun kyon nahi nahin aur ya mera meri mujhe karu kare karein karna hota hoti milta milti milega wala"
    ),
    "hi": _set(
        "है हैं था थे थी हो होगा होगी का की के को से में ने पर क्या कैसे कितना कितने कितनी कब कहाँ कौन किसे किसने क्यों "
        "नहीं और या मेरा मेरी मैं करें"
    ),
}
# Whole turns of phrase, replaced before anything else is looked at. "What is the fee" asks for "the fee". "What is a
# joke" doesn't ask for one, so it stays as it is, and so does "tell me a joke".
TURNS = {
    "en": (
        (r"^((?:in|on|at|by|for|from|after|before|during|within|until|since) [^,]+), (.+)$", r"\2 \1"),
        (r"^(can|could|would) you (?=(please )?(explain|tell|show|list|describe|summari[sz]e|translate) )", ""),
        (r"^(please )?tell me (?=(the|my) )", ""),
        (r"^(what|which) (is|are) (?=(the|my) )", ""),
        (r"\bhow (to|(do|can) i)\b", "how"),
        (r"\b(am i allowed|is it (possible|allowed|ok|okay)) to\b", "can i"),
        (r"\bdo i have to\b", "must i"),
        (r"(\S+)'s (\S+)", r"\2 of \1"),
        (r"\bswitch (on|off)\b", r"turn \1"),
    ),
    "hinglish": (
        (r"^mujhe ", ""),
        (r"^(.+ (?:ka|ki|ke) .+) (kya hai|batao|bataiye|bata do)$", r"\1"),
        (r"^(.+) kya$", r"kya \1"),
    ),
    "hi": (
        (r"^कृपया (बताइए |बताएँ |बताओ )?", ""),
        (r"^(.+ (?:का|की|के) .+) (क्या है|बताइए|बताओ|बताएँ)$", r"\1"),
        (r"^(.+) क्या$", r"क्या \1"),
    ),
}
# Words that change nothing: one question may have them and the other not. "This" is none of them ("this month" is not
# "a month"), and neither is "for" ("for 2 days" is not "in 2 days").
IDLE = {
    "en": _set("a an the of is are am be do does please"),
    "hinglish": _set("hai hain hoon hota hoti hote please ji"),
    "hi": _set("है हैं हूँ होता होती होते जी"),
}
# One word for all that say the same.
AS = {
    "en": {
        "may": "can", "whom": "who", "till": "until", "over": "above", "increase": "raise", "permitted": "allowed",
        "max": "maximum", "min": "minimum", "were": "was", "has": "have", "percent": "%",
        "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
        "eight": "8", "nine": "9", "ten": "10",
    },
    "hinglish": {
        "ki": "ka", "ke": "ka", "me": "mein", "pe": "par", "ye": "yeh", "nahin": "nahi", "kyon": "kyun",
        "karu": "kare", "karte": "kare", "karein": "kare", "raha": "rahe", "rahi": "rahe", "sakti": "sakta",
        "sakte": "sakta", "kitne": "kitna", "kitni": "kitna", "meri": "mera", "mere": "mera", "hui": "hua",
        "hue": "hua", "percent": "%",
        "ek": "1", "do": "2", "teen": "3", "chaar": "4", "paanch": "5", "chhe": "6", "saat": "7", "aath": "8",
        "nau": "9",
    },
    "hi": {
        "की": "का", "के": "का", "कितने": "कितना", "कितनी": "कितना", "मेरी": "मेरा", "मेरे": "मेरा", "प्रथम": "पहले",
        "एक": "1", "दो": "2", "तीन": "3", "चार": "4", "पाँच": "5", "पांच": "5", "छह": "6", "सात": "7", "आठ": "8",
        "नौ": "9", "दस": "10",
    },
}  # fmt: skip
UNITS = _set(
    "% ₹ $ € £ rs inr usd eur rupee rupaye lakh crore thousand million billion second minute hour day week month "
    "quarter year am pm kg g mg gram km m cm mile metre meter feet foot inch litre ml degree ghante din hafte mahine "
    "mahina saal baje लाख करोड़ हज़ार मिनट घंटे दिन हफ़्ते महीने साल वर्ष बजे रुपये किलोमीटर"
)
AROUND = "\"'`.,;:!?()[]{}<>…।-–—*_"
SHORT = (
    (r"(?i)\bcan('|no)t\b", "can not"),
    (r"(?i)\bwon't\b", "will not"),
    (r"(?i)n't\b", " not"),
    (r"(?i)\b(what|who|when|where|how|it|that)'s\b", r"\1 is"),
    (r"(?<=\d)-(?=[^\W\d_])|(?<=[^\W\d_]{2})[-/](?=[^\W\d_]{2})", " "),  # "5-year", "long-term", "and/or"
)
NUMBER = re.compile(r"([₹$€£]?)([+-]?\d(?:[\d.,:/-]*\d)?)(%|[^\W\d_]*)")
GROUPED = re.compile(r"[+-]?\d{1,3}(,\d{2,3})+(\.\d+)?")


def read(text: str) -> Wording | None:
    """None when the question is long, or in a language that was not measured."""
    if len(text) > LONGEST:
        return None
    text = unicodedata.normalize("NFKC", text).replace("’", "'").replace("−", "-")
    text = "".join(str(unicodedata.digit(c)) if c.isdigit() else c for c in text)
    for pattern, other in SHORT:
        text = re.sub(pattern, other, text)
    pieces = [p for p in map(_bare, text.split()) if p]
    language = _language({p.lower() for p in pieces})
    if language is None:
        return None
    capitals = {p.removesuffix("'s").lower() for p in pieces[1:] if p[:1].isupper() and p != "I"}
    text = _bare(text.lower())
    for pattern, other in TURNS[language]:
        text = re.sub(pattern, other, text)
    found = [w for piece in text.split() for w in _count(_bare(piece), language, capitals)]
    of = {kind: tuple(word for word, k in found if k == kind) for kind in ("amount", "name")}
    return Wording(language, tuple(word for word, _ in found), of["amount"], of["name"])


def _bare(piece: str) -> str:
    """Without the punctuation around it. The minus of a number is none."""
    inside = piece.strip(AROUND)
    return f"-{inside}" if inside[:1].isdigit() and piece.partition(inside)[0].endswith("-") else inside


def _language(words: set[str]) -> str | None:
    found = sorted((len(words & small), language) for language, small in SMALL.items())
    (second, _), (most, language) = found[-2:]
    return language if most > second else None


def _count(piece: str, language: str, capitals: set[str]) -> list[tuple[str, str]]:
    """The words of one piece that count, each with its kind."""
    if number := NUMBER.fullmatch(piece):
        sign, digits, unit = number.groups()
        digits = digits.replace(",", "") if GROUPED.fullmatch(digits) else digits
        parts = [sign, digits, _one(unit) if unit else ""]
        return [(p, "amount") for p in parts if p]
    word = piece.removesuffix("'s").rstrip("'")
    if word in capitals:  # never idle: "IT" is a department and "it" is not
        return [(word, "name")]
    if any(c.isdigit() or c in "@.#+&=/\\" for c in word):
        return [(word, "name")]
    word = AS[language].get(word, word)
    if not word or word in IDLE[language]:
        return []
    word = _one(word) if language == "en" else word
    return [(word, "amount" if word in UNITS or word.isdigit() else "word")]


def _one(word: str) -> str:
    """Without the s of the plural."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")) else word
