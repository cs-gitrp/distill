"""The plain form of a question. Two questions whose plain form is the same may get the same answer.

"What's the notice period for tenants?" and "Tell me the notice period for tenants" have the same plain form. "How much
notice do tenants have to give?" has another, though it means the same: that mistake costs a call to the model. The
other mistake gives somebody a wrong answer. So everything counts, down to the order of the words and the commas, but
for the few things below. Each has to find something on the practice pairs, by itself or for its group, and to survive
a hunt for an ordinary question that gets another answer by it. Most ideas didn't: without "is", "who is paid" would be
"who paid". If "how do I" were just "how", "how do I pay" would be "how is the pay". "Asha's review" is not always "the
review of Asha", and what is possible is not always allowed (gateway/tests/test_wording.py has them all).

No model compares the meanings. We tried two, and to both "can I cancel my order" is closer to "can you cancel my order"
than most real rewordings are to each other (ADR-0012).

English, Hinglish and Hindi are read, told by their small words. Nothing else has been measured, so a question in
another language, or a long one, has no plain form. Nor has one that holds a text of its own.
"""

from __future__ import annotations

import re
import unicodedata

LONGEST = 200  # letters


def _set(text: str) -> frozenset[str]:
    return frozenset(text.split())


# Words that tell the language. No word is in two of the lists.
SMALL = {
    "en": _set(
        "a an the of are was were does did how what which who whom when where why can could may must should will would "
        "i my you your we our it its this that these those in at on for from with by after before during until and or "
        "if there be tell please"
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
# What makes it a question or an order when there is no question mark: one of these words, or one of the others in
# front. "Is the office open" asks. "The office is open" does not.
ASKING = _set(
    "how what which who whom whose when where why tell explain show list describe summarise summarize "
    "kya kaise kitna kitne kitni kab kahan kaun kaunsa kis kisne kise kyun kyon batao bataiye dikhao "
    "क्या कैसे कितना कितने कितनी कब कहाँ कौन किसे किसने क्यों बताइए बताओ बताएँ"
)
IN_FRONT = _set("is are am do does did was were has have can could may must should will would")
# "How do I rank" asks for a place, "how to rank" for a way to get there.
STATES = (
    "rank|rate|score|compare|differ|look|sound|feel|appear|do|perform|stand|get paid|"
    "be|spend|live|eat|sleep|behave|act|treat|talk"
)
SMALL_WORDS = frozenset().union(*SMALL.values(), ASKING, IN_FRONT)
# Turns of phrase that ask for the same.
OF = r" (?:ka|ki)(?: (?!ka|ki|ke|ko|se|ne|mein|me|par|pe)\S+){1,3}"  # "lucky ka number", not "diwali ke baad"
OF_HI = r" (?:का|की)(?: (?!का|की|के|को|से|ने|में|पर)\S+){1,3}"
# "kya milega" asks what, "milega kya" whether. Only behind one of these it is always "whether".
WHOSE = r"(?=.* (?:ka|ki|ke|ko|ne|se|mein|me|par|pe) |(?:main|mera|meri|mere|yeh|ye|woh) )"
WHOSE_HI = r"(?=.* (?:का|की|के|को|ने|से|में|पर) |(?:मैं|मेरा|मेरी|मेरे|यह|वह) )"
TURNS = {
    "en": (
        (r"^(can|could) you (please )?(?=(explain|describe|summari[sz]e|(tell|show) me) )", ""),
        # "What is the fee" asks for "the fee", but "what is a joke" doesn't ask for one, and "what are the tenants
        # charged" doesn't ask for the tenants.
        (r"^tell me (?=(the|my) )", ""),
        (r"^what (is|are) (?=(the|my) )(?!(the|my) .+ (\w+(ing|ed)|paid|sent|given|told)\b)", ""),
        (rf"\bhow (do|can) i\b(?! ({STATES})\b)", "how to"),
        (r"\bswitch (on|off)\b", r"turn \1"),
    ),
    "hinglish": (
        (rf"^(?:mujhe )?(.+{OF}) (kya hai|batao|bataiye|bata do)$", r"\1"),
        (rf"^{WHOSE}(.+ (?:hai|hain|hoon|tha|thi|the|hua|hui|kiya|gaya|gayi|\w+g[aei])) kya$", r"kya \1"),
    ),
    "hi": (
        (r"^कृपया (?:(?:बताइए|बताएँ|बताओ) )?(?:, )?", ""),
        (rf"^(?:मुझे )?(.+{OF_HI}) (क्या है|बताइए|बताओ|बताएँ)$", r"\1"),
        (rf"^{WHOSE_HI}(.+ (?:है|हैं|हूँ|था|थी|थे|हुआ|हुई|किया|गया|गई|\S+(?:गा|गी|गे))) क्या$", r"क्या \1"),
    ),
}
# One word for those that say the same or only follow the gender of another word.
AS = {
    "en": {
        "till": "until", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
        "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    },
    "hinglish": {
        "ki": "ka", "ke": "ka", "kitni": "kitna", "meri": "mera", "mere": "mera", "hui": "hua",
        "hue": "hua", "sakti": "sakta", "sakte": "sakta", "rahi": "raha", "rahe": "raha",
        "me": "mein", "pe": "par", "ye": "yeh", "nahin": "nahi", "kyon": "kyun", "karu": "kare", "karein": "kare",
    },
    "hi": {
        "की": "का", "के": "का", "कितनी": "कितना", "मेरी": "मेरा", "मेरे": "मेरा", "हुई": "हुआ",
        "हुए": "हुआ", "सकती": "सकता", "सकते": "सकता", "रही": "रहा", "रहे": "रहा",
        "एक": "1", "तीन": "3", "चार": "4", "पाँच": "5", "पांच": "5", "छह": "6", "सात": "7", "आठ": "8", "नौ": "9",
        "दस": "10",
    },
}  # fmt: skip
# Quotes, brackets, a colon, a second line: something is handed over, and there the very words count. In "2 * (3 + 4)"
# the brackets do.
HOLDS_A_TEXT = re.compile(r"[\"“”«»„`()\[\]{}<>\n]|:\s|(?<!\w)'|'(?!\w)|\d!")  # 5! is 120
DONE = r"(?:\w+ed|been|become|come|done|gone|got|paid)"
AFTER_IT = r"(?:a|the|my|this|that|for|to|in|on|at|by|with|from|since)"
SHORT = (
    (r"(?i)^please,? |,? please(?=[.?! ]*$)", ""),
    (r"(?i)\bcan('|no)t\b", "can not"),
    (r"(?i)\bwon't\b", "will not"),
    (r"(?i)n't\b", " not"),
    # not "who's paid", "what's changed" or "what's Asha paid for it", which may be "has"
    (rf"(?i)\b(what|when|where|how)'s\b(?! {DONE}\b)(?!.* {DONE}(?:\W*$| {AFTER_IT}\b))", r"\1 is"),
    (r"(?<=\d)-(?=[^\W\d_]{3})", " "),  # "5-year", but not "10-K": that is a report, and 10K a number
)
NUMBER = re.compile(r"([₹$€£]?)([+-]?\d(?:[\d.,:/-]*\d)?)(%|[^\W\d_]*)")
GROUPED = re.compile(r"[+-]?(\d{1,3}(,\d{3})+|\d{1,2}(,\d{2})+,\d{3})(\.\d+)?")  # 125,000 or 1,25,000, not 10,20
STOPS = ".?!।… "
PARTS = (
    (re.compile(r"[,;.!।…]+(?=\s)|(?<=[^\W\d] )[-–—]+(?=\s)"), " , "),  # not the one in "1,000" or in "10 - 5"
    (re.compile(r"\?+(?=\s)"), " ? "),
)


def plain(text: str) -> str | None:
    """None when there is no telling what may be changed in it."""
    text = text.replace("’", "'").replace("‘", "'").strip()
    if len(text) > LONGEST or HOLDS_A_TEXT.search(text):
        return None
    text = unicodedata.normalize("NFC", text)  # not NFKC, which makes 102 of 10²
    text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)
    for short, long in SHORT:
        text = re.sub(short, long, text)
    asked = "?" in text
    text = text.rstrip(STOPS)
    for mark, word in PARTS:
        text = mark.sub(word, text)
    pieces = text.split()
    known = {p.lower() for p in pieces}
    if (language := _language(known)) is None:
        return None
    said = " ".join(map(_low, pieces))
    for turn, other in TURNS[language]:
        said = re.sub(turn, other, said)
    words = said.split()
    asks = asked or known & ASKING or (words[:1] and words[0] in IN_FRONT)
    return " ".join([language, "?" if asks else ".", *(_word(w, language) for w in words)])


def _language(words: set[str]) -> str | None:
    found = sorted((len(words & small), language) for language, small in SMALL.items())
    (second, _), (most, language) = found[-2:]
    return language if most > second else None


def _low(piece: str) -> str:
    """In small letters if it is a small word. Elsewhere a capital may say something: the price of "Apple" or of
    "apple", "IT" or "it", 5 "MB" or "Mb"."""
    low = piece.lower()
    return low if low in SMALL_WORDS and piece[1:] == low[1:] else piece


def _word(piece: str, language: str) -> str:
    """What a word counts as."""
    if number := NUMBER.fullmatch(piece):
        sign, digits, unit = number.groups()
        return f"{sign} {digits.replace(',', '') if GROUPED.fullmatch(digits) else digits} {unit}".strip()
    return AS[language].get(piece, piece)
