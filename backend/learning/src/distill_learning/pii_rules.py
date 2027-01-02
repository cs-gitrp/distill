"""Personal details with a fixed shape: found by pattern, confirmed by checksum where one exists.

A detail is recognised in one of these ways:
- by its shape alone: an email, a phone number with "+", a card number whose check digit is right;
- by a looser shape next to a word that says what it is ("account number 5010...", "Passport No: K12..."), or below
  such a word in a table, because elsewhere the same digits could be anything;
- by the word before it, for a secret ("password is ...", "OTP 48...").
A number is left alone when the words around it say it is an everyday one: an order, an amount, a standard. An Aadhaar
or card number whose check digit is right is left alone only for an order, an invoice or an amount.

ID numbers looked for:
- India: Aadhaar and its virtual id, PAN, GSTIN, passport, voter id, driving licence, vehicle, UAN, ABHA, ration card;
- elsewhere: IBAN and US social security; next to a word that names them, driving licences, passports (one or two
  letters and 6 to 8 digits, 8 or 9 digits, or the German kind), Emirates ID, Singapore's NRIC, Pakistan's CNIC,
  Brazil's CPF, the UK's National Insurance number and Australia's TFN.
No other country's ID number is found, not even when a word names it.

Not looked for: names and addresses, which have no shape and need a model; birth dates in a sentence; a phone number
from outside India and North America with no "+", "00" or word that names it; a password of several plain words without
quotes; and a single small-letter word in -ed or -ing after "password is", which is nearly always ordinary writing.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

# Digits of every script to ASCII, and the spaces and dashes a PDF uses to plain ones. One character for one, so
# positions in the text stay valid.
SAME: dict[int, str] = {c: str(unicodedata.decimal(chr(c))) for c in range(0x80, 0x10000) if chr(c).isdecimal()}
SAME |= dict.fromkeys((0xA0, 0x2007, 0x2009, 0x202F), " ") | dict.fromkeys((*range(0x2010, 0x2016), 0x2212), "-")

_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]  # fmt: skip
_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]  # fmt: skip


def verhoeff(digits: str) -> int:
    """0 when the last digit is the right Verhoeff check digit (Aadhaar's scheme)."""
    c = 0
    for i, d in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][int(d)]]
    return c


def luhn(digits: str) -> int:
    """0 when the last digit is the right Luhn check digit (payment cards)."""
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10


def iban_check(iban: str) -> int:
    """1 when the two check digits of an account number written the international way are right."""
    return int("".join(str(int(c, 36)) for c in iban[4:] + iban[:4])) % 97


@dataclass(frozen=True, slots=True, order=True)
class Span:
    start: int
    end: int
    kind: str


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _years(text: str) -> bool:
    groups = re.findall(r"\d+", text)
    return len(groups) > 1 and all(re.fullmatch(r"(?:19|20)\d\d", g) for g in groups)


def _everyday(text: str) -> bool:
    """A date, a row of years or a round amount."""
    date = r"(?:19|20)\d\d([ \-./]?)(?:0[1-9]|1[0-2])\1(?:0[1-9]|[12]\d|3[01])|\d{1,2}([ \-./])\d{1,2}\2(?:19|20)\d\d"
    return _years(text) or bool(re.fullmatch(rf"(?:{date})(?: \d\d)?|\d{{1,3}}0{{3,}}", text))


def _is_card(text: str) -> bool:
    d, groups = _digits(text), re.findall(r"\d+", text)
    if re.fullmatch(r"20\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?:[01]\d|2[0-3])[0-5]\d[0-5]\d(?:\d{3})?", d):
        return False  # a date and time written as one number
    fours = len(groups) == 1 or (len(groups[0]) == 4 and all(len(g) >= 4 for g in groups[1:-1]))
    return 13 <= len(d) <= 19 and d[0] in "234568" and len(set(d)) > 1 and luhn(d) == 0 and fours and not _years(text)


def _is_aadhaar(text: str) -> bool:
    return verhoeff(_digits(text)) == 0 and not _years(text)


def _is_pan(text: str) -> bool:
    # "since 2019 I" and "March 2024 a" have the shape too, so one with spaces has to be in capitals and a person's
    return " " not in text or (text.isupper() and text[3] == "P")


def _is_dialled(text: str) -> bool:
    """An international number: not a round amount with a sign, and not one of our own stand-ins."""
    d = _digits(text)
    if "+" not in text:
        if text.isdigit() and len(text) < 12:  # zeros in front of an ordinary number
            return False
        d = d[2:]
    code = COUNTRY.match(d)
    rest = d[code.end() :] if code else ""
    if code and code[0] == "91":
        stand_in = rest.startswith(("10", "010"))
    else:
        stand_in = code is None or rest.startswith("00")
    amount = re.fullmatch(r"\d{1,4}0{4,}", d) or re.fullmatch(r"\+\d+\.\d{1,2}", text)
    return not stand_in and not amount


def _is_american(text: str) -> bool:
    groups = re.findall(r"\d+", text)
    # three round numbers with only spaces between them are the cells of a table
    return not (re.fullmatch(r"[\d ]+", text) and all(g.endswith("0") for g in groups))


def _is_indian(text: str) -> bool:
    groups = text.split()
    return not (len(groups) == 5 and groups == sorted(groups))  # "65 70 75 80 85" is a list


def _is_vehicle(text: str) -> bool:
    if text[0].isdigit():
        return True
    letters = "".join(c for c in text[2:] if c.isalpha())
    # "or 12 May 2024" and "as 3 in 2020" have the shape too
    words = letters.lower() in MONTHS or (" " in text and not text.isupper() and letters.lower() in SHORT_WORDS)
    return text[:2].upper() in STATES and not words


def _is_licence(text: str) -> bool:
    return text[:2].upper() in STATES


def _is_ssn(text: str) -> bool:
    return not re.fullmatch(r"[58]00-\d\d-20\d\d", text)  # "SP 800-53-2020" is a security standard


def _has(least: int, most: int) -> Callable[[str], bool]:
    return lambda text: least <= len(_digits(text)) <= most and not _everyday(text)


STATES = set(
    "AN AP AR AS BR BH CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD OR PB PY RJ SK TN TR TS TG UK UA UP WB".split()  # noqa: E501
)
MONTHS = set("jan feb mar apr may jun jul aug sep oct nov dec".split())
SHORT_WORDS = set(
    "a am an and as at by for i in is it no nor of off on or our out per pm sec than the to up we was".split()
)
COUNTRY = re.compile(r"1|7|2[07]|3[0-469]|4[013-9]|5[1-8]|6[0-6]|8[1246]|9[0-58]|\d{3}")
IBAN_LENGTHS = {
    15: "NO", 16: "BE", 18: "DK FI FK FO GL NL SD", 19: "MK SI", 20: "AT BA EE KZ LT LU MN XK",
    21: "CH HR LI LV", 22: "BG BH CR DE GB GE IE ME RS VA", 23: "AE GI IL IQ OM SO TL",
    24: "AD CZ ES MD PK RO SA SE SK TN VG", 25: "LY PT ST", 26: "IS TR", 27: "BI DJ FR GR IT MC MR SM",
    28: "AL AZ BY CY DO GT HN HU LB NI PL SV", 29: "BR EG PS QA UA", 30: "JO KW MU YE", 31: "MT SC", 32: "LC",
    33: "RU",
}  # fmt: skip
IBAN = "|".join(rf"(?:{'|'.join(codes.split())})\d\d(?:[ \-]?[A-Z\d]){{{n - 4}}}" for n, codes in IBAN_LENGTHS.items())
UPI_HOSTS = (
    "ybl|ibl|axl|upi|paytm|ptyes|ptaxis|pthdfc|ptsbi|okaxis|okhdfcbank|okicici|oksbi|apl|yapl|rapl|sbi|hdfcbank|icici|"
    "axisbank|kotak|barodampay|pnb|cnrb|idfcbank|indus|federal|airtel|freecharge|jupiteraxis|waaxis|wahdfcbank|waicici|"
    "wasbi|superyes|slice|fam|yesg|yespay|unionbank|unionbankofindia|dbs|hsbc|citi|postbank|jio|naviaxis|tapicici|timecosmos"
)
SEP = r"[ \-.]?"
GAP = r"[ \-./()]{0,3}\d"  # one more digit of a phone number, and what may stand before it
END = r"(?!\w|\.\d{1,2}(?!\d))"  # a number with decimals is an amount

# Lengths are bounded so that hostile text can't make a pattern re-read the same characters over and over.
# Order matters: where two rules claim the same characters, the earlier one names them.
Check = Callable[[str], bool]
SHAPES: list[tuple[str, re.Pattern[str], Check | None]] = [
    ("EMAIL", re.compile(r"[\w.+\-]{1,64}+@[\w\-]{1,63}+(?:\.[\w\-]{1,63}+){1,8}"), None),
    (
        "IBAN",
        re.compile(rf"(?<!\w)(?=[A-Z]{{2}}\d)(?:{IBAN})(?!\w)", re.I),
        lambda t: iban_check(re.sub(r"[ \-]", "", t)) == 1,
    ),
    ("GSTIN", re.compile(r"(?<!\w)\d{2}[A-Z]{5}\d{4}[A-Z][A-Z\d]Z[A-Z\d](?!\w)", re.I), None),
    ("PAN", re.compile(r"(?<!\w)[A-Z]{3}[ABCFGHJLPT][A-Z][ \-]?\d{4}[ \-]?[A-Z](?!\w)", re.I), _is_pan),
    (
        "PHONE",
        re.compile(
            r"(?<![\w+])(?:\((?:\+|00)(?=\d{1,3}\))|\+|(?<!\d[ \-.])00[ \-.]?)"
            rf"(?:1(?:{GAP}){{10}}|7(?:{GAP}){{10}}|91(?:[ \-.]{{0,2}}\(?0\)?)?(?:{GAP}){{10}}"
            rf"|(?!91)[2-689]\d(?:{GAP}){{5,13}})(?!\d)"
        ),
        _is_dialled,
    ),
    ("CARD", re.compile(rf"(?<!\w)(?<!\d\.)\d(?:{SEP}\d){{12,18}}{END}"), _is_card),
    ("AADHAAR", re.compile(rf"(?<!\w)(?<!\d\.)[2-9]\d{{3}}{SEP}\d{{4}}{SEP}\d{{4}}{END}"), _is_aadhaar),
    ("UPI", re.compile(rf"(?<!\w)(?<!\d\.)[\w.\-]{{2,64}}@(?:{UPI_HOSTS})(?![\w@]|\.\w)", re.I), None),
    (
        "PHONE",
        re.compile(rf"(?<!\w)(?<!\d\.)(?:(?:\+|00)91{SEP}|0|91[ \-]?)?\(?[6-9]\d(?:[ \-]?\d){{8}}{END}"),
        _is_indian,
    ),
    ("PHONE", re.compile(rf"(?<!\w)(?<!\d\.)0\(?\d{{2,4}}\)?[ \-]\d{{3,4}}[ \-]?\d{{4}}{END}"), None),
    (
        "PHONE",
        re.compile(
            r"(?<![\w+])(?<!\d[.\- ])(?:1[ .\-])?"
            r"(?:\(\d{3}\)[ .\-]?\d{3}[ .\-]|(?!0|10)\d{3}-\d{3}-|[2-9]\d\d([ .])[2-9]\d\d(?:\1|-))\d{4}"
            r"(?!(?!x\d)\w|[ .\-]\d)"  # "x12" is an extension
        ),
        _is_american,
    ),
    ("SSN", re.compile(r"(?<![\w\-])(?!000|666)\d{3}-\d{2}-\d{4}(?![\w\-])"), _is_ssn),
    ("IFSC", re.compile(r"(?<!\w)[A-Z]{4}0[A-Z\d]{6}(?!\w)", re.I), lambda t: any(c.isdigit() for c in t[5:])),
    (
        "DRIVING_LICENCE",
        re.compile(r"(?<!\w)[A-Z]{2}[ \-]?\d\d[ \-]?(?:19|20)\d\d[ \-]?\d{7}(?!\w)", re.I),
        _is_licence,
    ),
    (
        "VEHICLE",
        re.compile(
            r"(?<!\w)(?:[A-Z]{2}[ \-]?\d{1,2}(?:[ \-]?[A-Z]){1,3}[ \-]?\d{4}"
            r"|\d\d[ \-]?BH[ \-]?\d{4}[ \-]?[A-Z]{1,2})(?!\w)",
            re.I,
        ),
        _is_vehicle,
    ),
]

# What a number is called, the shape it then may have, and what else must be true of it.
NAMED: list[tuple[str, str, str, Check | None]] = [
    (
        "PASSPORT",
        r"passports?|पासपोर्ट",
        r"[A-Z]{1,2}\d{6,8}[A-Z]?|(?-i:(?!(?:IS|NO|TO|OF|IN|ON|AT|BY|OR|AS) )[A-Z]{1,2}) \d{6,8}"
        r"|(?=(?:[A-Z]*\d){3})[A-Z][A-Z\d]{8}"  # a German one
        r"|(?<!\bto )(?<!\bby )(?<!\bof )(?<!\bthan )(?<!\bover )(?<!\babout )\d{8,9}",  # not "rose to 12345678"
        _has(3, 9),
    ),
    (
        "VOTER_ID",
        r"voter|epic|election (?:card|id)|मतदाता|वोटर",
        r"[A-Z]{3}[ \-/]?\d{7}|[A-Z]{2}(?:/\d{1,3}){2}/\d{6,7}",
        None,
    ),
    (
        "DRIVING_LICENCE",
        r"driv(?:ing|er['’]?s?)[ _]?licen[cs]es?|licen[cs]e (?:no|number)|dl(?=[ .:#]*(?:no|number|:|#))|लाइसेंस",
        r"[A-Z]{5} ?\d{6} ?[A-Z\d]{5}|[A-Z]{0,3}[ \-]?\d[A-Z\d]*(?:[ \-]\d[A-Z\d]*){0,5}",
        _has(5, 17),
    ),
    ("SSN", r"ssns?|social security(?: numbers?| no)?|itin", r"\d{3}[ \-]?\d\d[ \-]?\d{4}", None),
    ("AADHAAR", r"a{1,2}dh?a{1,2}rs?|आधार|vid|virtual id", r"\d{4}(?:[ \-]?\d{4}){2,3}", None),
    ("PAN", r"pan|permanent account number|पैन", r"[A-Z]{5}[ \-]?\d{4}[ \-]?[A-Z]", None),
    ("CARD", r"cards?|कार्ड", r"\d{4}(?:[ \-]?\d{2,6}){2,4}", _has(13, 19)),
    (
        "IBAN",  # with a slip in it, so its check digits are wrong
        r"iban",
        r"[A-Z]{2}\d\d[ \-]?[A-Z\d]{4}(?:[ \-]?(?=[A-Z]{0,3}\d)[A-Z\d]{4}){2,6}(?:[ \-]?(?=[A-Z]{0,2}\d)[A-Z\d]{1,3})?",
        None,
    ),
    ("UPI", r"upi|vpa|gpay|google pay|phonepe|paytm|bhim", r"[\w.\-]{2,64}@[A-Z][A-Z\d]{1,30}(?![@.]\w)", None),
    (
        "ID_NUMBER",
        r"uan|abha|ration card|emirates id|nric|cnic|cpf|national insurance (?:no|number)|nino|tfn"
        r"|tax file number|राशन कार्ड",
        r"[A-Z]{2} ?\d\d ?\d\d ?\d\d ?[A-D]|[STFGM]\d{7}[A-Z]|\d{1,16}(?:[ \-.]\d{1,7}){0,4}",
        _has(6, 16),
    ),
    (
        "PHONE",
        r"(?:tele|cell)?phones?|mobiles?|mob|tel|fax|whats ?app|wa id|(?:cell|contact) (?:no|number)|cell(?=: ?\(?\d)"
        r"|ph(?=[ .:]*[\d+(])"
        r"|(?:contact|call|dial|ring)(?=:? \(?\d)|फ़ोन|फोन|मोबाइल",
        rf"\(?\d(?:{GAP}){{6,14}}",
        _has(7, 15),
    ),
    (
        "BANK_ACCOUNT",
        r"(?:(?:account|acct|acc|a/c|खाता)[ .]{0,2}|ac[ ./]{0,2})(?:(?:nos?|num|numbers?)(?![^\W\d_])|#|संख्या|नंबर|नम्बर)"
        r"|(?:account|acct|acc)(?=[ :]{1,3}\d)|a/c(?=[ :]{0,3}\d)|iban",
        r"\d{6,18}",
        _has(6, 18),
    ),
    (
        "BANK_ACCOUNT",
        r"(?<!on )(?<!into )(?:bank ?)?account(?!ant|ing|ab|s? for\b)s?|bank details|acct|a/c|ifsc|khata|खाता|खाते",
        r"\d{9,18}|\d{3,6}(?:[ \-]\d{2,6}){1,5}",
        _has(9, 18),
    ),
]
END_OF_VALUE = r"(?![^\W_]|[\-.]?\d)"
# A form or a list goes on in the next line: "Passport\nNumber: K12...", "Account numbers:\n1. 5010..."
NEXT_LINE = r"(?:\n[^\w\n]{0,5}(?:(?:document |doc |id |card |proof )?(?:no|number)[^\w\n]{1,5}|\d{1,2}[.)] ?)?)?"
JOIN = (
    r"\s{0,2}(?:\([^()\n]{1,30}\)\s{0,2})?"  # "5010... (HDFC) and 5010... (SBI)"
    r"(?:[,;/&|]|\n[^\w\n]{0,5}(?:\d{1,2}[.)] ?)?|(?:and|or|aur|ya|और|या|व)(?![^\W_]))\s{0,2}(?:(?:and|or|aur|और)\s)?"
    r"(?<![^\W_])"
)
LINKS = "is|as|was|my|our|your|his|her|their|the|this|for|new|old|bank|savings|current|salary|mera|meri|hai|है|मेरा|मेरी"


def _near(words: str, value: str) -> list[re.Pattern[str]]:
    """The value after the word that names it, or before it with only little words between ("K12... is my passport")."""
    between = rf"(?:(?=\d)|(?:[ _]?\d{{1,2}}(?=\s?[:=]))?[^\d\n]{{0,30}}?{NEXT_LINE}(?<![^\W_]))"
    links = rf"(?:[^\w\n]{{1,3}}(?:{LINKS})){{0,5}}[^\w\n]{{1,3}}"
    return [
        re.compile(rf"(?<![^\W_])(?:{words}){between}(?P<value>{value}){END_OF_VALUE}", re.I),
        re.compile(rf"(?<![^\W_])(?P<value>{value}){END_OF_VALUE}{links}(?:{words})", re.I),
    ]


@dataclass(frozen=True, slots=True)
class Rule:
    kind: str
    pattern: re.Pattern[str]
    check: Check | None = None
    another: re.Pattern[str] | None = None  # one more value right after the first: "5010... and 5010..."

    def fits(self, text: str, start: int, end: int) -> bool:
        value = text[start:end]
        if self.check and not self.check(value):
            return False
        before = BEFORE_CHECKED if self.kind in CHECKED else BEFORE
        return self.kind in SURE or "+" in value or not is_everyday_number(text, start, end, before)


RULES = [Rule(*shape) for shape in SHAPES] + [
    Rule(kind, pattern, check, re.compile(rf"{JOIN}(?P<value>{value}){END_OF_VALUE}", re.I))
    for kind, words, value, check in NAMED
    for pattern in _near(words, value)
]
# Shapes so rare that one mention of the word anywhere is reason enough to hide every one of them
RARE = {
    "PASSPORT": (re.compile(r"passport|पासपोर्ट", re.I), r"[A-Z]{1,2}\d{6,8}"),
    "VOTER_ID": (re.compile(r"voter|(?<![^\W_])epic(?![^\W_])|मतदाता|वोटर", re.I), r"[A-Z]{3}\d{7}"),
}
RARE_SHAPE = {kind: re.compile(rf"(?<![^\W_]){shape}{END_OF_VALUE}", re.I) for kind, (_, shape) in RARE.items()}

# Words just before a number, or just after it, that say it is an everyday one. "Price" and "RS" with capitals are also
# somebody's surname and initials.
MONEY = (
    r"(?:amount|balance|total|turnover|revenue|income|salary|(?-i:price))(?: (?:due|payable))?(?: is| of)?"
    r"|(?-i:Rs|rs)|RS(?=\.)|inr|usd|eur|gbp|rupees"
)
BOUGHT = r"(?<!to )order|invoice|receipt|tracking|awb|pnr|challan|sku|isbn|issn"
NUMBERED = (
    r"iso|iec|ieee|nist(?: sp)?|rfc|cve|fips|section|clause|version"
    r"|(?:bill|case|ticket|docket|transaction|txn|part|item|model|serial|reference|ref|po|policy|purchase|page|build)s?"
    r"[ _.]{1,2}(?=no|num|id|#|code)"
)


def _before(words: str) -> re.Pattern[str]:
    number = r"(?:[ _.]{0,2}(?:no|number|num|id|code|#))?(?: is)?"
    return re.compile(rf"(?<![^\W_])(?:(?:{words}){number}|{MONEY})[ .:#=/\-]{{0,3}}$|[₹$€£¥] ?$", re.I)


BEFORE, BEFORE_CHECKED = _before(f"{BOUGHT}|{NUMBERED}"), _before(BOUGHT)
AFTER = re.compile(
    r" ?(?:%|/-|(?:crores?|lakhs?|million|billion|units|bytes|rows|tokens|seconds)\b"
    r"|(?:rupees|dollars|euros)\b(?! ?\d))",
    re.I,
)
UUID = re.compile(r"[\da-f]{8}-[\da-f]{4}-[\da-f]{4}-[\da-f]{4}-[\da-f]{12}", re.I)
SURE = {"EMAIL", "UPI", "IBAN", "GSTIN", "PAN", "PASSPORT", "VOTER_ID"}
CHECKED = {"AADHAAR", "CARD"}  # nine in ten ordinary numbers fail the check digit already


def is_everyday_number(text: str, start: int, end: int, before: re.Pattern[str] = BEFORE) -> bool:
    if before.search(text[max(0, start - 40) : start]) or AFTER.match(text, end):
        return True
    return any(m.start() <= start and end <= m.end() for m in UUID.finditer(text, max(0, start - 36), end + 36))


# Something that unlocks an account is dropped whole, never replaced with a stand-in.
KEYS = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"
    r"|\beyJ[\w\-]{8,}\.[\w\-]{8,}\.[\w\-]*"
    r"|(?<![^\W_])(?:(?:sk|pk|rk|gsk|hf|gh[opsur]|github_pat|glpat|npm|whsec|xox[abeprs]|dk)[\-_]|AKIA|ASIA|AIza|ya29\.)"
    r"(?=[A-Za-z_\-]{0,64}\d|[A-Za-z]{20})[\w\-]{16,}"
    r"|(?<=://)[^\s:/@]{0,64}:[^\s/@]{3,128}@[\w.\-]{1,253}"
    r"|(?i:(?<=bearer )|(?<=basic ))(?=[A-Za-z+/._\-]{0,64}\d|[A-Za-z]*[a-z][A-Z])[\w.~+/\-]{12,}=*",
    re.S,
)
UNLOCKS = (
    r"pass[ _\-]?(?:word|wd|phrase|code|key)s?|pwds?|(?:(?<![a-z])|(?<=user)|(?<=db))pass(?=[\"'`]?\s?[:=])|पासवर्ड"
    r"|secret"
    r"|(?<!page)(?<!next)(?<!page[ _\-])(?<!next[ _\-])token"
    r"|(?:api|access|auth|secret|private|signing|encryption)[ _\-]?keys?"
)
IS = r"(?:is|was|are|hai)(?![^\W_])|है"
PASSWORD = re.compile(
    rf"(?P<word>{UNLOCKS})(?:[ _\-]?(?:confirm(?:ation)?|again|repeat|\d{{1,2}}))?(?![^\W_])"
    r"(?:[\"'`*\\)\]_]|</?\w{1,10}>){0,4}(?:\s?[(\[][^()\[\]\n]{1,40}[)\]])?"  # "Password (temporary)", "Password</b>"
    r"(?:(?:\s(?:for|to|of|on|at|in|i|we|you|he|she|they|that|which|sent)\s(?:[^\n:=.]|\.(?=\w)){1,40}?)?"
    r"(?P<tie>\s{0,3}(?:(?:(?:changed|set|reset|updated) to|(?:should|will|must|would|can|to) be|to)(?![^\W_])\s?:?"
    rf"|(?:{IS})\s?(?::-|[:=])?|:-|=>|:=|->|[:=|>]|-(?=\s))\s{{0,3}})|\s{{1,3}}|(?<=>))"
    r"(?:(?P<empty>(?P<mark>\\?[\"'`])(?P=mark)(?![^\W_]))"
    r"|(?P<open>\\?[\"'`])(?P<quoted>(?:(?!(?P=open)(?![^\W_]))(?:\\.|[^\n\\])){1,200})(?P=open)(?![^\W_])"
    # up to the next space; "&", ";" and "," end it only where another "name=" follows
    r"|(?:[\"'`*_\\]|</?\w{1,10}>){0,4}\s?(?P<bare>(?:[^\s&;,<\\]|[&;,](?!\s?\w{1,30}\s?=)|<(?!/|br\b)|\\(?![nrt\"'`]))+))",
    re.I,
)
PLACEHOLDER = re.compile(r"<[^<>\n]{1,60}>|\$?\{\{?[^{}\n]{1,60}\}\}?|\[[^\[\]\n]{1,60}\]|\([^()\n]{1,60}\)|%\w{1,60}%")
CODE_CALL = re.compile(
    r"(?:[a-z_]+\.)*(?:get|getenv|environ|getpass|input|prompt|env|str|hash|config|[a-z]+_[a-z_]+)[(\[](?!\d+[)\]])"
    r"|(?:os|self|this|args|settings|config|process|request)\.[\w.]*(?:pass|pwd|secret|token|key|env)"
    r"|(?:var)?char\(|[a-z_][\w.]*\[[\"']|\w+\((?!\d+\))[^()\s]*\)\.[a-z]|\$\(",
    re.I,
)
# After "=" any call is code, except a plain word with only digits: "Welcome(2024)" may be somebody's password
CODE_VALUE = re.compile(r"\(?[a-z_](?:\w*\.[\w.]*\(|[\w.]*(?:\((?!\d+\))|\[[^\]\s]*\]\.[a-z]))", re.I)
# What follows "password" in ordinary writing: "is required", "must be ...", "to log in"
NOT_A_PASSWORD = set(
    """
    a about above accepted access all already also always an and any are as asked at attached avoid be being below
    blank blocked both broken but by can case changed choose click complex confirm contact continue correct created
    currently deleted different disabled easy empty enabled encrypted ensure enter entered exactly expected expire
    expired expires expiring exposed false field fine for forgotten from generated get good guessable hard hash hashed
    here hidden how if in incorrect input invalid it kept known leaked least length limited locked log long longer lost
    manager mandatory masked maximum min minimum missing must my needed never new no none not nothing now null ok old
    on only open optional or pending please policy printed private proceed protected protection raise random read
    redacted regain rejected removed required reset return safe same saved secret secure see sent set shared should
    shown sign simple so something still stolen stored str string strong stronger text that the their there this to too
    true type typed unchanged unique unknown unlock updated use used username valid value verified very view visible
    weak what when where which will with without working written wrong yes you your bhool galat hai hota kya nahi sahi
    """.split()
)
OTHER_CODES = (
    "pin postal post zip area country city state region error exit status response reason hsn hs sac sic naics branch "
    "bank ifsc swift micr sort isd std dialing item product part model sku colour color bar qr currency source dress "
    "building tax gst section discount promo coupon referral voucher unit department dept cost gl sap account ledger "
    "school course batch class project client customer vendor supplier employee store company airport station plan icd "
    "cpt iso language booking"
).replace(" ", "|")
CODE = (
    r"otps?|one[ \-]?time[ \-]?(?:code|password|passcode|pin)s?|the code(?= is|:)|cvv2?|cvc2?|passcodes?"
    rf"|(?:my|your) (?:(?!(?:{OTHER_CODES}) )\w{{2,20}} )?code(?= (?:is|was)|\s?[:\-])"
    r"|(?:verification|security|login|sign[ \-]?in|auth|authentication|access|sms|2fa|mfa|activation|backup|recovery)"
    r"[ _\-]?(?:code|pin)s?|[mt]-?pin|ओटीपी|सीवीवी"
)
PIN = r"pin|(?:upi|atm|card|debit|credit|sim|secret)[ _]pin|पिन"
TIE = r"(?:is|was|hai|है|=|:)"
DIGIT_CODE = (
    r"(?<![^\W_])(?P<value>\d{3}[ \-]\d{3}|\d\d \d\d \d\d|\d(?: \d){3,7}|\d{4}[ \-]\d{4}|\d{3,8})(?![^\W_]|[ \-./]?\d)"
)
SENTENCE = r"(?:[^.\n]|\.(?=\S)|(?<=\brs)\.|(?<=\bno)\.)"  # any character but the end of a sentence
CODES = [
    re.compile(rf"(?<![^\W_])(?P<word>{CODE})(?![^\W_])(?P<gap>[^\d\n.]{{0,30}}?\n?{NEXT_LINE}){DIGIT_CODE}", re.I),
    re.compile(
        rf"(?<![^\W_])(?P<word>{PIN})(?![^\W_])(?P<gap>(?:[ _](?:code|number|no))?"
        rf"(?: (?:for|of|on) [^\d\n.:=]{{1,30}}?)?[^\w\n]{{0,3}}{TIE}?[^\w\n]{{0,3}}){DIGIT_CODE}",
        re.I,
    ),
    re.compile(
        rf"{DIGIT_CODE}\s(?:is|as)\s(?:\w{{1,20}}\s){{0,3}}?(?P<gap>)"
        rf"(?P<word>{CODE}|(?:my|your) \w{{2,20}} code|{PIN})(?![^\W_])",
        re.I,
    ),
    # "482913 OTP hai"
    re.compile(
        rf"{DIGIT_CODE}(?P<gap>\s)(?:(?:hai|mera|aapka|your)\s){{0,2}}(?P<word>otp|ओटीपी)(?=\s(?:hai|है)|\s*(?:[.!)\n]|$))",
        re.I,
    ),
    # "OTP for Rs. 5000.00 on card XX4821 is 482913", "the code they sent me was 482913"
    re.compile(
        rf"(?<![^\W_])(?P<word>{CODE}|the code(?=[^.\d\n]{{0,40}}\s(?:sent|got|received|texted|gave)\b))(?![^\W_])"
        rf"(?P<gap>{SENTENCE}{{0,120}}?(?:\b(?:is|was|hai)|है|:)[^\w\n]{{0,3}}){DIGIT_CODE}",
        re.I,
    ),
]
NEXT_PASSWORD = re.compile(r"(?:,\s|\s?[/&]\s?|\s(?:and|or|aur)\s)(\S+)")
CHANGED = re.compile(r"\b(?:chang|reset|set|updat)\w*\s(?:\w+\s){0,3}$", re.I)
NEXT_CODE = re.compile(rf"(?:\s?[,/&]\s?|\s(?:and|or|aur|और)\s){DIGIT_CODE}", re.I)
# "verification code: A7K9Q2", "backup codes: 8f3k-9qlm"
LETTERS = (
    r"(?P<value>(?-i:(?!(?:RFC|SHA|AES|ISO|HMAC)\d|X{2})(?=[A-Z]*\d)(?=\d*[A-Z])[A-Z\d]{4,10})"
    r"|(?=[a-z\-]*\d)[a-z\d]{4,6}-[a-z\d]{4,6})(?![^\W_]|-\w)"
)
LETTER_CODE = re.compile(
    rf"(?<![^\W_])(?:{CODE})(?![^\W_])\s?(?:(?:is|was|hai)\s|[:=\-]\s?|\s)[\"'*]{{0,3}}{LETTERS}", re.I
)
NEXT_LETTER_CODE = re.compile(rf"(?:\s?[,/&]\s?|\s(?:and|or|aur|और)\s|\n){LETTERS}", re.I)
# "login: asha@example.org / hunter22" and "asha@example.org:hunter22"
MAIL = r"[\w.+\-]{1,64}+@[\w\-.]{1,80}+"
USER = r"(?:log[ \-]?in|sign[ \-]?in|user(?:name)?|id)"
EQUALS = r"\s?(?::-|[:=]|is\s|are\s)\s{0,2}"
PAIR = re.compile(
    rf"(?:(?<![^\W_])(?:(?:credentials?|creds|{USER}\s?(?:/|and|&)\s?(?:password|pass|pwd)){EQUALS}[^\s/|:,]{{2,64}}\s?"
    rf"|{USER}{EQUALS}(?:{MAIL}\s?|[^\s/|:,]{{2,64}}\s))[/|:]\s?|(?<![\w.+\-]){MAIL}:)(?P<value>[^\s/]{{4,}})(?!\S)",
    re.I,
)
# "curl -u asha:hunter22", "sshpass -p hunter22", "mysql -u root -phunter22"
COMMAND = re.compile(
    r"\b(?:(?P<curl>curl)\s(?:[^\n|;]{0,200}?\s)?(?:-u|--user)[\s=]\s?|sshpass\s+-p\s?"
    r"|mysql(?:dump|admin)?\s(?:[^\n|;]{0,200}?\s)?-p)(?P<mark>[\"'])?(?(curl)[^\s:\"']{1,64}:)"
    r"(?!\$)(?P<value>(?(mark)(?:(?!(?P=mark))[^\n])|[^\s\"'`]){3,128})"
)
SECRET_HEADING = re.compile(rf"\W*(?:\w{{1,20}}[ _\-])?(?:(?P<word>{UNLOCKS})|{CODE}|{PIN})s?\W*", re.I)


def ordinary(word: str) -> bool:
    """A word that says something about a password and is not one: "required", "encrypted"."""
    return word.lower() in NOT_A_PASSWORD or (word.islower() and word.isalpha() and word.endswith(("ed", "ing")))


def _looks_secret(value: str) -> bool:
    """Letters mixed with digits or signs, or a long number."""
    mixed = re.search(r"[^\W\d_]", value) and re.search(r"[\d@#$%^&*!]", value)
    known = re.match(r"(?:(?:sha|utf|md|base)-?\d|oauth|bcrypt|https?:|[./~]|[\w.+\-]+@[\w\-]+\.\w)", value, re.I)
    return len(value) >= 6 and (value.isdecimal() or bool(mixed and not known))


def _is_placeholder(text: str, start: int, end: int) -> bool:
    """<your password>, ${PASSWORD}, [removed]: the whole of it, or it may be a password with brackets in it."""
    m = PLACEHOLDER.match(text, start)
    if not m or m.end() < end:
        return False
    return " " in m[0] or not re.search(r"\d", m[0])


def _is_password(word: str, tie: str, value: str, quoted: bool) -> bool:
    low, firm = value.lower(), bool(re.search(r"[:=>]", tie))
    if len(value) < 3 or re.fullmatch(rf"(?:{UNLOCKS})|[*x•._\-#]+|\d{{1,3}}-\d{{1,3}}|\d+-(?:char|digit|bit)\w*", low):
        return False
    if CODE_CALL.match(value) or (low in NOT_A_PASSWORD if firm else ordinary(value)):
        return False
    if not tie.strip(" -|\n"):
        return quoted or _looks_secret(value)
    is_key = re.search(r"(?:key|token)s?$", word, re.I)
    if "=" in tie:
        letters = value.replace("_", "").isalpha()  # "token = next_token" and "api_key=key" are code
        return not CODE_VALUE.match(value) and not (is_key and letters)
    # "secret", "token" and "key" are everyday words, and so is "password to ..."
    everyday = is_key or word.lower() in ("secret", "pass")
    if not everyday and not re.search(r"(?<!changed )(?<!set )(?<!updated )\bto\s*$|\bbe\s*$", tie):
        return True
    return (_looks_secret(value) and not re.fullmatch(r"[\d.,]+", value)) or len(low) >= 20


def _bare(value: str) -> str:
    """Without the punctuation of the sentence around it."""
    while value:
        last = value[-1]
        if last in ".,;:?|।" or (last in "\"'`*" and value.count(last) % 2):
            value = value[:-1]
        elif last in ")]}" and value.count(last) > value.count("([{"[")]}".index(last)]):
            value = value[:-1]
        else:
            break
    return value


def _passwords(text: str) -> Iterator[Span]:
    at = 0
    while m := PASSWORD.search(text, at):
        at = m.end("word")
        if m["empty"]:
            continue
        start = m.start("quoted") if m["quoted"] else m.start("bare")
        value = m["quoted"] or _bare(m["bare"])
        tie = m["tie"] or " "
        # "Password: Username:", or a letter that goes on with "Regards," in the next line
        label = not m["quoted"] and re.fullmatch(rf"[^\W\d_]+[{':,' if chr(10) in tie else ':'}]", m["bare"])
        element = tie.strip() != ">" or re.search(r"<[\w.:\-]*$", text[max(0, m.start() - 30) : m.start()])
        if label or not element or _is_placeholder(text, start, start + len(value)):
            continue
        # "change my password to ..." says what it is now, "the password to ..." says what it is for
        if tie.strip().lower() == "to" and CHANGED.search(text[max(0, m.start() - 40) : m.start()]):
            tie = "set to "
        if _is_password(m["word"], tie, value, bool(m["quoted"])):
            at = start + len(value)
            yield Span(start, at, "SECRET")
            while m["word"][-1] in "sS" and (n := NEXT_PASSWORD.match(text, at)):
                if not _looks_secret(value := _bare(n[1])):
                    break
                at = n.start(1) + len(value)
                yield Span(n.start(1), at, "SECRET")


def _is_code(gap: str, value: str, word: str) -> bool:
    said = re.search(rf"{TIE}\W*$", gap, re.I) is not None
    d = _digits(value)
    if len(gap) > 30 or re.search(r"[\d.]", gap):  # further away, so only what can't be a year or a number of digits
        return len(d) >= 4 and not _everyday(d) and not _years(f"{d} 2000")
    if len(d) == 6 and re.fullmatch("pin|पिन", word, re.I):
        return said and "code" not in gap.lower()  # an Indian address ends in a six-digit "PIN" or "PIN code"
    if len(d) == 3 or _years(f"{d} 2000"):
        return said or (len(d) == 3 and re.fullmatch(r"[\W_]*(?:(?:code|number|no)[\W_]*)?", gap, re.I) is not None)
    return not _years(value)


def _codes(text: str) -> Iterator[Span]:
    for pattern in CODES:
        for m in pattern.finditer(text):
            if not _is_code(m["gap"], m["value"], m["word"]) or is_everyday_number(text, *m.span("value")):
                continue
            yield Span(*m.span("value"), "SECRET")
            at = m.end("value")
            while (n := NEXT_CODE.match(text, at)) and len(n["value"]) == len(m["value"]):
                at = n.end("value")
                if not is_everyday_number(text, *n.span("value")):
                    yield Span(*n.span("value"), "SECRET")
    for m in LETTER_CODE.finditer(text):
        yield Span(*m.span("value"), "SECRET")
        at = m.end("value")
        while n := NEXT_LETTER_CODE.match(text, at):
            yield Span(*n.span("value"), "SECRET")
            at = n.end("value")


def _secrets(text: str) -> Iterator[Span]:
    for m in KEYS.finditer(text):
        yield Span(m.start(), m.end(), "SECRET")
    yield from _passwords(text)
    yield from _codes(text)
    for m in COMMAND.finditer(text):
        yield Span(*m.span("value"), "SECRET")
    for m in PAIR.finditer(text):
        value = _bare(m["value"])
        if _looks_secret(value) and re.search(r"[^\W\d_]", value):
            yield Span(m.start("value"), m.start("value") + len(value), "SECRET")


def _cells(line: str, separator: str) -> list[tuple[int, int]]:
    """Where each cell of a table row begins and ends. In a CSV file a cell in quotes may hold the separator."""
    cells, start, quoted = [], 0, False
    for i, c in enumerate(line):
        if c == '"' and separator != "|":
            quoted = not quoted
        elif c == separator and not quoted:
            cells.append((start, i))
            start = i + 1
    return [*cells, (start, len(line))]


Cells = list[tuple[str, re.Pattern[str], Check | None]]  # what to look for in a cell: kind, shape and check
HEADINGS = [
    (
        re.compile(rf"(?<![^\W_])(?:{words})(?![^\W_])", re.I),
        (kind, re.compile(rf"(?<![^\W_])(?:{value}){END_OF_VALUE}", re.I), check),
    )
    for kind, words, value, check in NAMED
]
ANY_HEADING = re.compile(rf"{'|'.join(words for _, words, _, _ in NAMED)}|{UNLOCKS}|{CODE}|{PIN}", re.I)


def _under(heading: str, secrets: bool) -> Cells:
    """What to look for in the cells below this heading."""
    if len(heading) > 40 or re.search(r"\d", heading):
        return []
    if secrets and (m := SECRET_HEADING.fullmatch(heading)):
        if m["word"]:
            return [("SECRET", re.compile(r"[^\s\"]\S{4,}[^\s\"]"), _looks_secret)]
        # six digits under "PIN" are an Indian postcode
        return [("SECRET", re.compile(rf"(?<![\w.])\d{{4{'' if 'pin' in heading.lower() else ',8'}}}(?![\w.])"), None)]
    return [cell for words, cell in HEADINGS if words.search(f"{heading}: 0")]


def _columns(text: str) -> Iterator[Span]:
    """What stands in a table or a CSV file under a heading that says what it is."""
    separator, under, at = "", dict[int, Cells](), 0
    for line in text.split("\n"):
        here = next((s for s in "|\t;," if s in line), "")
        if here != separator:
            separator, under = here, {}
        named = here and ANY_HEADING.search(line)
        cells = _cells(line, here) if under or named else []
        for i, (start, end) in enumerate(cells):
            for kind, shape, check in under.get(i, ()):
                for m in shape.finditer(text, at + start, at + end):
                    if (not check or check(m[0])) and not is_everyday_number(text, *m.span()):
                        yield Span(*m.span(), kind)
        if named:
            a_table = here in "|\t" or f"{here} " not in line  # and not a sentence or code with commas
            under = {i: found for i, (a, b) in enumerate(cells) if (found := _under(line[a:b], a_table))} or under
        at += len(line) + 1


def mentioned(text: str) -> set[str]:
    """Kinds of number with a rare shape that this text speaks of."""
    return {kind for kind, (words, _) in RARE.items() if words.search(text)}


def rare(text: str, kinds: Iterable[str]) -> list[Span]:
    """Every number with the rare shape of these kinds, whatever stands next to it."""
    text = text.translate(SAME)
    return [
        Span(*m.span(), kind)
        for kind in kinds
        for m in RARE_SHAPE[kind].finditer(text)
        if not _everyday(_digits(m[0])) and not is_everyday_number(text, *m.span())
    ]


def find(text: str) -> list[Span]:
    """Every fixed-shape personal detail, without overlaps, in order."""
    plain = text.translate(SAME)
    found = list(_secrets(plain))
    for rule in RULES:
        for m in rule.pattern.finditer(plain):
            start, end = m.span("value" if "value" in rule.pattern.groupindex else 0)
            if not rule.fits(plain, start, end):
                continue
            found.append(Span(start, end, rule.kind))
            size = len(_digits(plain[start:end]))
            while rule.another and (n := rule.another.match(plain, end)) and rule.fits(plain, *n.span("value")):
                if 2 * len(_digits(n["value"])) <= size:  # an amount in the next column, not a second account
                    break
                start, end = n.span("value")
                found.append(Span(start, end, rule.kind))
    found += _columns(plain)
    found += rare(plain, mentioned(plain))
    return without_overlaps(found)


def without_overlaps(spans: Iterable[Span]) -> list[Span]:
    """Earlier entries win; a later one that sticks out is trimmed to the part nobody has claimed, never dropped."""
    spans = list(spans)
    claimed = bytearray(max((s.end for s in spans), default=0) + 1)
    kept: list[Span] = []
    for s in spans:
        at = s.start
        while (start := claimed.find(0, at, s.end)) != -1:
            stop = claimed.find(1, start, s.end)
            at = s.end if stop == -1 else stop
            kept.append(Span(start, at, s.kind))
        claimed[s.start : s.end] = b"\x01" * (s.end - s.start)
    return sorted(kept)
