"""Personal details with a fixed shape: found by pattern, confirmed by checksum where one exists.

Names and addresses have no shape and need a model; this module does not claim to find them.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

# Devanagari digits to ASCII, one character for one, so positions in the text stay valid
DIGITS = {ord("०") + i: str(i) for i in range(10)}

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


@dataclass(frozen=True, slots=True, order=True)
class Span:
    start: int
    end: int
    kind: str


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _is_card(text: str) -> bool:
    d = _digits(text)
    return 13 <= len(d) <= 19 and len(set(d)) > 1 and luhn(d) == 0


SEP = r"[ \-\u2013.]?"
UPI_HOSTS = (
    "ybl|ibl|axl|upi|paytm|ptyes|ptaxis|pthdfc|ptsbi|okaxis|okhdfcbank|okicici|oksbi|apl|yapl|rapl|sbi|hdfcbank|icici|"
    "axisbank|kotak|barodampay|pnb|cnrb|idfcbank|indus|federal|airtel|freecharge|jupiteraxis|waaxis|wahdfcbank|waicici|"
    "wasbi|superyes|slice|fam|yesg|yespay|unionbank|unionbankofindia|dbs|hsbc|citi|postbank|jio|naviaxis|tapicici|timecosmos"
)

# Lengths are bounded so that hostile text can't make a pattern re-read the same characters over and over.
# Order matters: where two rules claim the same characters, the earlier one names them.
RULES: list[tuple[str, re.Pattern[str], Callable[[str], bool] | None]] = [
    ("EMAIL", re.compile(r"[\w.+\-]{1,64}+@[\w\-]{1,63}+(?:\.[\w\-]{1,63}+){1,8}"), None),
    ("GSTIN", re.compile(r"(?<!\w)\d{2}[A-Z]{5}\d{4}[A-Z][A-Z\d]Z[A-Z\d](?!\w)", re.I), None),
    ("PAN", re.compile(r"(?<!\w)[A-Z]{3}[ABCFGHJLPT][A-Z][ \-]?\d{4}[ \-]?[A-Z](?!\w)", re.I), None),
    ("CARD", re.compile(rf"(?<!\w)(?<!\d\.)\d(?:{SEP}\d){{12,18}}(?!\w)"), _is_card),
    (
        "AADHAAR",
        re.compile(rf"(?<!\w)(?<!\d\.)[2-9]\d{{3}}{SEP}\d{{4}}{SEP}\d{{4}}(?!\w)"),
        lambda t: verhoeff(_digits(t)) == 0,
    ),
    ("UPI", re.compile(rf"(?<!\w)(?<!\d\.)[\w.\-]{{2,64}}@(?:{UPI_HOSTS})(?![\w@]|\.\w)", re.I), None),
    ("PHONE", re.compile(rf"(?<!\w)(?<!\d\.)(?:(?:\+|00)91{SEP}|0|91[ \-])?\(?[6-9]\d(?:[ \-]?\d){{8}}(?!\w)"), None),
    ("PHONE", re.compile(r"(?<!\w)(?<!\d\.)(?:\+91[ \-]?|0)\(?\d{2,4}\)?[ \-]\d{3,4}[ \-]?\d{4}(?!\w)"), None),
    ("IFSC", re.compile(r"(?<!\w)[A-Z]{4}0[A-Z\d]{6}(?!\w)", re.I), lambda t: any(c.isdigit() for c in t[5:])),
    ("VEHICLE", re.compile(r"(?<!\w)[A-Z]{2}[ \-]?\d{1,2}[ \-]?[A-Z]{1,3}[ \-]?\d{4}(?!\w)", re.I), None),
    ("PASSPORT", re.compile(r"(?<=passport)(?:\s+(?:no\.?|number|is|:))*\s*([A-Z]\d{7})(?!\w)", re.I), None),
]
STATES = set(
    "AN AP AR AS BR BH CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD OR PB PY RJ SK TN TR TS TG UK UA UP WB".split()  # noqa: E501
)

# Something that unlocks an account is dropped whole, never replaced with a stand-in.
SECRETS = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"
    r"|\beyJ[\w\-]{8,}\.[\w\-]{8,}\.[\w\-]*"
    r"|\b(?:sk|pk|rk|gsk|hf|ghp|gho|ghs|glpat|xox[abps]|AKIA|AIza|dk)[\-_]?[A-Za-z0-9_\-]{16,}"
    r"|(?i:\b(?:password|passwd|pwd|secret|api[ _\-]?key|otp|cvv|pin)\b\s*(?:is|hai|=|:)\s*)[^\s,;]{3,}",
    re.S,
)


def find(text: str) -> list[Span]:
    """Every fixed-shape personal detail, without overlaps, in order."""
    plain = text.translate(DIGITS)
    found = [Span(m.start(), m.end(), "SECRET") for m in SECRETS.finditer(plain)]
    for kind, pattern, check in RULES:
        for m in pattern.finditer(plain):
            group = 1 if pattern.groups else 0
            value = m.group(group)
            if check and not check(value):
                continue
            if kind == "VEHICLE" and value[:2].upper() not in STATES:
                continue
            found.append(Span(m.start(group), m.end(group), kind))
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
