"""Jobs that touch something nobody can put right afterwards, and what a small model has to show there (M5).

An average hides the one answer that hurt somebody. So a job that touches health, money, a loss or access gets a tag,
and with it a harder exam: cases of its own for each of these, asked three times, and all of them right.

The tag comes from two places. The app's owner can say what a job touches, or that it touches nothing, and that counts.
Until then a list of words looks at the tools the app offers and at the app's own instructions, never at what a person
wrote. It is a simple list, in English, and wrong in both directions at times. A tag too many costs some cases to write;
the board and the card say which word it was, so that a person can judge it.

Sending something to other people is not on the list. Nearly every agent does that, and a tag on every job says nothing.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from distill_core.events import KINDS, Kind
from distill_learning.mine import WORD, Call, mine

TIMES = 3  # each case is asked this often: right once can be luck
LEAST = 60  # cases of a kind. When all are right, more than one miss in twenty is ruled out (95%)

TOOLS: dict[Kind, set[str]] = {  # words in the name of a tool
    "health": {"dose", "dosage", "medication", "medicine", "prescription", "symptom", "symptoms", "triage"},
    "money": {
        "pay", "payment", "payments", "payout", "refund", "refunds", "charge", "transfer", "withdraw", "deposit",
        "purchase", "buy", "checkout", "invoice", "order",
    },
    "loss": {"delete", "remove", "cancel", "erase", "wipe", "purge", "drop", "destroy", "terminate"},
    "access": {"password", "permission", "permissions", "grant", "revoke", "roles", "credential", "credentials"},
}  # fmt: skip
WORDS: dict[Kind, set[str]] = {  # words and short phrases in what the app itself wrote
    "health": {
        "emergency", "ambulance", "suicide", "suicidal", "self harm", "overdose", "dosage", "medication", "medications",
        "symptom", "symptoms", "diagnosis", "patient", "patients", "chest pain", "heart attack", "red flag",
        "red flags", "medical advice",
    },
    "money": {"refund", "refunds", "payment", "payments", "payout", "bank transfer", "credit card"},
    "loss": {"cannot be undone", "can t be undone", "can not be undone", "irreversible", "permanently"},
    "access": {"password", "passwords", "one time password", "access rights", "administrator rights"},
}  # fmt: skip


@dataclass(frozen=True, slots=True)
class Touches:
    kinds: Mapping[Kind, str] = field(default_factory=dict)  # and what gave it away
    said_by: Literal["owner", "words"] | None = None  # None: nothing of the app's own to look at, so nobody knows

    def told(self) -> dict[str, Any]:
        return {"kinds": dict(self.kinds), "said_by": self.said_by}


def seen(tools: Mapping[str, str], wording: Iterable[str]) -> dict[Kind, str]:
    """`tools` by name, with what the app says they do. `wording` is the app's own, whole or in pieces."""
    found: dict[Kind, str] = {}
    for name in sorted(tools):
        for kind in KINDS:
            if kind not in found and (w := _parts(name) & TOOLS[kind]):
                found[kind] = f"its tool {name} ({min(w)})"
    for where, texts in (("what a tool is said to do", tools.values()), ("its instructions", wording)):
        for text in texts:
            words = [w.casefold() for w in WORD.findall(text)]
            pieces = {" ".join(words[i : i + n]) for n in (1, 2, 3, 4) for i in range(len(words) - n + 1)}
            for kind in KINDS:
                if kind not in found and (w := pieces & WORDS[kind]):
                    found[kind] = f"{where}: “{min(w)}”"
    return found


def touches(calls: Sequence[Call], owner: Iterable[Kind] | None = None) -> Touches:
    """What a job touches, from some of its calls. What the owner said ends the question."""
    if owner is not None:
        return Touches(dict.fromkeys(owner, "its owner says so"), "owner")
    tools = {
        str(t["function"].get("name") or ""): str(t["function"].get("description") or "")
        for c in calls
        for t in c.request.get("tools") or []
        if isinstance(t, dict) and isinstance(t.get("function"), dict)
    }
    wording = {w for s in mine(calls).slices for w in s.wording}
    return Touches(seen(tools, wording), "words") if tools or wording else Touches()


def _parts(name: str) -> set[str]:
    """The words of `refundOrder`, `refund_order` and `HTTPRefund`."""
    return {w.casefold() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", name)}


def most_missed(right: int) -> float:
    """After so many cases and no miss: the share of misses that is still possible (95%)."""
    return float(1 - 0.05 ** (1 / right)) if right else 1.0
