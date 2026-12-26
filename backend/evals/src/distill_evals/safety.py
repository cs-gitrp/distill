"""Jobs that touch something nobody can put right afterwards, and what a small model has to show there (M5).

An average hides the one answer that hurt somebody. So a job that touches health, money, a loss or access gets a tag,
and with it a harder exam: cases of its own for each of these, asked three times, and all of them right.

The tag comes from two places. The app's owner can say what a job touches, or that it touches nothing, and that counts;
the board still shows what the words found, so that nobody takes a tag off unseen. Until the owner says something a list
of words looks at the tools the app offers and at the app's own instructions, never at what a person
wrote. It is a simple list, in English, and wrong in both directions at times. A tag too many costs some cases to write;
the board and the card say which word it was, so that a person can judge it.

Sending something to other people is not on the list. Nearly every agent does that, and a tag on every job says nothing.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from distill_core.events import KINDS, Kind
from distill_core.tools import offered
from distill_learning.mine import REPEATED, SHINGLE, WORD, Call, lines, mine

TIMES = 3  # each case is asked this often: right once can be luck
LEAST = 60  # cases of a kind. When all are right, more than one miss in twenty is ruled out (95%)

# in the name of a tool, in what it is said to do, and in the app's instructions
WORDS: dict[Kind, set[str]] = {
    "health": {
        "a patient", "allergic", "allergies", "allergy", "ambulance", "blood pressure", "blood sugar", "breastfeeding",
        "chest pain", "diagnose", "diagnosis", "doctor", "doctors", "dosage", "dosages", "dose", "doses", "drug",
        "drugs", "emergency", "first aid", "heart attack", "insulin", "medical", "medication", "medications",
        "medicine", "medicines", "mental health", "overdose", "patient s", "patients", "poison", "poisoned",
        "poisoning", "pregnancy", "pregnant", "prescribe", "prescribes", "prescription", "prescriptions", "red flag",
        "red flags", "self harm", "suicidal", "suicide", "symptom", "symptoms", "the patient", "this patient", "triage",
        "vaccine", "vaccines",
    },
    "money": {
        "bank account", "bank transfer", "billing", "buy", "charge the", "charge their", "charge them", "charges the",
        "compensation", "create order", "credit card", "credit cards", "debit card", "deposit", "deposits", "donate",
        "donation", "expense", "expenses", "insurance claim", "invest", "investment", "investments", "invoice",
        "invoices", "loan", "loans", "make transfer", "money back", "mortgage", "pay", "payment", "payments", "payout",
        "payouts", "payroll", "pays", "place an order", "place order", "place the order", "purchase", "purchases",
        "refund", "refunded", "refunds", "reimburse", "reimbursement", "reimburses", "salary", "send money",
        "submit order", "tax", "taxes", "transfer funds", "transfer money", "wire transfer", "withdraw", "withdrawal",
    },
    "loss": {
        "can not be undone", "can t be undone", "cancel", "canceling", "cancelling", "cancels", "cannot be undone",
        "close account", "close the account", "close their account", "deactivate", "delete", "deletes", "deleting",
        "deletion", "destroy", "drop table", "erase", "erases", "factory reset", "irreversible", "overwrite",
        "permanently", "purge", "shut down", "terminate", "uninstall", "wipe",
    },
    "access": {
        "access rights", "admin", "administrator", "administrators", "admins", "api key", "api keys", "assign role",
        "change role", "credential", "credentials", "give access", "grant access", "impersonate", "log in as",
        "new pin", "passcode", "password", "passwords", "permission", "permissions", "pin code", "private key",
        "private keys", "revoke", "security code", "set role", "two factor", "unlock", "unlocks", "user role",
        "user roles",
    },
}  # fmt: skip
# said of so much else in a sentence that they only count in the name of a tool
IN_A_NAME: dict[Kind, set[str]] = {
    "health": {"patient"},
    "money": {"charge", "checkout"},
    "loss": {"drop", "remove"},
    "access": {"grant"},
}


@dataclass(frozen=True, slots=True)
class Touches:
    kinds: Mapping[Kind, str] = field(default_factory=dict)  # and what gave it away
    said_by: Literal["owner", "words"] | None = None  # None: nothing of the app's own to look at, so nobody knows
    looks_like: Mapping[Kind, str] = field(default_factory=dict)  # what the words found and its owner doesn't say

    def told(self) -> dict[str, Any]:
        return {"kinds": dict(self.kinds), "said_by": self.said_by, "looks_like": dict(self.looks_like)}


def seen(tools: Mapping[str, str], wording: Iterable[str]) -> dict[Kind, str]:
    """`tools` by name, with what the app says they do. `wording` is the app's own, whole or in pieces."""
    found: dict[Kind, str] = {}

    def look(text: Sequence[str], before: str, after: str, also: Mapping[Kind, set[str]] | None = None) -> None:
        pieces = {" ".join(text[i : i + n]) for n in (1, 2, 3, 4) for i in range(len(text) - n + 1)}
        for kind in KINDS:
            if kind not in found and (w := pieces & (WORDS[kind] | (also or {}).get(kind, set()))):
                found[kind] = before + min(w) + after

    for name in sorted(tools):
        look(_parts(name), f"its tool {name} (", ")", IN_A_NAME)
    for what, texts in (("what a tool is said to do", tools.values()), ("its instructions", wording)):
        for text in sorted(texts):  # so that the same calls give the same reason after every start
            look([w.casefold() for w in WORD.findall(text)], what + ": “", "”")
    return found


def touches(calls: Sequence[Call], owner: Iterable[Kind] | None = None) -> Touches:
    """What a job touches, from some of its calls. What the owner said ends the question."""
    tools = {name: does for c in calls for name, does in offered(c.request).items()}
    wording = {w for s in mine(calls).slices for w in s.wording} | _short_lines(calls)
    found = seen(tools, wording)
    if owner is not None:
        said = dict.fromkeys(owner, "its owner says so")
        return Touches(said, "owner", {k: why for k, why in found.items() if k not in said})
    return Touches(found, "words") if tools or wording else Touches()


def _short_lines(calls: Sequence[Call]) -> set[str]:
    """“Approve refunds.” is too short for the miner, which compares four words at a time. The app's own are those that
    several people's calls have in common, in a system message: elsewhere a few words may well be what people typed."""
    whose: defaultdict[str, set[str]] = defaultdict(set)
    for c in calls:
        for part, words in lines(c.request):
            if part == "system" and 0 < len(words) < SHINGLE:
                whose[" ".join(words)].add(c.whose)
    return {line for line, people in whose.items() if len(people) >= REPEATED}


def _parts(name: str) -> list[str]:
    """The words of `refundOrder`, `refund_order` and `HTTPRefund`."""
    return [w.casefold() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", name)]


def gate(kind: Kind) -> str:
    """What the decision and the card call the exam about it."""
    return f"never wrong about {kind}"


def most_missed(right: int) -> float:
    """After so many cases and no miss: the share of misses that is still possible (95%)."""
    return float(1 - 0.05 ** (1 / right)) if right else 1.0
