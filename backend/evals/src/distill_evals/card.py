"""The evidence card (P7): everything a person needs to say yes or no to one candidate, on one page.

A card can't be made without an experiment announced in the ledger before its result, and each number names the file it
came from. Its hash covers all of it. A person approves that hash, so changing one number afterwards undoes the
approval.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from distill_evals.decide import Decision, Rule
from distill_evals.ledger import Entry

FAILURES_SHOWN = 20


class NotReady(ValueError):
    """The card may not be made, or may not be approved."""


@dataclass(frozen=True, slots=True)
class Number:
    """A measured value for both models and where it can be looked up."""

    student: float | None
    original: float | None
    unit: str
    source: str  # a file in the repo or a Kaggle run


def make(
    *,
    slice_id: str,
    student: str,
    original: str,
    announced: Entry,
    measured_at: str,
    rule: Rule,
    decision: Decision,
    numbers: Mapping[str, Number],
    evidence: Sequence[str],
    failures: Sequence[Mapping[str, Any]],
    caveats: Sequence[str],
) -> dict[str, Any]:
    """`measured_at` is when the goldens were run (UTC, as the ledger writes it). `failures` are the goldens where the
    student did worse, all of them; the card shows the first ones and says how many there are."""
    if announced.kind != "preregister":
        raise NotReady(f"entry {announced.seq} of the ledger announces nothing")
    if announced.at >= measured_at:
        raise NotReady("the experiment was announced after it was measured")
    if not evidence or any(not n.source for n in numbers.values()):
        raise NotReady("a number without a source can't be checked")
    card: dict[str, Any] = {
        "slice": slice_id,
        "student": student,
        "original": original,
        "announced": {"entry": announced.seq, "at": announced.at, "hash": announced.hash, **announced.body},
        "measured_at": measured_at,
        "rule": asdict(rule),
        "answer": decision.answer,
        "quality": asdict(decision.quality),
        "gates": [asdict(g) for g in decision.gates],
        "more_goldens": decision.more_goldens,
        "numbers": {k: asdict(n) for k, n in numbers.items()},
        "evidence": list(evidence),
        "failures": {"count": len(failures), "shown": [dict(f) for f in failures[:FAILURES_SHOWN]]},
        "caveats": list(caveats),
    }
    kept: dict[str, Any] = json.loads(json.dumps(card, allow_nan=False))  # as it will be read back
    return kept | {"hash": digest(kept)}


def digest(card: Mapping[str, Any]) -> str:
    body = {k: v for k, v in card.items() if k != "hash"}
    text = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def approvable(card: Mapping[str, Any]) -> str:
    """The hash a person may approve. Refuses a card that was changed or whose answer isn't `promote`."""
    if card.get("hash") != digest(card):
        raise NotReady("the card was changed after it was made")
    if card["answer"] != "promote" or not card["gates"] or any(g["ok"] is not True for g in card["gates"]):
        raise NotReady(f"the answer is {card['answer']}, so there is nothing to approve")
    return str(card["hash"])
