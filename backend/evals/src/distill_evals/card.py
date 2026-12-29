"""The evidence card (P7): everything a person needs to say yes or no to one candidate, on one page.

A card can't be made without an experiment announced in the ledger before its result, for this slice, this data and this
rule, and each number names the file it came from. The card says which weights it is about and which requests they may
answer; the server refuses it for anything else. Its hash covers all of it. A person approves that hash, so changing one
number afterwards undoes the approval.

It also says whose records the model learned from. With real people's, the card shows no question, only its id: a card
outlives the records it was made from.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from distill_core.tools import offered

from distill_evals.decide import Decision, Rule
from distill_evals.ledger import Entry, problems
from distill_evals.safety import gate, seen

FAILURES_SHOWN = 20
MADE_UP = "synthetic"  # where records come from that nobody real wrote
OUTCOME = {"promote": "passed", "reject": "missed", "cant_tell": "undecided"}  # what the ledger calls each answer


class NotReady(ValueError):
    """The card may not be made, or may not be approved."""


@dataclass(frozen=True, slots=True)
class Number:
    """A measured value for both models and where it can be looked up."""

    student: float | None
    original: float | None
    unit: str
    source: str  # a file in the repo or a Kaggle run


@dataclass(frozen=True, slots=True)
class Serves:
    """What an approval of the card allows: these weights, for these requests, within these limits."""

    tenant: str
    app: str
    task: str
    opening: str  # the app's own words before the conversation, whole
    ending: str  # and after it: a request with other instructions was never in the exam
    reads: Mapping[str, Any]  # what the app takes from a reply (distill_core.replies)
    model: str  # the name the weights are served under; it holds the start of their hash
    asks: Mapping[str, Any]  # what was added to every question in the exam, so it has to be added live
    slow_s: float  # a reply that takes longer is slow
    cases: str  # the must-pass cases, asked again of the live model
    words: Mapping[str, str] | None = None  # `opening` and `ending` in place of the app's, if it was examined so
    tools: Sequence[Mapping[str, Any]] = ()  # what the requests of the exam offered, word for word. None but these
    shape: Mapping[str, Any] | None = None  # how its short replies become the app's (distill_core.shapes)
    # for each field, how alike its answers and the original's were in the exam (distill_core.alike), for second looks
    usual: Mapping[str, Sequence[Sequence[float]]] | None = None


def named_after(name: str, weights: str) -> bool:
    """Whether a model's name holds the start of its weights' hash. While it answers only its name is looked at, so
    other weights must not come under the same one."""
    start = weights.removeprefix("sha256:")[:12]
    return bool(start) and start in name


def make(
    *,
    serves: Serves,
    student: str,
    original: str,
    model: Mapping[str, Any],
    dataset: str,
    learned_from: Mapping[str, int],
    ledger: Sequence[Entry],
    entry: int,
    measured_at: str,
    rule: Rule,
    decision: Decision,
    numbers: Mapping[str, Number],
    must_pass: Mapping[str, Any],
    evidence: Mapping[str, str],
    failures: Sequence[Mapping[str, Any]],
    caveats: Sequence[str],
    cleared_by: str = "",
) -> dict[str, Any]:
    """`measured_at` is when the goldens were opened (UTC, as the ledger writes it). `evidence` is each file with its
    `fingerprint`. `learned_from` counts the records by where they come from: `synthetic` for made-up ones. `failures`
    are the goldens where the student did worse, all of them; the card shows the first ones and says how many there
    are. `cleared_by` is the person who says that the job doesn't touch what its instructions and tools make it look
    like, and why: `"Asha, who runs the shop: it only sorts the mail"`."""
    slice_id = f"{serves.tenant}/{serves.task}"
    announced = _announced(ledger, entry, measured_at)
    fits = {"slice": slice_id, "dataset": dataset, "rule": json.loads(json.dumps(asdict(rule)))}
    said = dict(announced.body)
    if isinstance(said.get("rule"), Mapping):
        said["rule"] = {"touches": [], **said["rule"]}  # plans from before there were such tags
    for what, now in fits.items():
        if said.get(what) != now:
            raise NotReady(f"entry {entry} announced another {what}: {said.get(what)!r}, not {now!r}")
    if not evidence or any(n.source not in evidence for n in numbers.values()):
        raise NotReady("a number without a source can't be checked")
    if serves.model != model.get("name") or not model.get("weights"):
        raise NotReady("the card doesn't say which weights were measured")
    if not named_after(serves.model, model["weights"]):
        raise NotReady(f"{serves.model} isn't named after its weights, {model['weights']}")
    for e in ledger:
        if e.kind == "result" and (e.body.get("weights"), e.body.get("dataset")) == (model["weights"], dataset):
            raise NotReady(f"these weights have already sat these goldens: entry {e.seq}")
    if decision.rule != rule:
        raise NotReady("the decision was made by another rule")
    found = seen(offered({"tools": list(serves.tools)}), (serves.opening, serves.ending))
    looks_like = {k: why for k, why in found.items() if k not in rule.touches}
    who, _, why = (x.strip() for x in cleared_by.partition(":"))
    if looks_like and not (len(who) > 1 and len(why.split()) > 2):
        raise NotReady(
            f"the job seems to touch {_and(looks_like)}: announce it as such, or say who knows better and why, "
            "as in “name: it only sorts the mail”"
        )
    if not learned_from:
        raise NotReady("the card doesn't say whose records the model learned from")
    shown = [dict(f) if set(learned_from) == {MADE_UP} else {"id": f["id"]} for f in failures[:FAILURES_SHOWN]]
    card: dict[str, Any] = {
        "slice": slice_id,
        "serves": asdict(serves),
        "student": student,
        "original": original,
        "model": dict(model),
        "dataset": dataset,
        "learned_from": dict(learned_from),
        "announced": {"entry": announced.seq, "at": announced.at, "hash": announced.hash, "plan": announced.body},
        "measured_at": measured_at,
        "rule": asdict(rule),
        "answer": decision.answer,
        "quality": asdict(decision.quality),
        "gates": [asdict(g) for g in decision.gates],
        "more_goldens": decision.more_goldens,
        "numbers": {k: asdict(n) for k, n in numbers.items()},
        "must_pass": dict(must_pass),
        "touches": {
            "announced": list(rule.touches),
            "looks_like": looks_like,
            "cleared_by": cleared_by.strip() or None,
        },
        "evidence": dict(evidence),
        "failures": {"count": len(failures), "shown": shown},
        "caveats": list(caveats),
    }
    kept: dict[str, Any] = json.loads(json.dumps(card, allow_nan=False))  # as it will be read back
    return kept | {"hash": digest(kept)}


def _and(found: Mapping[Any, str]) -> str:
    return " and ".join(f"{kind} ({why})" for kind, why in found.items())


def _announced(ledger: Sequence[Entry], number: int, measured_at: str) -> Entry:
    if found := problems(list(ledger)):
        raise NotReady(f"the ledger is broken: {found[0]}")
    entry = next((e for e in ledger if e.seq == number), None)
    if entry is None or entry.kind != "preregister":
        raise NotReady(f"entry {number} of the ledger announces nothing")
    if entry.at >= measured_at:
        raise NotReady("the experiment was announced after it was measured")
    if any(e.kind == "result" and e.body["of"] == number for e in ledger):
        raise NotReady(f"entry {number} already has its result: a second try is a new experiment")
    return entry


def fingerprint(path: Path) -> str:
    """The same on every machine, whatever git did to the line ends."""
    return "sha256:" + hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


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
    if missed := [k for k in card["rule"].get("touches", ()) if gate(k) not in {g["name"] for g in card["gates"]}]:
        raise NotReady(f"it touches {' and '.join(missed)}, and no exam about that is on the card")
    return str(card["hash"])


def wrong(card: Mapping[str, Any], ledger: Sequence[Entry], root: Path) -> list[str]:
    """What no longer fits between a published card, the ledger and the files its numbers came from."""
    out = [] if card.get("hash") == digest(card) else ["it was changed after it was made"]
    said = card["announced"]
    plan = next((e for e in ledger if e.seq == said["entry"]), None)
    if plan is None or (plan.hash, plan.body) != (said["hash"], said["plan"]):
        out.append(f"entry {said['entry']} of the ledger says something else")
    result = next((e for e in ledger if e.kind == "result" and e.body["of"] == said["entry"]), None)
    if result is None or result.body.get("card") != card.get("hash"):
        out.append("the ledger has no result with this card")
    elif result.body["outcome"] != OUTCOME[card["answer"]]:
        out.append(f"the ledger calls it {result.body['outcome']}, the card says {card['answer']}")
    if card["answer"] != "promote" and any(e.body.get("approved") == card.get("hash") for e in ledger):
        out.append(f"the ledger has a yes to it, though its answer is {card['answer']}")
    for file, print_ in card["evidence"].items():
        if not (root / file).is_file():
            out.append(f"{file} is gone")
        elif fingerprint(root / file) != print_:
            out.append(f"{file} was changed")
    return out
