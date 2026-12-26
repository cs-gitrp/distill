"""Whether the goldens may be opened for one trained model. They are read once, so this is asked first.

The jobs that read goldens ask it at their very start, before a card is paid for, of the ledger as it is on GitHub: a
plan written afterwards can't be there. `make_card.py` checks the same things again.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from distill_evals.ledger import Entry, problems

AS_TRAINED = "as trained"
PACKED = "packed to 4 bits"  # a candidate of its own, with a plan of its own


class Closed(ValueError):
    """The goldens stay closed, and why."""


def plan_for(ledger: Sequence[Entry], dataset: str, model: Mapping[str, Any], copy: str = AS_TRAINED) -> Entry:
    """The one announced experiment this model belongs to that has no result yet."""
    if found := problems(list(ledger)):
        raise Closed(f"the ledger is broken: {found[0]}")
    if model.get("dataset") != dataset:
        raise Closed("the model was trained on other data")
    over = {e.body["of"] for e in ledger if e.kind == "result"}
    plans = [e for e in ledger if e.kind == "preregister" and e.seq not in over and e.body.get("dataset") == dataset]
    plans = [e for e in plans if e.body.get("copy", AS_TRAINED) == copy]
    if len(plans) != 1:
        raise Closed(f"{len(plans)} open plans in the ledger for this data and a model {copy}: there has to be one")
    return plans[0]


def good_enough(plan: Mapping[str, Any], model: Mapping[str, Any], dev: Mapping[str, Any]) -> None:
    """The announced stop: a student that finds the exact answer less often than the raw question does, on the
    development questions, never gets to see the goldens. `dev` is rewrite_score.py's summary of those."""
    if dev.get("part") != "dev" or dev.get("dataset") != plan["dataset"]:
        raise Closed("that is not how this data's development questions went")
    if not model.get("dev_answers") or dev.get("answers", {}).get("student") != model["dev_answers"]:
        raise Closed("the development scores are those of another model")
    by = dev["all"][f"in_first_{plan['places']}"]
    if by["student"] < by["raw"]:
        raise Closed(
            f"the plan stops here: in development the student finds the exact answer in {by['student']:.1%}, "
            f"the raw question in {by['raw']:.1%}. The result is `stopped`"
        )
