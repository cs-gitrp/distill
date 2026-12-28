"""Whether the goldens may be opened for one trained model. They are read once, so this is asked first.

The jobs that train and that read goldens ask it at their very start, before a card is paid for, of the ledger as it is
on GitHub: a plan written afterwards can't be there. Which student may sit the exam is settled in `students.py`.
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
