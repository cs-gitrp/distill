"""Which of tau2's telecom tasks may be played for what (ADR-0028).

Its generator breaks a customer's phone and account in several ways at once and names a task after that:
`[mms_issue]airplane_mode_on|unseat_sim_card[PERSONA:Hard]`. Two tasks are the same trouble if the same things are
broken, whoever the customer is. The exam's troubles are never learnt from and never tried before the exam.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass

PRACTICE = 20
NAME = re.compile(r"\[(\w+)\]([^\[\]]+)(?:\[PERSONA:(\w+)\])?")


@dataclass(frozen=True, slots=True)
class Trouble:
    kind: str
    faults: frozenset[str]


def trouble(task: str) -> Trouble:
    if not (m := NAME.fullmatch(task)):
        raise ValueError(f"not the name of a telecom task: {task!r}")
    return Trouble(m[1], frozenset(m[2].split("|")))


def practice(generated: Iterable[str], train: Sequence[str], exam: Sequence[str], many: int = PRACTICE) -> list[str]:
    """Tasks for the choices before the exam: troubles that are neither taught nor examined, as many of each kind and
    with as many faults as there are among the training tasks. Which ones is decided by a hash of their names."""
    if not 0 < many <= len(train):
        raise ValueError(f"between 1 and {len(train)} tasks can be drawn like the training tasks")
    taken = {trouble(t) for t in (*train, *exam)}
    free = {t: trouble(t) for t in set(generated)}
    like = sorted(train, key=lambda t: (trouble(t).kind, len(trouble(t).faults), t))
    drawn: list[str] = []
    for i in range(many):
        model = trouble(like[(2 * i + 1) * len(like) // (2 * many)])  # evenly spread over the sorted list
        fit = [t for t, x in free.items() if x.kind == model.kind and x not in taken]
        if not fit:
            raise ValueError(f"no {model.kind} is left to practise on")
        best = min(fit, key=lambda t: (abs(len(free[t].faults) - len(model.faults)), _hash(t)))
        taken.add(free[best])
        drawn.append(best)
    return drawn


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def tasks_for(part: str, splits: Mapping[str, Sequence[str]], generated: Iterable[str]) -> list[str]:
    """The tasks of one part: `train`, `practice` or `exam`. The first two never share a trouble with the exam."""
    train, exam = splits["train"], splits["test"]
    if part == "exam":
        return list(exam)
    tasks = list(train) if part == "train" else practice(generated, train, exam) if part == "practice" else None
    if tasks is None:
        raise ValueError(f"no such part: {part!r}")
    refuse_exam(tasks, {code(t) for t in exam})
    return tasks


def code(task: str) -> str:
    """A trouble's fingerprint. `evals/exclusions/tau2/telecom.json` holds those of the exam (C8)."""
    t = trouble(task)
    return _hash("|".join([t.kind, *sorted(t.faults)]))[:16]


def refuse_exam(tasks: Iterable[str], codes: Collection[str]) -> None:
    """Whoever learns or chooses calls this with the tasks it is about to use, and the exam's fingerprints."""
    if not codes:
        raise ValueError("no exam is registered, so nothing could be caught")
    if found := sum(code(t) in codes for t in tasks):
        raise ValueError(f"{found} of these tasks are in the exam")
