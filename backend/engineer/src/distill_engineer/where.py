"""How far a job has come, read from the steps of its run, and what may be done next.

The order of things is a matter of rules, not of opinion, so it is worked out here and nowhere else: the harness refuses
whatever isn't on this list, and whoever chooses is only asked when there is something to choose.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

from distill_evals.safety import LEAST

from distill_engineer.shapes import (
    EXAM_H,
    STUDENTS,
    Announced,
    Data,
    Exam,
    Facts,
    Reason,
    Recipe,
    Scored,
    Trained,
    Verdict,
)

MOST_TRIES = 6  # trainings per announcement (TRD §9.2)
HOPE = 0.10  # below this chance of passing, the goldens stay closed
ENDS_A_JOB: tuple[Reason, ...] = ("no_text", "text_waits", "too_few", "cheaper_as_it_is")  # of the board's obstacles
Broke = Literal["out_of_memory", "diverged", "ran_out_of_time"]
BROKE: tuple[Broke, ...] = ("out_of_memory", "diverged", "ran_out_of_time")  # the recipe's fault; anything else isn't
USED = "goldens_used"
CLOSED = "goldens_stayed_closed"  # why an exam failed, when the lab knows for sure that it never read them
NEVER_BEGAN = ("proposed", "asked", "allowed", "denied", "unusable")


@dataclass(frozen=True, slots=True)
class Try:
    recipe: Recipe
    trained: Trained | None = None
    broke: str = ""
    scored: Scored | None = None


@dataclass(frozen=True, slots=True)
class Where:
    even_if_cheaper: bool = False  # the owner wants to know anyway
    facts: Facts | None = None
    data: Data | None = None
    exam: Exam | None = None
    entry: int | None = None  # of the announcement
    used: bool = False  # its goldens were announced before
    tries: tuple[Try, ...] = ()
    trainings: int = 0  # that began: some are lost with their machine, and nobody tried anything by them
    sat: str = ""  # the model that sat the exam
    opened: bool = False  # the goldens, or they may be: an exam began, and nobody knows for sure that it didn't
    left: float | None = None  # hours of a card for this job, if somebody counted them
    verdict: Verdict | None = None
    shown: bool = False
    dropped: str = ""

    @property
    def best(self) -> Try | None:
        """The one that would sit the exam: the best in development, the quicker one if two are as good. None when
        there is no hope for it, or it is worse than before its training."""
        scored = [(t, t.scored, t.trained) for t in self.tries if t.scored and t.trained]
        best, s, _ = max(scored, key=lambda x: (x[1].student, -x[2].hours), default=(None, None, None))
        return best if s and s.student >= s.raw and s.chance >= HOPE else None

    @property
    def starved(self) -> bool:
        """No hours for the smallest training and the exam after it."""
        if self.left is None or not self.data:
            return False
        return Recipe(student=STUDENTS[0], epochs=1).hours(self.data.train) + EXAM_H > self.left

    @property
    def over(self) -> bool:
        if self.verdict:
            return self.shown or self.verdict.answer != "promote"
        return bool(self.dropped)


def read(inputs: Mapping[str, Any], steps: Iterable[Mapping[str, Any]], left: float | None = None) -> Where:
    """`steps` as a planner sees them: action, args, how it ended, and what it brought."""
    w = Where(even_if_cheaper=bool(inputs.get("even_if_cheaper")), left=left)
    for s in steps:
        action, args, ended, result = s["action"], s["args"], s["ended"], s.get("result") or {}
        if action == "train" and ended == "failed" and s.get("why") in BROKE:
            w = replace(w, tries=(*w.tries, Try(Recipe(**args["recipe"]), broke=s["why"])))
        if action == "announce" and ended == "failed" and s.get("why") == USED:
            w = replace(w, used=True)
        if action == "train" and ended not in NEVER_BEGAN:
            w = replace(w, trainings=w.trainings + 1)
        if action == "sit_the_exam" and ended not in NEVER_BEGAN and s.get("why") != CLOSED:
            w = replace(w, opened=True)
        if ended != "done":
            continue
        match action:
            case "look_at_job":
                w = replace(w, facts=Facts(**result))
            case "prepare_data":
                w = replace(w, data=Data(**result))
            case "try_the_exam":
                w = replace(w, exam=Exam(**result))
            case "announce":
                w = replace(w, entry=Announced(**result).entry)
            case "train":
                w = replace(w, tries=(*w.tries, Try(Recipe(**args["recipe"]), trained=Trained(**result))))
            case "score":
                scored = Scored(**result)
                tries = [replace(t, scored=scored) if _name(t) == scored.model else t for t in w.tries]
                w = replace(w, tries=tuple(tries))
            case "sit_the_exam":
                w = replace(w, sat=args["model"])
            case "make_card":
                w = replace(w, verdict=Verdict(**result))
            case "show_card":
                w = replace(w, shown=True)
            case "drop_job":
                w = replace(w, dropped=args["reason"])
    return w


def _name(t: Try) -> str:
    return t.trained.model if t.trained else ""


def reasons(w: Where) -> list[Reason]:
    """What a job may be given up for now. Only what is true."""
    if w.sat or w.over or not w.facts:
        return []
    if w.opened:
        return ["exam_broke"]  # and nothing else is still true: what went before was good enough to open them
    f = w.facts
    found: list[Reason] = [
        r for r in ENDS_A_JOB if r in f.in_the_way and not (r == "cheaper_as_it_is" and w.even_if_cheaper)
    ]
    if not f.may_teach:
        found.append("may_not_teach")
    if any(f.safety_cases.get(kind, 0) < LEAST for kind in f.touches):
        found.append("no_safety_cases")
    if w.data and w.data.goldens < w.data.goldens_needed:
        found.append("too_few_goldens")
    if w.used:
        found.append("goldens_used")
    if w.exam and not w.exam.sharp:
        found.append("exam_is_blunt")
    if w.starved and not w.best:
        found.append("too_few_hours")
    if w.tries and not w.best and all(t.broke or t.scored for t in w.tries):
        found.append("no_recipe_works")
    return found


def moves(w: Where) -> dict[str, dict[str, Any]]:
    """Every action that may be taken now, with the arguments that are fixed. More than one: there is a choice."""
    if w.over:
        return {}
    if w.verdict:
        return {"show_card": {"card": w.verdict.card}}
    if w.sat:
        return {"make_card": {"model": w.sat, "entry": w.entry}}
    if not w.facts:
        return {"look_at_job": {}}
    drop = {"drop_job": {"reasons": found, "entry": w.entry, "trainings": w.trainings}} if (found := reasons(w)) else {}
    if drop and (w.opened or not w.tries):
        return drop  # known before anything was trained, and true. Or the only exam there is was spoilt
    if not w.data:
        return {"prepare_data": {}}
    if not w.exam:
        return {"try_the_exam": {"dataset": w.data.dataset}}
    if w.entry is None:
        return {"announce": {"data": w.data.model_dump(), "exam": w.exam.model_dump(), "touches": w.facts.touches}}
    if waiting := [t for t in w.tries if t.trained and not t.scored]:
        return {"score": {"model": _name(waiting[0])}}
    sit = {"sit_the_exam": {"model": _name(w.best), "entry": w.entry}} if w.best else {}
    room = len(w.tries) < MOST_TRIES and not w.starved
    train = {"train": {"dataset": w.data.dataset, "entry": w.entry}} if room else {}
    return train | sit | drop


def refuse(w: Where, action: str, args: Mapping[str, Any]) -> str | None:
    """Why this can't be done now, or None."""
    may = moves(w)
    if action not in may:
        return f"not now; possible: {', '.join(may) or 'nothing more'}"
    fixed = dict(may[action])
    if action == "drop_job" and args["reason"] not in (true := fixed.pop("reasons")):
        return f"not true of this job; true: {', '.join(true)}"
    if action == "train" and Recipe(**args["recipe"]) in {t.recipe for t in w.tries}:
        return "this recipe was tried already"
    if wrong := [k for k, v in fixed.items() if args.get(k) != v]:
        return f"another {' and '.join(wrong)} than the one this is about"
    return None
