"""Who decides when there is something to decide.

Most of the time there isn't: one move is possible, and it is made without asking anybody. What is left are the
questions a person would think about. Which recipe next? Is this one good enough for the only exam, or are there hours
for a better one? Is it time to leave it? Two answer them here: a fixed list, and a language model. What looks cleverer
has to beat the list first (tools/measure_engineer.py). A rule that went on from the last result didn't: the scores in
development are too rough to tell one small step from another (ADR-0017).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from distill_core.replies import read_object
from meridian_harness import Proposal
from pydantic import BaseModel, ValidationError

from distill_engineer.shapes import EXAM_H, RATES, STUDENTS, Reason, Recipe
from distill_engineer.where import MOST_TRIES, Try, Where, moves, read


@dataclass(frozen=True, slots=True)
class Choice:
    action: str  # train, sit_the_exam or drop_job
    recipe: Recipe | None = None
    reason: Reason | None = None
    why: str = ""
    tokens: float = 0.0


@dataclass(frozen=True, slots=True)
class Menu:
    where: Where
    hours: float  # of a card, left for this job
    reasons: tuple[Reason, ...]  # for which it may be dropped now

    @property
    def rows(self) -> int:
        return self.where.data.train if self.where.data else 0

    def fits(self, r: Recipe) -> bool:
        """Not tried yet, and it leaves an hour for the exam."""
        return r.hours(self.rows) + EXAM_H <= self.hours and r not in {t.recipe for t in self.where.tries}

    @property
    def may_train(self) -> bool:
        return "train" in moves(self.where)

    @property
    def options(self) -> list[str]:
        """What will not be refused: nobody is offered an exam that was spoilt."""
        may = moves(self.where)
        return [a for a in ("train", "sit_the_exam", "drop_job") if a in may]


Chooser = Callable[[Menu], Choice]


def planner(choose: Chooser) -> Callable[[dict[str, Any]], Proposal]:
    def plan(view: dict[str, Any]) -> Proposal:
        where = read(view["inputs"], view["steps"], view["left"]["gpu_hours"])
        may = moves(where)
        reasons = tuple(may.get("drop_job", {}).get("reasons", ()))
        menu = Menu(where, view["left"]["gpu_hours"], reasons)
        if not {"train", "sit_the_exam", "drop_job"} & set(may):
            ((action, args),) = may.items()
            return Proposal({"action": action, "args": args}, {"tokens": 0.0})
        match menu.options:
            case ["sit_the_exam"]:
                choice = Choice("sit_the_exam")
            case ["drop_job"] if len(reasons) == 1:
                choice = Choice("drop_job", reason=reasons[0])
            case _:
                choice = choose(menu)
        return Proposal(
            {"action": choice.action, "args": _args(may, choice), "why": choice.why}, {"tokens": choice.tokens}
        )

    return plan


def _args(may: Mapping[str, Mapping[str, Any]], c: Choice) -> dict[str, Any]:
    args = {k: v for k, v in may.get(c.action, {}).items() if k != "reasons"}
    said = {"recipe": c.recipe and c.recipe.model_dump(), "reason": c.reason}
    return args | {k: v for k, v in said.items() if v is not None}


# a fixed list

LIST = (
    Recipe(),
    Recipe(student="Qwen3.5-4B", batch=8),
    Recipe(epochs=4, rate="1e-4"),
    Recipe(student="Qwen3.5-4B", epochs=3, rate="1e-4", batch=8),
)
SHORT = (Recipe(epochs=1), Recipe(student=STUDENTS[0]), Recipe(student=STUDENTS[0], epochs=1))  # the last one is the
# least that anybody can train: without the hours for it there is a reason to drop the job


@dataclass(frozen=True, slots=True)
class ByTheList:
    """The same recipes in the same order, and the first that will probably pass sits the exam. Where none of them fits
    into the hours, the first of a shorter list that does is better than nothing."""

    recipes: tuple[Recipe, ...] = LIST
    enough: float = 0.5  # chance at which it stops looking
    short: tuple[Recipe, ...] = SHORT

    def __call__(self, m: Menu) -> Choice:
        best = m.where.best
        if best and best.scored and best.scored.chance >= self.enough:
            return Choice("sit_the_exam")
        if m.may_train and (recipe := next((r for r in self.recipes if m.fits(r)), None)):
            return Choice("train", recipe)
        if best or not m.may_train or m.reasons:
            return Choice("sit_the_exam") if best else Choice("drop_job", reason=m.reasons[0])
        return Choice("train", next(r for r in self.short if m.fits(r)))


# a language model

ASK = """You decide the next step in training a small model to take over one job of a big one.

What is known:
{known}

You may do one of these:
{options}

Rules: at most {most} trainings in all, and {exam:g} hour of the card is kept for the exam. The exam can be sat \
once, by the best model so far. "chance" is how likely that model is to pass if it is as good as it looked in \
development; the best of several looks a little better than it is. Card hours are scarce: don't spend them where they \
won't change the outcome, and don't sit an exam that will be missed while there is a better recipe to try.

Reply with JSON only: {{"action": "...", "recipe": {{...}}, "reason": "...", "why": "one short sentence"}}. \
Leave out "recipe" unless you train, and "reason" unless you drop the job."""


class Said(BaseModel):
    action: str
    recipe: Recipe | None = None
    reason: Reason | None = None
    why: str = ""


def known(m: Menu) -> dict[str, Any]:
    w = m.where

    def tried(t: Try) -> dict[str, Any]:
        out: dict[str, Any] = {"recipe": t.recipe.model_dump()}
        if t.broke:
            return out | {"failed": t.broke}
        s = t.scored.model_dump(include={"student", "teacher", "raw", "chance"}) if t.scored else {}
        return out | s | ({"hours": t.trained.hours} if t.trained else {})

    return {
        "facts": w.facts and w.facts.model_dump(),
        "rows": w.data and w.data.model_dump(exclude={"dataset"}),
        "tried": [tried(t) for t in w.tries],
        "hours_left": m.hours,
    }


def options(m: Menu) -> list[str]:
    cost = ", ".join(f"{s} {Recipe(student=s, epochs=1).hours(m.rows):g}" for s in STUDENTS)
    words = {
        "train": f"train: another recipe. student: {' | '.join(STUDENTS)}; epochs: 1 to 6; rate: {' | '.join(RATES)}; "
        f"rank: 8 | 16 | 32 | 64; batch: 4 | 8 | 16. Hours for one epoch, at most: {cost}",
        "sit_the_exam": "sit_the_exam: with the best one so far",
        "drop_job": f"drop_job: leave the job with the big model. reason: {' | '.join(m.reasons)}",
    }
    return [words[o] for o in m.options]


class ByAsking:
    """`ask` takes a prompt and gives the reply and the tokens it took."""

    def __init__(self, ask: Callable[[str], tuple[str, float]]) -> None:
        self._ask = ask

    def __call__(self, m: Menu) -> Choice:
        prompt = ASK.format(
            known=json.dumps(known(m), indent=1),
            options="\n".join(f"- {o}" for o in options(m)),
            most=MOST_TRIES,
            exam=EXAM_H,
        )
        reply, tokens = self._ask(prompt)
        try:
            said = Said.model_validate(read_object(reply))
        except ValidationError:
            return Choice("unreadable", tokens=tokens)  # no action, so the harness refuses it and asks again
        return Choice(said.action, said.recipe, said.reason, said.why[:300], tokens)
