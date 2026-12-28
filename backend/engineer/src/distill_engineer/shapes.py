"""What the Engineer can say and what it gets to see: numbers, choices from a list, and names our own systems made.

Nothing here can hold a sentence somebody typed into an app, so nothing typed into an app can tell it what to do.
"""

from __future__ import annotations

from typing import Annotated, Literal, get_args

from distill_core.events import Kind
from meridian_harness import Id
from pydantic import BaseModel, ConfigDict, Field

Student = Literal["Qwen3.5-0.8B", "Qwen3.5-2B", "Qwen3.5-4B"]
Rate = Literal["5e-5", "1e-4", "2e-4", "4e-4"]
STUDENTS: tuple[Student, ...] = get_args(Student)  # smallest first
RATES: tuple[Rate, ...] = get_args(Rate)
# seconds on a T4 for one row and one epoch, and for starting up. Estimates on the safe side until real runs measured
# them: a job gets this long and no longer.
SECONDS: dict[Student, float] = {"Qwen3.5-0.8B": 0.4, "Qwen3.5-2B": 0.8, "Qwen3.5-4B": 1.5}
START_UP_H = 0.25
EXAM_H = 1.0

Count = Annotated[int, Field(ge=0)]
Share = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]  # anything else is no score
Amount = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Shape(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Recipe(Shape):
    """What the training job can be told."""

    student: Student = "Qwen3.5-2B"
    epochs: int = Field(default=2, ge=1, le=6)
    rate: Rate = "2e-4"
    rank: Literal[8, 16, 32, 64] = 16
    batch: Literal[4, 8, 16] = 16

    def hours(self, rows: int) -> float:
        """The most a training may take."""
        return round(START_UP_H + rows * self.epochs * SECONDS[self.student] / 3600, 2)


# what stands in the way of a job (the board's words), and what an Engineer may give a job up for
Obstacle = Literal["no_text", "text_waits", "too_few", "cheaper_as_it_is", "cost_unknown", "repeats"]
Reason = Literal[
    "no_text",
    "text_waits",
    "too_few",
    "cheaper_as_it_is",
    "may_not_teach",
    "no_safety_cases",
    "too_few_goldens",
    "goldens_used",
    "exam_is_blunt",
    "no_recipe_works",
    "too_few_hours",
    "exam_broke",
]


class Facts(Shape):
    """The job as the board counts it."""

    calls: Count
    conversations: Count
    in_the_way: list[Obstacle]
    may_teach: bool  # whether the terms of every model that answered allow it, or somebody signed (L10)
    usd_a_week: Amount | None
    machine_usd_a_week: Amount | None
    touches: list[Kind] = []  # what nobody can put right afterwards (distill_evals.safety)
    safety_cases: dict[Kind, Count] = {}  # how many a person wrote about each


class Data(Shape):
    dataset: Id
    train: Count
    dev: Count
    goldens: Count
    goldens_needed: Count


class Exam(Shape):
    """How the exam does before there is a student: it has to tell the big model from one that is wrong on purpose."""

    teacher: Share
    raw: Share  # with nobody doing the job at all
    wrong: Share
    places: Annotated[int, Field(ge=1)]
    sharp: bool


class Announced(Shape):
    entry: int  # in the ledger


class Trained(Shape):
    model: Id
    hours: Amount


class Scored(Shape):
    """How a student did on the development questions. `chance` is that the goldens would show it is good enough, if it
    is as good as it looks here. The best of several looks better than it is."""

    model: Id
    student: Share
    teacher: Share
    raw: Share
    chance: Share


class Sat(Shape):
    model: Id
    answers: Count  # one for each golden


class Verdict(Shape):
    model: Id
    answer: Literal["promote", "reject", "cant_tell"]
    low: Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]  # the lower end of the difference
    card: Id
    rule: Id  # the fingerprint of the rule that decided


class Told(Shape):
    entry: int
