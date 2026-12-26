"""What the Engineer can say and what it gets to see: numbers, choices from a list, and names our own systems made.

Nothing here can hold a sentence somebody typed into an app, so nothing typed into an app can tell it what to do.
"""

from __future__ import annotations

from typing import Literal, get_args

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
Obstacle = Literal["no_text", "too_few", "cheaper_as_it_is", "cost_unknown", "repeats"]
Reason = Literal[
    "no_text",
    "too_few",
    "cheaper_as_it_is",
    "may_not_teach",
    "no_safety_cases",
    "too_few_goldens",
    "goldens_used",
    "exam_is_blunt",
    "no_recipe_works",
]


class Facts(Shape):
    """The job as the board counts it."""

    calls: int
    conversations: int
    in_the_way: list[Obstacle]
    may_teach: bool  # whether the terms of every model that answered allow it, or somebody signed (L10)
    usd_a_week: float | None
    machine_usd_a_week: float | None
    touches: list[Kind] = []  # what nobody can put right afterwards (distill_evals.safety)
    safety_cases: dict[Kind, int] = {}  # how many a person wrote about each


class Data(Shape):
    dataset: Id
    train: int
    dev: int
    goldens: int
    goldens_needed: int


class Exam(Shape):
    """How the exam does before there is a student: it has to tell the big model from one that is wrong on purpose."""

    teacher: float
    raw: float  # with nobody doing the job at all
    wrong: float
    places: int
    sharp: bool


class Announced(Shape):
    entry: int  # in the ledger


class Trained(Shape):
    model: Id
    hours: float


class Scored(Shape):
    """How a student did on the development questions. `chance` is that the goldens would show it is good enough, if it
    is as good as it looks here. The best of several looks better than it is."""

    model: Id
    student: float
    teacher: float
    raw: float
    chance: float


class Verdict(Shape):
    model: Id
    answer: Literal["promote", "reject", "cant_tell"]
    low: float  # the lower end of the difference
    card: Id


class Told(Shape):
    entry: int
