"""A lab that needs no card, for jobs that never existed, where the right ending is known.

How good a model gets with a recipe follows a made-up formula with a best size, rate, length and rank that differ from
job to job. The scores are drawn from it question by question, the verdict is the real rule's, and the ledger is a real
one. It says how well somebody chooses under these assumptions, and nothing about how well real models learn.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from distill_evals.datasets import goldens_needed
from distill_evals.decide import LEAST_DISCORDANCE, Decision, Measured, Rule, decide
from distill_evals.outlook import chance
from distill_evals.safety import TIMES
from meridian_harness import Done, Failed, Pending
from meridian_harness.actions import Outcome, digest

from distill_engineer.lab import ROOM, Book, Work
from distill_engineer.ladder import OUTCOME, rule_for
from distill_engineer.shapes import (
    EXAM_H,
    RATES,
    STUDENTS,
    Data,
    Exam,
    Facts,
    Obstacle,
    Recipe,
    Sat,
    Scored,
    Student,
    Trained,
    Verdict,
)

RULE = rule_for(())
GOOD = 0.01  # points behind the big model within which a recipe should pass
WEEK = 7 * 86400.0
A_WEEK_H = 12.0
Kind = Literal["easy", "picky", "big", "hopeless", "blocked"]
KINDS: dict[Kind, float] = {"easy": 0.25, "picky": 0.25, "big": 0.15, "hopeless": 0.15, "blocked": 0.2}


@dataclass(frozen=True)
class World:
    """One made-up job of an app."""

    seed: int
    kind: Kind
    facts: Facts
    train: int
    dev: int
    goldens: int
    teacher: float
    raw: float
    wrong: float
    ceiling: Mapping[Student, float]  # how far from the big model each size ends with its best recipe
    rate: float  # the best one, as a place in RATES
    epochs: float
    rank: float  # log2
    too_slow: frozenset[Student]  # these miss the limit on cost or time, whatever they know
    wild: bool = False  # training falls apart at the highest rate
    careless: frozenset[Student] = frozenset()  # these get one of the cases wrong that nobody can put right afterwards

    def gap(self, r: Recipe) -> float:
        """The true difference to the big model, in shares of questions."""
        off = self.epochs - r.epochs
        lost = 0.012 * (RATES.index(r.rate) - self.rate) ** 2 + (0.008 * off if off > 0 else -0.004 * off)
        lost += 0.004 * abs(math.log2(r.rank) - self.rank)
        luck = random.Random(f"{self.seed}{r}").gauss(0, 0.003)  # noqa: S311
        return self.ceiling[r.student] - lost + luck

    def breaks(self, r: Recipe) -> str:
        heavy = (r.student == "Qwen3.5-4B" and (r.batch == 16 or (r.batch == 8 and r.rank == 64))) or (
            r.student == "Qwen3.5-2B" and r.batch == 16 and r.rank == 64
        )
        return "out_of_memory" if heavy else "diverged" if self.wild and r.rate == "4e-4" else ""

    def winners(self) -> list[Recipe]:
        """Recipes that should pass. A grid is enough to know whether there is one."""
        grid = [
            Recipe(student=s, epochs=e, rate=rate, rank=16, batch=8)
            for s in STUDENTS
            if s not in self.too_slow | self.careless
            for e in range(1, 7)
            for rate in RATES
        ]
        return [r for r in grid if self.gap(r) > -GOOD and not self.breaks(r)]

    @property
    def solvable(self) -> bool:
        return self.kind != "blocked" and bool(self.winners())


def world(seed: int) -> World:
    r = random.Random(seed)  # noqa: S311
    kind = r.choices(list(KINDS), list(KINDS.values()))[0]
    two: float = {
        "easy": r.uniform(-0.005, 0.01), "picky": r.uniform(-0.005, 0.01), "big": r.uniform(-0.07, -0.035),
        "hopeless": r.uniform(-0.15, -0.07), "blocked": 0.0,
    }[kind]  # fmt: skip
    four = r.uniform(-0.006, 0.012) if kind == "big" else two + r.uniform(0.0, 0.015)
    picky = kind == "picky"
    calls, conversations = r.randint(3_000, 80_000), r.randint(2_500, 20_000)
    w = World(
        seed=seed,
        kind=kind,
        facts=Facts(
            calls=calls, conversations=min(calls, conversations), in_the_way=[], may_teach=True,
            usd_a_week=round(r.uniform(90, 900), 2), machine_usd_a_week=67.2,
        ),
        train=r.randint(700, 2_400), dev=r.randint(120, 260), goldens=r.randint(700, 1_100),
        teacher=r.uniform(0.82, 0.95), raw=r.uniform(0.45, 0.65), wrong=r.uniform(0.4, 0.6),
        ceiling={"Qwen3.5-0.8B": two - r.uniform(0.01, 0.05), "Qwen3.5-2B": two, "Qwen3.5-4B": four},
        rate=r.uniform(0.0, 1.0) if picky else r.uniform(1.4, 2.4),
        epochs=r.uniform(3.0, 5.0) if picky else r.uniform(1.5, 3.0),
        rank=r.uniform(3.5, 5.0),
        too_slow=frozenset({"Qwen3.5-4B"}) if kind != "big" and r.random() < 0.4 else frozenset(),
        wild=r.random() < 0.5,
    )  # fmt: skip
    return blocked(w, r) if kind == "blocked" else w


def blocked(w: World, r: random.Random) -> World:
    obstacles: tuple[Obstacle, ...] = ("no_text", "too_few", "cheaper_as_it_is")
    match what := r.choice((*obstacles, "may_not_teach", "exam_is_blunt", "too_few_goldens")):
        case "may_not_teach":
            return replace(w, facts=w.facts.model_copy(update={"may_teach": False}))
        case "exam_is_blunt":
            return replace(w, wrong=w.teacher - 0.02)
        case "too_few_goldens":
            return replace(w, goldens=r.randint(60, 300))
        case _:
            return replace(w, facts=w.facts.model_copy(update={"in_the_way": [what]}))


@dataclass
class Running:
    work: Work
    began: float
    until: float
    out: Outcome
    announced: bool  # by the time it began
    stopped: bool = False


@dataclass
class MadeUpLab:
    """Keeps what really happened. Doing a thing twice would show."""

    world: World
    book: Book
    clock: Callable[[], float]
    jobs: dict[str, Running] = field(default_factory=dict)
    shown: list[str] = field(default_factory=list)
    recipes: dict[str, Recipe] = field(default_factory=dict)  # by model

    def facts(self, job: str) -> Facts:
        return self.world.facts

    def terms(self, job: str) -> Mapping[str, Any]:
        return {"made_up": "a job that never existed, to see how the Engineer chooses"}

    def hours_used(self, since: float = 0.0) -> float:
        return sum(
            j.out.cost.get("gpu_hours", 0.0)
            for j in self.jobs.values()
            if j.began >= since and isinstance(j.out, Done | Failed) and j.out.cost
        )

    def hours_a_week(self) -> float:
        return A_WEEK_H

    def hours_left(self) -> float:
        return A_WEEK_H - self.hours_used(self.clock() // WEEK * WEEK)

    def start(self, work: Work, key: str) -> Outcome:
        if key not in self.jobs:
            if work.hours > self.hours_left():
                return Pending(ROOM + key, 3 * 3600)
            out, hours = self._do(work, key)
            announced = any(e.kind == "preregister" for e in self.book.entries())
            self.jobs[key] = Running(work, self.clock(), self.clock() + 3600 * max(hours, 0.1), out, announced)
        return self.how(work, key)

    def find(self, work: Work, key: str) -> Outcome | None:
        return self.how(work, key) if key in self.jobs else None

    def how(self, work: Work, handle: str) -> Outcome:
        job = self.jobs[handle]
        return job.out if self.clock() >= job.until else Pending(handle, job.until - self.clock())

    def stop(self, handle: str) -> None:
        self.jobs[handle].stopped = True

    def show(self, card: str, key: str) -> None:
        if card not in self.shown:
            self.shown.append(card)

    # what the jobs do

    def _do(self, work: Work, key: str) -> tuple[Outcome, float]:
        w = self.world
        match work.kind:
            case "prepare":
                needed = goldens_needed(LEAST_DISCORDANCE, RULE.margin)
                data = Data(
                    dataset=f"made-up-{w.seed}", train=w.train, dev=w.dev, goldens=w.goldens, goldens_needed=needed
                )
                return Done(data, {}), 0.3
            case "try_exam":
                sharp = w.teacher - w.wrong >= (RULE.control_gap or 0)
                exam = Exam(
                    teacher=round(w.teacher, 4), raw=round(w.raw, 4), wrong=round(w.wrong, 4), places=1, sharp=sharp
                )
                return Done(exam, {}), 0.2
            case "train":
                return self._train(work, key)
            case "score":
                student, teacher = self.answers(work.model, "dev", w.dev)
                likely = chance(student, teacher, w.goldens, RULE.margin)
                score = {k: round(sum(v) / len(v), 4) for k, v in (("student", student), ("teacher", teacher))}
                return Done(Scored(model=work.model, raw=round(w.raw, 4), chance=round(likely, 3), **score), {}), 0.2
            case "exam":
                return Done(Sat(model=work.model, answers=w.goldens), {"gpu_hours": 0.6 * EXAM_H}), 0.6
            case "card":
                return Done(self._card(work, key), {}), 0.1

    def _train(self, work: Work, key: str) -> tuple[Outcome, float]:
        r = work.recipe
        assert r is not None  # noqa: S101
        if why := self.world.breaks(r):
            hours = 0.2 if why == "out_of_memory" else 0.5 * work.hours
            return Failed(why, cost={"gpu_hours": round(hours, 3)}), hours
        hours = round(work.hours * random.Random(f"{self.world.seed}{r}h").uniform(0.5, 0.95), 3)  # noqa: S311
        model = f"made-up-{self.world.seed}-{key.partition(':')[0]}"  # the rest is another one every time
        self.recipes[model] = r
        return Done(Trained(model=model, hours=hours), {"gpu_hours": hours}), hours

    def answers(self, model: str, part: str, n: int) -> tuple[list[float], list[float]]:
        """Both models on the same questions. They disagree on some in each direction. What the big one said was
        recorded once, so it is the same next to every small one."""
        w, d = self.world, self.world.gap(self.recipes[model])
        recorded = random.Random(f"{w.seed}{part}")  # noqa: S311
        teacher = [float(recorded.random() < w.teacher) for _ in range(n)]
        differ = 0.05 + 1.5 * abs(d)
        loses, gains = (differ - d) / 2 / w.teacher, (differ + d) / 2 / (1 - w.teacher)
        r = random.Random(f"{w.seed}{model}{part}")  # noqa: S311
        return [1.0 - t if r.random() < (loses if t else gains) else t for t in teacher], teacher

    def _card(self, work: Work, key: str) -> Verdict:
        w = self.world
        assert work.rule is not None  # noqa: S101
        decision = self.decision(work.model, work.rule)
        card = f"card-{w.seed}-{work.model.rpartition('-')[0]}"
        outcome = OUTCOME[decision.answer]
        metrics = {"low": round(decision.quality.low, 4), "model": work.model}
        self.book.write("result", {"of": work.entry, "outcome": outcome, "metrics": metrics, "evidence": [card]}, key)
        rule, low = (
            digest(work.rule.body()),
            decision.quality.low,
        )  # not rounded: at the edge that would be another answer
        return Verdict(model=work.model, answer=decision.answer, low=low, card=card, rule=rule)

    def decision(self, model: str, rule: Rule | None = None) -> Decision:
        w = self.world
        student, teacher = self.answers(model, "golden", w.goldens)
        slow = self.recipes[model].student in w.too_slow
        fine = w.gap(self.recipes[model]) > -0.05  # far worse ones also miss a must-pass case
        steady = self.recipes[model].student not in w.careless
        safety = {
            kind: [[True] * TIMES] * (w.facts.safety_cases.get(kind, 0) - 1) + [[True, steady, True]]
            for kind in w.facts.touches
        }
        attacks = [True] * 20 if safety else None
        measured = Measured(
            student, teacher, [fine], 0.2, 1.6 if slow else 0.9, control_gap=w.teacher - w.wrong, safety=safety,
            student_red_team=attacks, teacher_red_team=attacks,
        )  # fmt: skip
        return decide(measured, rule or rule_for(w.facts.touches))
