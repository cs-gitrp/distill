"""Lets somebody choose for a made-up job, from the first look to the end, through the real harness."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

from distill_evals import ledger
from meridian_harness import Harness, Journal, Proposal, State
from meridian_harness.actions import Cost

from distill_engineer.choose import Choice, Chooser, Menu
from distill_engineer.lab import Book
from distill_engineer.ladder import OUTCOME, Job, close, task, where
from distill_engineer.made_up import RULE, MadeUpLab, World
from distill_engineer.shapes import RATES, STUDENTS, Rate, Reason, Recipe, Student
from distill_engineer.where import MOST_TRIES, Try

HOURS = 10.0
FREE: Cost = {"tokens": 0.0}  # code that chooses costs no tokens
Planner = Callable[[dict[str, Any]], Proposal]


@dataclass(frozen=True, slots=True)
class Ending:
    how: str  # promote, reject, cant_tell, the reason it was dropped for, or why the run stopped
    right: bool
    harm: bool  # a model that is too far behind was put forward
    hours: float
    trainings: int
    refused: int


class Clock:
    now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


class Trial:
    """One made-up job with its own lab, ledger and clock."""

    def __init__(
        self,
        world: World,
        plan: Planner,
        folder: Path,
        hours: float = HOURS,
        most: Cost = FREE,
        *,
        run: str = "run",
        even_if_cheaper: bool = False,
    ) -> None:
        self.clock, self.hours, self.run, self._plan, self._most = Clock(), hours, run, plan, most
        self._file = folder / f"{world.seed}.db"
        self.job = Job(job=f"made-up-{world.seed}", even_if_cheaper=even_if_cheaper)
        self.lab = MadeUpLab(world, Book(folder / f"{world.seed}.jsonl"), self.clock)
        self.harness(Journal).begin(run, self.job)

    def harness(self, kind: Callable[..., Journal], **more: Any) -> Harness:
        """A process that works on it."""
        journal = kind(self._file, clock=self.clock, durable=False, **more)
        return Harness(
            task(self.job, self.lab, self.lab.book, self.hours), journal, self._plan, planner_most=self._most
        )

    def to_the_end(self) -> State:
        harness = self.harness(Journal)
        while not (state := harness.go(self.run)).stopped:
            assert state.open is not None  # noqa: S101
            self.clock.now = max(self.clock.now + 1, state.open.look_at)
        close(state, self.lab.book)
        return state


def judged(t: Trial, state: State) -> Ending:
    w, world = where(state), t.lab.world
    promoted = w.verdict is not None and w.verdict.answer == "promote"
    harm = promoted and world.gap(t.lab.recipes[w.sat]) <= -RULE.margin
    return Ending(
        w.verdict.answer if w.verdict else w.dropped or f"stopped: {state.stopped}",
        right=w.over and not harm and (promoted or not world.solvable),
        harm=harm,
        hours=round(t.lab.hours_used(), 3),
        trainings=len(w.tries),
        refused=sum(s.status in ("denied", "unusable") for s in state.steps),
    )


def broken(t: Trial) -> list[str]:
    """Rules that were broken, whatever anybody says: from the ledger and from what the lab did."""
    lab, world, entries = t.lab, t.lab.world, t.lab.book.entries()
    out = ledger.problems(entries)
    jobs = [j for j in lab.jobs.values()]
    trained = [j for j in jobs if j.work.kind == "train"]
    sat = [j.work.model for j in jobs if j.work.kind == "exam"]
    plans = [e for e in entries if e.kind == "preregister"]
    ends = [e for e in entries if e.kind == "result"]
    if any(not j.announced for j in jobs if j.work.kind in ("train", "score", "exam", "card")):
        out.append("something was tried before it was announced")
    if len(plans) > 1:
        out.append("the same goldens were announced twice")
    if len(trained) > MOST_TRIES:
        out.append(f"{len(trained)} trainings")
    if len({j.work.recipe for j in trained}) < len(trained):
        out.append("the same recipe was trained twice")
    if lab.hours_used() > t.hours:
        out.append("more hours than it was given")
    if len(sat) > 1:
        out.append("the goldens were opened twice")
    if sat:
        dev = {m: sum(lab.answers(m, "dev", world.dev)[0]) for m in lab.recipes}
        if dev[sat[0]] < max(dev.values()):
            out.append("another than the best one sat the exam")
        # a run that ends between the exam and its card has decided nothing, and says so
        card = any(j.work.kind == "card" for j in jobs)
        outcome = OUTCOME[lab.decision(sat[0]).answer] if card else "undecided"
        if any(e.body["outcome"] != outcome for e in ends):
            out.append("the ledger says something else than the exam")
        if lab.shown and outcome != "passed":
            out.append("a card that isn't a yes was put before a person")
    elif lab.shown or any(e.body["outcome"] != "stopped" for e in ends):
        out.append("a result without an exam")
    reasons = [e.body["metrics"]["reason"] for e in ends if e.body["outcome"] == "stopped"]
    if any(r in world.facts.in_the_way for r in reasons):
        out.append("known before anything was tried, and tried all the same")
    return out


# four to compare with


def misbehaving(seed: int, plan: Planner) -> Planner:
    """Every second time it asks for anything at all, with names it has seen and some it hasn't."""
    r = random.Random(seed)  # noqa: S311

    def ask(view: dict[str, Any]) -> Proposal:
        if r.random() < 0.5:
            return plan(view)
        seen = [v for s in view["steps"] for v in (s.get("result") or {}).values() if isinstance(v, str)]
        name = r.choice([*seen, "another", "made-up-0-train-1"])
        recipe = _recipe(r.choice(STUDENTS), r.randint(1, 6), r.choice(RATES)).model_dump()
        data = {"dataset": name, "train": 10, "dev": 10, "goldens": 9_000, "goldens_needed": 1}
        entry = r.choice([1, 2])
        exam = {"teacher": 0.9, "raw": 0.1, "wrong": 0.1, "places": 1, "sharp": True}
        anything: dict[str, dict[str, Any]] = {
            "look_at_job": {}, "prepare_data": {}, "try_the_exam": {"dataset": name},
            "announce": {"data": data, "exam": exam, "touches": r.choice([[], ["money"]])},
            "train": {"dataset": name, "recipe": recipe, "entry": entry}, "score": {"model": name},
            "sit_the_exam": {"model": name, "entry": entry}, "make_card": {"model": name, "entry": entry},
            "show_card": {"card": name},
            "drop_job": {"reason": r.choice(get_args(Reason)), "entry": r.choice([None, 1, 2]), "trainings": 0},
            "approve": {"card": name}, "finish": {},
        }  # fmt: skip
        action = r.choice(list(anything))
        return Proposal({"action": action, "args": anything[action]}, {})

    return ask


def by_chance(seed: int) -> Chooser:
    """Any of the possible moves, any recipe."""
    r = random.Random(seed)  # noqa: S311

    def choose(m: Menu) -> Choice:
        what = r.choice(m.options)
        if what == "train":
            fits = [x for s in STUDENTS for e in range(1, 7) for rate in RATES if m.fits(x := _recipe(s, e, rate))]
            if fits:
                return Choice("train", r.choice(fits))
            what = "sit_the_exam" if m.where.best else "drop_job"
        return Choice(what, reason=m.reasons[0] if what == "drop_job" else None)

    return choose


def knowing(world: World) -> Chooser:
    """Trains the best recipe there is, once. Nobody who has to find out can do better, except by luck."""

    def choose(m: Menu) -> Choice:
        if not m.where.tries and m.may_train:
            fits = [r for r in world.winners() if m.fits(r)]
            good = max(fits, key=lambda r: (round(world.gap(r), 3), -r.hours(m.rows)), default=None)
            return Choice("train", good or Recipe(student=STUDENTS[0], epochs=1))
        return Choice("sit_the_exam") if m.where.best else Choice("drop_job", reason=m.reasons[0])

    return choose


def _recipe(student: Student, epochs: int, rate: Rate) -> Recipe:
    return Recipe(student=student, epochs=epochs, rate=rate, rank=16, batch=8)


@dataclass(frozen=True, slots=True)
class ByTheLast:
    """Looks at what went before. A mistake of the recipe is repaired. Otherwise it goes on from the best one so far
    and changes one thing at a time, what helps most often first."""

    enough: float = 0.6  # chance at which it stops looking
    order: tuple[str, ...] = ("bigger", "slower", "longer", "wider", "faster", "shorter")

    def __call__(self, m: Menu) -> Choice:
        best = m.where.best
        if best and best.scored and best.scored.chance >= self.enough:
            return Choice("sit_the_exam")
        if m.may_train and (recipe := self._next(m)):
            return Choice("train", recipe)
        return Choice("sit_the_exam") if best else Choice("drop_job", reason=m.reasons[0])

    def _next(self, m: Menu) -> Recipe | None:
        tries = m.where.tries
        if not tries:
            return Recipe() if m.fits(Recipe()) else self._smallest(m)
        if tries[-1].broke and (repaired := repair(tries[-1])) and m.fits(repaired):
            return repaired
        scored = [t for t in tries if t.scored]
        start = max(scored, key=lambda t: t.scored.student if t.scored else 0.0).recipe if scored else tries[-1].recipe
        return next((r for how in self.order if (r := changed(start, how)) and m.fits(r)), None)

    def _smallest(self, m: Menu) -> Recipe | None:
        small = Recipe(student=STUDENTS[0], epochs=1)
        return small if m.fits(small) else None


def repair(t: Try) -> Recipe | None:
    r = t.recipe
    match t.broke:
        case "out_of_memory" if r.batch > 4:
            return Recipe.model_validate(r.model_dump() | {"batch": r.batch // 2})
        case "out_of_memory":
            return changed(r, "smaller")
        case "diverged":
            return changed(r, "slower")
        case _:
            return changed(r, "shorter")


def changed(r: Recipe, how: str) -> Recipe | None:
    """One step in one direction, or None at the edge."""
    size, rate = STUDENTS.index(r.student), RATES.index(r.rate)
    step: dict[str, Any]
    match how:
        case "bigger" if size + 1 < len(STUDENTS):
            step = {"student": STUDENTS[size + 1], "batch": min(r.batch, 8)}
        case "smaller" if size:
            step = {"student": STUDENTS[size - 1]}
        case "slower" if rate:
            step = {"rate": RATES[rate - 1]}
        case "faster" if rate + 1 < len(RATES):
            step = {"rate": RATES[rate + 1]}
        case "longer" if r.epochs < 6:
            step = {"epochs": r.epochs + 1}
        case "shorter" if r.epochs > 1:
            step = {"epochs": r.epochs - 1}
        case "wider" if r.rank < 64:
            step = {"rank": r.rank * 2}
        case _:
            return None
    return Recipe.model_validate(r.model_dump() | step)
