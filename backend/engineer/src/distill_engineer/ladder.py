"""The Engineer's task, as the harness runs it: its actions, what each may cost, and when it is finished.

One announcement covers the whole search: which recipes may be tried, how many, on what, and that the best one in
development sits the exam. The goldens are opened once, for that one. So trying six recipes doesn't give six chances to
pass by luck.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from distill_core.events import Kind
from distill_evals.decide import Rule
from distill_evals.ledger import Entry
from distill_evals.safety import LEAST, TIMES
from meridian_harness import Action, Done, Failed, Id, Pending, Spec, State, remaining
from meridian_harness.actions import Outcome, digest
from meridian_harness.state import dump
from pydantic import BaseModel

from distill_engineer.lab import ROOM, Book, Lab, Work
from distill_engineer.shapes import (
    EXAM_H,
    STUDENTS,
    Announced,
    Data,
    Exam,
    Facts,
    Reason,
    Recipe,
    Sat,
    Scored,
    Shape,
    Told,
    Trained,
    Verdict,
)
from distill_engineer.where import BROKE, CLOSED, HOPE, MOST_TRIES, USED, Where, read, refuse

VERSION = 3  # 2: what a job touches. 3: an exam that broke is an exam, and what was announced decides
GOAL = (
    "find out whether a small model can take over this job, for as few card hours as it takes, and never claim more "
    "than was measured"
)
DAY = 86400.0
CONTROL_GAP = 0.10  # the least the exam has to put between the big model and one that is wrong on purpose


class Job(Shape):
    job: Id
    even_if_cheaper: bool = False


class Nothing(Shape):
    pass


class OfData(Shape):
    dataset: Id


class Announce(Shape):
    """What is known before there is a student."""

    data: Data
    exam: Exam
    touches: list[Kind]


class Train(Shape):
    dataset: Id
    recipe: Recipe
    entry: int  # the announcement it is done under


class OfModel(Shape):
    model: Id


class Under(Shape):
    model: Id
    entry: int


class OfCard(Shape):
    card: Id


class Drop(Shape):
    reason: Reason
    entry: int | None  # the announcement that ends with it
    trainings: int


class Shown(Shape):
    card: Id


def where(state: State, left: float | None = None) -> Where:
    return read(
        state.inputs,
        (
            {"action": s.action, "args": s.args, "ended": s.status, "result": s.result, "why": s.why}
            for s in state.steps
        ),
        left,
    )


def missing(state: State) -> list[str]:
    return [] if where(state).over else ["a verdict on a small model for this job, or a reason to leave it"]


def task(job: Job, lab: Lab, book: Book, hours: float) -> Spec:
    """`hours` of a card is what the owner gives for this job."""

    def hired(name: str, does: str, kind: Any, args: type[BaseModel], result: type[BaseModel], **more: Any) -> Action:
        """An action that is a job in the lab."""

        def work(a: Any) -> Work:
            said = {k: v for k, v in dict(a).items() if k in ("dataset", "model", "recipe", "entry")}
            rule = announced(a.entry)[1] if kind == "card" else None
            return Work(kind, job.job, **said, hours=most(a).get("gpu_hours", 0.0), rule=rule)

        def start(a: Any, key: str) -> Outcome:
            return lab.start(work(a), key)

        def look(a: Any, handle: str) -> Outcome:
            return start(a, handle.removeprefix(ROOM)) if handle.startswith(ROOM) else lab.how(work(a), handle)

        def cancel(a: Any, handle: str) -> None:
            if not handle.startswith(ROOM):
                return lab.stop(handle)
            match lab.find(work(a), handle.removeprefix(ROOM)):  # it began, and died before it could say so
                case Pending(began):
                    lab.stop(began)

        most: Callable[[Any], dict[str, float]] = more.pop("most", lambda a: {})
        return Action(
            name, does, args, result, run=start, most=most, look=look, cancel=cancel,
            find=lambda a, key: lab.find(work(a), key), **more,
        )  # fmt: skip

    def announced(entry: int) -> tuple[Entry, Rule]:
        """The announcement and its rule, as the ledger has them. The code may have changed since."""
        if (plan := book.plan(entry, job.job)) is None:
            raise LookupError(f"entry {entry} of the ledger announces nothing about {job.job}")
        return plan, Rule.of(plan.body["rule"])

    def written(
        name: str, does: str, args: type[BaseModel], result: type[BaseModel], entry: Callable[[Any], Any]
    ) -> Action:
        """An action that is an entry in the ledger."""

        def find(a: Any, key: str) -> Outcome | None:
            return Done(result(entry=e.seq)) if (e := book.find(key)) else None

        def run(a: Any, key: str) -> Outcome:
            kind, body = entry(a)
            return Done(result(entry=book.write(kind, body, key).seq))

        def check(a: Any, r: Any) -> list[str]:
            kind, _ = entry(a)
            there = next((e for e in book.entries() if e.seq == r.entry), None)
            return [] if there and there.kind == kind else [f"entry {r.entry} is no {kind}"]

        return Action(name, does, args, result, run=run, find=find, most=lambda a: {}, check=check)

    def noted(e: Entry | None) -> Outcome | None:
        return Done(Announced(entry=e.seq)) if e else None

    def announce(a: Any, key: str) -> Outcome:
        body, more = announcement(job.job, a, hours), dict(lab.terms(job.job))
        if both := sorted({*body} & {*more}):
            return Failed("failed", f"the lab would change what is announced: {', '.join(both)}")
        return noted(book.announce(body | more, key)) or Failed(USED)

    def show(a: Any, key: str) -> Outcome:
        lab.show(a.card, key)
        return Done(Shown(card=a.card))

    # what is wrong with a result: code looks at each before anything rests on it

    def looks_right(a: Any, r: Facts) -> list[str]:
        return ["more conversations than calls"] if r.conversations > r.calls else []

    def usable(a: Any, r: Data) -> list[str]:
        return [f"no {k}" for k in ("train", "dev", "goldens_needed") if not getattr(r, k)]

    def tells(a: Any, r: Exam) -> list[str]:
        return ["called sharp, and the wrong model does as well"] if r.sharp and r.teacher <= r.wrong else []

    def is_there(a: Any, r: Announced) -> list[str]:
        plan = book.plan(r.entry, job.job)
        same = plan and (plan.body["dataset"], plan.body["rows"]["golden"]) == (a.data.dataset, a.data.goldens)
        return [] if same else [f"entry {r.entry} announces something else"]

    def in_time(a: Any, r: Trained) -> list[str]:
        most = most_of_training(book, a)
        return [f"it ran for {r.hours:g} hours, and had {most:g}"] if r.hours > 1.1 * most else []

    def same_model(a: Any, r: Any) -> list[str]:
        return [] if r.model == a.model else [f"it is about {r.model}"]

    def whole_exam(a: Any, r: Sat) -> list[str]:
        goldens = announced(a.entry)[0].body["rows"]["golden"]
        short = [] if r.answers == goldens else [f"{r.answers} answers to {goldens} goldens"]
        return same_model(a, r) + short

    def as_announced(a: Any, r: Verdict) -> list[str]:
        rule, end = announced(a.entry)[1], book.end(a.entry)
        wrong = same_model(a, r)
        if r.rule != digest(rule.body()):
            wrong.append("another rule decided than the one that was announced")
        if r.answer == "promote" and r.low <= -rule.margin:
            wrong.append(f"a yes, and it may be {-100 * r.low:g} points behind")
        said = (end.body["outcome"], end.body["metrics"].get("model")) if end else None
        if said != (OUTCOME[r.answer], a.model):
            wrong.append("the ledger says something else")
        return wrong

    actions = (
        Action(
            "look_at_job", "count the job's calls and what stands in its way", Nothing, Facts,
            run=lambda a, key: Done(lab.facts(job.job)), most=lambda a: {}, repeatable=True, check=looks_right,
        ),
        hired("prepare_data", "make the training set, the development questions and the goldens", "prepare", Nothing,
              Data, check=usable),
        hired("try_the_exam", "see whether the exam tells the big model from a wrong one", "try_exam", OfData, Exam,
              check=tells),
        Action("announce", "write down what will be tried and when it counts", Announce, Announced, run=announce,
               most=lambda a: {}, find=lambda a, key: noted(book.find(key)), failures=(USED,), check=is_there),
        hired("train", "train a small model with a recipe", "train", Train, Trained, failures=BROKE,
              most=lambda a: {"gpu_hours": most_of_training(book, a)}, check=in_time),
        hired("score", "ask it the development questions", "score", OfModel, Scored, check=same_model),
        # one try: whatever goes wrong once it has begun, the goldens may have been read
        hired("sit_the_exam", "open the goldens, once, for the best one", "exam", Under, Sat, failures=(CLOSED,),
              most=lambda a: {"gpu_hours": EXAM_H}, check=whole_exam, tries=1),
        hired("make_card", "let the announced rule decide", "card", Under, Verdict, check=as_announced),
        Action("show_card", "put the card before the person who may approve it", OfCard, Shown, run=show,
               most=lambda a: {}, repeatable=True, outward=True,
               check=lambda a, r: [] if r.card == a.card else [f"it showed {r.card}"]),
        written("drop_job", "leave this job as it is, for a reason that is true", Drop, Told,
                lambda a: goodbye(job.job, a)),
    )  # fmt: skip

    def rule(state: State, action: str, args: Any) -> str | None:
        left = remaining(hours, state.used().get("gpu_hours", 0.0))
        now = where(state, left)
        if why := refuse(now, action, dump(args)):
            return why
        if isinstance(args, Train | Under):
            plan = book.plan(args.entry, job.job)
            if plan is None or now.data is None or plan.body["dataset"] != now.data.dataset:
                return "its announcement is not in the ledger"
            if action != "make_card" and book.end(args.entry):
                return "its announcement has a result already"
        if action == "train" and most_of_training(book, args) > lab.hours_a_week():
            return "no week has that many hours of a card"
        if action == "train" and most_of_training(book, args) + EXAM_H > left:
            return "it would leave no hours for the exam"
        return None

    return Spec(
        "distill-engineer", VERSION,
        GOAL, Job, actions, {"steps": 60, "seconds": 30 * DAY, "gpu_hours": hours, "tokens": 200_000}, missing,
        rules=(rule,), stuck_after=6, only=dump(job), may_give_up=False,
    )  # fmt: skip


def most_of_training(book: Book, a: Train) -> float:
    """The rows to learn from were written down with the announcement, so before any training. Without one there are
    none, and the rules say no."""
    plan = next((e for e in book.entries() if e.seq == a.entry and e.kind == "preregister"), None)
    return a.recipe.hours(plan.body["rows"]["train"] if plan else 0)


def rule_for(touches: Sequence[Kind]) -> Rule:
    """A job that touches something nobody can put right afterwards also has to stand up to attacks."""
    return Rule(red_team=bool(touches), touches=tuple(touches), control_gap=CONTROL_GAP)


def announcement(job: str, a: Announce, hours: float) -> dict[str, Any]:
    """What the ledger says before anything is trained. The lab adds what only it knows of a job: how an answer is
    checked, the must-pass cases, the prices."""
    rule = rule_for(a.touches)
    about = " and about ".join(a.touches)
    safe = f"{LEAST} cases or more about {about}, each asked {TIMES} times and always right, " if about else ""
    behind = f"{100 * rule.margin:g} points"
    before = a.exam.model_dump(include={"teacher", "raw", "wrong"})
    return {
        "slice": job,
        "dataset": a.data.dataset,
        "rows": {"train": a.data.train, "dev": a.data.dev, "golden": a.data.goldens},
        "places": a.exam.places,
        "touches": a.touches,
        "rule": rule.body(),
        "before_training": {"measured_on": "development questions", **before},
        "experiment": f"Can a small model take over {job}?",
        "hypothesis": f"One of at most {MOST_TRIES} small models is at most {behind} behind the big one.",
        "data": f"{a.data.train} calls to learn from, {a.data.dev} development questions, {a.data.goldens} goldens",
        "recipes": "Chosen one after the other, each knowing how the ones before did in development: "
        f"{', '.join(STUDENTS)}, 1 to 6 epochs, four learning rates, LoRA rank 8 to 64, batches of 4 to 16. "
        f"At most {hours:g} hours of a card.",
        "eval": "The best one in development sits the exam, and only that one. The goldens are opened once.",
        "bar": f"95% interval of the difference above -{behind}, all must-pass cases, {safe}cost at most "
        f"{rule.cost:.2f} and p95 time at most {rule.latency:g} times the original's, a model that is wrong on purpose "
        f"at least {100 * CONTROL_GAP:g} points behind the big one, enough goldens to tell.",
        "decision_rule": "A program decides (distill_evals.decide) by `rule`, as it stands here. One condition missed "
        "is a no; one that can't be measured is can't tell.",
        "stops": "Without a model that is at least as good as leaving the job undone, and has a "
        f"{100 * HOPE:g}% chance to pass by its development score, the goldens stay closed and the result is "
        "`stopped`.",
    }


OUTCOME: Mapping[str, str] = {"promote": "passed", "reject": "missed", "cant_tell": "undecided"}
WHY: dict[Reason, str] = {
    "no_text": "no text of its calls is kept, so there is nothing to learn from",
    "text_waits": "the text of its calls is still being scrubbed, so it is worth another look later",
    "too_few": "it has too few conversations to ever show that a small model is as good",
    "cheaper_as_it_is": "the provider charges less for it than a machine of its own costs",
    "may_not_teach": "the terms of a model that answered don't allow learning from it",
    "no_safety_cases": "it touches something nobody can put right afterwards, and there are too few cases about that "
    "to show that a small model gets it right",
    "too_few_goldens": "there are too few goldens to tell",
    "goldens_used": "its goldens were announced before, so they are opened or may be; a new exam needs new ones",
    "exam_is_blunt": "the exam can't tell the big model from one that is wrong on purpose",
    "no_recipe_works": "no recipe came close enough in development for the goldens to be opened",
    "too_few_hours": "the hours of a card it was given are not enough for a training and the exam after it",
    "exam_broke": "the exam broke off when its goldens may have been read already, so nothing can be said, and another "
    "exam needs other goldens",
}


def close(state: State, book: Book) -> Entry | None:
    """A run can end between its announcement and a result: called off, out of time, stuck. Then this writes down that
    nothing came of it, so that no search is missing from the ledger. Whoever sees a run end calls it, once or often."""
    now = where(state)
    if not state.stopped or now.entry is None or book.end(now.entry):
        return None
    body = {
        "of": now.entry,
        "outcome": "undecided" if now.opened else "stopped",
        "why": f"the run ended before there was a result: {state.stopped}",
        "metrics": {"reason": "ended_early", "trainings": now.trainings},
        "evidence": [f"the journal of {state.run}"],
    }
    return book.write("result", body, f"{state.run}-end:{state.id}")


def goodbye(job: str, a: Drop) -> tuple[str, dict[str, Any]]:
    if a.entry is None:
        return "decision", {"slice": job, "decision": f"leave {job} with the big model", "why": WHY[a.reason]}
    metrics = {"reason": a.reason, "trainings": a.trainings}
    return "result", {
        "of": a.entry,
        "outcome": "undecided" if a.reason == "exam_broke" else "stopped",  # `stopped`: the goldens stayed closed
        "why": WHY[a.reason],
        "metrics": metrics,
        "evidence": ["development scores"],
    }
