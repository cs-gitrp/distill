"""A small world to act on, a task in it, and a process that can die at any write."""

import contextlib
from typing import Literal

from meridian_harness import Action, Done, Id, Pending, Proposal, Spec
from meridian_harness.journal import Journal
from pydantic import BaseModel, ConfigDict, Field


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Train(Args):
    rows: int = Field(ge=1, le=10_000)
    rate: Literal["low", "high"] = "low"


class Publish(Args):
    model: Id


class Look(Args):
    pass


class Trained(BaseModel):
    model: Id
    score: float


class Published(BaseModel):
    url: Id


class Seen(BaseModel):
    rows: int


class World:
    """Keeps what really happened. It never refuses to do a thing twice, so that doing it twice shows."""

    def __init__(self):
        self.now = 1000.0
        self.jobs = {}
        self.happened = []

    def clock(self):
        return self.now

    # training: takes an hour somewhere else. Keys are kept without the part that no two runs share
    def train(self, a, key):
        key = key.partition(":")[0]
        self.happened.append(("train", key))
        self.jobs[key] = {"at": self.now, "rows": a.rows, "stopped": False}
        return Pending(key, 600)

    def look(self, a, handle):
        job = self.jobs[handle]
        if self.now < job["at"] + 3600:
            return Pending(handle, 600)
        return Done(Trained(model=f"m-{handle}", score=0.9 if a.rate == "low" else 0.2), {"gpu_hours": 1.0})

    def find_job(self, a, key):
        key = key.partition(":")[0]
        return Pending(key, 0) if key in self.jobs else None

    def stop_job(self, a, handle):
        self.jobs[handle]["stopped"] = True

    # publishing: at once, and it can't be taken back
    def publish(self, a, key):
        key = key.partition(":")[0]
        self.happened.append(("publish", key))
        return Done(Published(url=f"site/{a.model}"), {})

    def find_publish(self, a, key):
        there = ("publish", key.partition(":")[0]) in self.happened
        return Done(Published(url=f"site/{a.model}"), {}) if there else None

    def count(self, a, key):
        return Done(Seen(rows=500), {})


def spec(w, **more):
    def done(state):
        return [] if state.results("publish") else ["a published model"]

    def good_enough(args, result):
        return [] if result.score >= 0.5 else [f"score {result.score} is under 0.5"]

    actions = (
        Action("count", "count the rows", Look, Seen, w.count, lambda a: {}, repeatable=True),
        Action(
            "train", "train a model", Train, Trained, w.train, most=lambda a: {"gpu_hours": 2.0}, look=w.look,
            find=w.find_job, cancel=w.stop_job, check=good_enough, failures=("out_of_memory",),
        ),
        Action(
            "publish", "show it to people", Publish, Published, w.publish, lambda a: {}, find=w.find_publish,
            outward=True,
        ),
    )  # fmt: skip
    given = {
        "name": "demo", "version": 1, "goal": "a published model", "inputs": Look, "actions": actions,
        "budgets": {"steps": 12, "seconds": 86_400, "gpu_hours": 6, "tokens": 10_000}, "done": done,
        "person": frozenset({"publish"}),
    }  # fmt: skip
    return Spec(**given | more)


def says(action, **args):
    return Proposal({"action": action, "args": args}, {"tokens": 100})


def sensible(seen):
    """Count, train, publish what was trained."""
    done = {s["action"]: s for s in seen["steps"] if s["ended"] == "done"}
    if "count" not in done:
        return says("count")
    if "train" not in done:
        return says("train", rows=done["count"]["result"]["rows"])
    return says("publish", model=done["train"]["result"]["model"])


class Crash(BaseException):
    """The process is gone: nothing catches this, and nothing is tidied up."""


class Dying(Journal):
    """Dies at the `at`-th transaction, just before it is on the disk or just after."""

    def __init__(self, *args, at=None, after=False, **kwargs):
        self.count, self.at, self.after, self.dead = 0, None, after, False
        super().__init__(*args, **kwargs)
        self.count, self.at = 0, at

    @contextlib.contextmanager
    def _open(self):
        if self.dead:
            raise Crash
        self.count += 1
        last = self.count == self.at
        with super()._open() as db:
            yield db
            if last and not self.after:
                self.dead = True
                raise Crash
        if last:
            self.dead = True
            raise Crash
