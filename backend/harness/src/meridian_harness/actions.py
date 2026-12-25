"""What an agent may do: a fixed list of typed actions, and the task they serve."""

from __future__ import annotations

import datetime as dt
import enum
import json
import re
import types
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, StringConstraints

if TYPE_CHECKING:
    from meridian_harness.state import State


class Unfit(ValueError):
    """An action or a task that can't be run safely. Raised when it is put together, not when it runs."""


class _Outside:
    """Marks text a stranger may have written."""


def _tidy(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s.,;:!?'()%/+-]", " ", text).split())[:200]


Id = Annotated[str, StringConstraints(pattern=r"^[\w.:/@-]{1,160}$")]
Quoted = Annotated[str, AfterValidator(_tidy), _Outside()]
Cost = Mapping[str, float]
MOST_RESULT = 20_000  # characters of one result: a planner is not given a log file


@dataclass(frozen=True, slots=True)
class Done:
    result: BaseModel
    cost: Cost | None = None  # None: not known, so the most it could have cost is counted


@dataclass(frozen=True, slots=True)
class Failed:
    kind: str  # one of the action's own `failures`: this is all the planner is told
    detail: str = ""  # for people, in the journal
    again: bool = False  # worth another try as it is
    cost: Cost | None = None


@dataclass(frozen=True, slots=True)
class Pending:
    handle: str
    look_after_s: float = 60.0


Outcome = Done | Failed | Pending


@dataclass(frozen=True)
class Action:
    """`run` gets the arguments and a key that is this attempt's own. Whoever does the work should keep the key with it,
    so that `find` can tell after a crash whether it happened: an outcome, or None for certainly not.
    """

    name: str
    does: str  # one line, for the planner
    args: type[BaseModel]
    result: type[BaseModel]
    run: Callable[[Any, str], Outcome]
    most: Callable[[Any], Cost] = lambda args: {}
    look: Callable[[Any, str], Outcome] | None = None  # how is the work with this handle doing?
    find: Callable[[Any, str], Outcome | None] | None = None
    cancel: Callable[[Any, str], None] | None = None  # stop the work with this handle
    check: Callable[[Any, Any], list[str]] = lambda args, result: []  # what is wrong with a result; code, not opinion
    failures: tuple[str, ...] = ()
    repeatable: bool = False  # twice is the same as once
    outward: bool = False  # reaches people or can't be undone
    tries: int = 3
    timeout_s: float = 600.0

    def __post_init__(self) -> None:
        allow(self.result, f"{self.name}: result")
        if not (self.repeatable or self.find):
            raise Unfit(
                f"{self.name}: after a crash nobody could tell whether it happened (give `find`, or `repeatable`)"
            )
        if self.args.model_config.get("extra") != "forbid":
            raise Unfit(f'{self.name}: arguments it doesn\'t know must be refused (extra="forbid")')

    @property
    def quotes(self) -> bool:
        return allow(self.result, self.name)


@dataclass(frozen=True)
class Spec:
    """One kind of task. A run ends under the spec it began with, so new rules or checks mean a new version."""

    name: str
    version: int
    goal: str
    inputs: type[BaseModel]
    actions: tuple[Action, ...]
    budgets: Mapping[str, float]  # `steps` and `seconds` always; and one for everything an action or the planner costs
    done: Callable[[State], list[str]]  # what is still missing; nothing means the goal is met
    rules: tuple[Callable[[State, str, Any], str | None], ...] = ()  # a reason to refuse this action now, or None
    person: frozenset[str] = frozenset()  # actions that always wait for a person
    patience_s: float = 7 * 86400.0  # how long a question to a person stays open
    stuck_after: int = 5  # steps in a row that led nowhere

    def __post_init__(self) -> None:
        allow(self.inputs, f"{self.name}: inputs")
        if missing := {"steps", "seconds"} - set(self.budgets):
            raise Unfit(f"{self.name}: no limit for {', '.join(sorted(missing))}")
        if len(self.by_name) != len(self.actions) or "finish" in self.by_name or "give_up" in self.by_name:
            raise Unfit(f"{self.name}: two actions share a name")
        if unknown := self.person - set(self.by_name):
            raise Unfit(f"{self.name}: a person is asked about actions that don't exist: {', '.join(sorted(unknown))}")

    @property
    def by_name(self) -> dict[str, Action]:
        return {a.name: a for a in self.actions}

    @property
    def fingerprint(self) -> str:
        """What a run was started under, as far as it can be written down: names, shapes, limits and who is asked."""
        shape = {
            "name": self.name, "version": self.version, "goal": self.goal, "budgets": dict(self.budgets),
            "person": sorted(self.person), "inputs": self.inputs.model_json_schema(),
            "actions": [
                [a.name, a.args.model_json_schema(), a.result.model_json_schema(), a.outward] for a in self.actions
            ],
        }  # fmt: skip
        return digest(shape)


def digest(what: object) -> str:
    return sha256(json.dumps(what, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


SAFE = (int, float, bool, dt.datetime, dt.date, type(None))


def allow(shape: Any, where: str) -> bool:
    """Refuse a shape that could carry a stranger's words to the planner. True when it holds `Quoted` text."""
    origin, inside = typing.get_origin(shape), typing.get_args(shape)
    if origin is Annotated:
        marks = inside[1:]
        if any(isinstance(m, _Outside) for m in marks):
            return True
        if inside[0] is str and any(isinstance(m, StringConstraints) and m.pattern for m in marks):
            return False
        return allow(inside[0], where)
    if origin is Literal or shape in SAFE:
        return False
    if origin in (list, tuple, dict, typing.Union, types.UnionType):
        return any([allow(x, where) for x in inside if x is not Ellipsis])
    if isinstance(shape, type) and issubclass(shape, enum.Enum):
        return False
    if isinstance(shape, type) and issubclass(shape, BaseModel):
        found = [allow(_whole(f.annotation, f.metadata), f"{where}.{name}") for name, f in shape.model_fields.items()]
        return any(found)
    raise Unfit(f"{where} is {shape!r}: say what kind of text it is (Id, a Literal, or Quoted), so none gets in unseen")


def _whole(annotation: Any, marks: list[Any]) -> Any:
    """pydantic takes the marks off a field's type; put them back."""
    return Annotated[annotation, *marks] if marks else annotation


@dataclass(frozen=True, slots=True)
class Entry:
    n: int
    at: float
    kind: str
    body: dict[str, Any] = field(default_factory=dict)
