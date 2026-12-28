"""What an agent may do: a fixed list of typed actions, and the task they serve."""

from __future__ import annotations

import datetime as dt
import enum
import json
import math
import re
import types
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    PlainSerializer,
    PlainValidator,
    StringConstraints,
    WrapSerializer,
    WrapValidator,
)

if TYPE_CHECKING:
    from meridian_harness.state import State


class Unfit(ValueError):
    """An action or a task that can't be run safely. Raised when it is put together, not when it runs."""


class _Outside:
    """Marks text a stranger may have written."""


def _tidy(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s.,;:!?'()%/+-]", " ", text).split())[:200]


ID = r"^[A-Za-z0-9_.:/@-]{1,160}$"
Id = Annotated[str, StringConstraints(pattern=ID)]  # a name our own systems made up. A sentence can look like one.
TheirId = Annotated[str, StringConstraints(pattern=ID), _Outside()]  # a name a stranger could choose: a repo, a file
Quoted = Annotated[str, AfterValidator(_tidy), _Outside()]
Cost = Mapping[str, float]
MOST_RESULT = 20_000  # characters of one result: a planner is not given a log file


@dataclass(frozen=True, slots=True)
class Done:
    result: BaseModel
    cost: Cost | None = None  # whatever it doesn't mention is counted at the most it could have been; free is 0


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
    so that `find` can tell after a crash whether it happened: an outcome, or None for "I don't have it". That is
    believed once the attempt can't be on its way any more, which is `timeout_s` after it began. What surely didn't
    happen comes back as `Failed`, and is tried again at once. A computer that was frozen for longer can still act
    late, so where twice would be bad, whoever does the work must refuse a key it has already seen.
    """

    name: str
    does: str  # one line, for the planner
    args: type[BaseModel]
    result: type[BaseModel]
    run: Callable[[Any, str], Outcome]
    most: Callable[[Any], Cost]  # the most it can cost with these arguments; {} says it is free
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
    only: Mapping[str, Any] | None = None  # the one set of inputs its actions were put together for, if there is one
    may_give_up: bool = True  # whether the planner can end a run because it says so

    def __post_init__(self) -> None:
        allow(self.inputs, f"{self.name}: inputs")
        if missing := {"steps", "seconds"} - set(self.budgets):
            raise Unfit(f"{self.name}: no limit for {', '.join(sorted(missing))}")
        if countable(self.budgets) is None:
            raise Unfit(f"{self.name}: a limit nobody could count to")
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
            "patience": self.patience_s, "stuck_after": self.stuck_after,
            "only": None if self.only is None else dict(self.only), "may_give_up": self.may_give_up,
            "actions": [
                [a.name, a.args.model_json_schema(), a.result.model_json_schema(), a.outward, a.repeatable, a.tries,
                 a.timeout_s, a.failures] for a in self.actions
            ],
        }  # fmt: skip
        return digest(shape)


def digest(what: object) -> str:
    return sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()


def countable(cost: object) -> dict[str, float] | None:
    """The same amounts, or None when nobody could count with them: a reservation is then spent whole."""
    try:
        amounts = {str(k): float(v) for k, v in cost.items() if isinstance(v, int | float)}  # type: ignore[attr-defined]
        ok = len(amounts) == len(cost) and all(math.isfinite(v) and v >= 0 for v in amounts.values())  # type: ignore[arg-type]
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    return amounts if ok else None


def sound(out: object) -> Outcome:
    """An outcome the journal can hold. Raises for anything else: then nobody knows how it ended."""
    match out:
        case Done(result, cost):
            return Done(result, countable(cost))
        case Failed(kind, detail, again, cost):
            return Failed(str(kind), str(detail), bool(again), countable(cost))
        case Pending(handle, after_s) if isinstance(handle, str) and math.isfinite(after_s):
            return Pending(handle, min(86400.0, max(0.0, float(after_s))))
    raise TypeError(f"{type(out).__name__} is no outcome")


CRUMB = 1e-9  # what is lost when shares are added up; no reason to refuse what fits exactly


def remaining(limit: float, used: float) -> float:
    """What is left of a limit, as everybody counts it: whoever plans, and the rules that check the plan."""
    return max(0.0, math.floor((limit - used) * 1e4 + 1e-5) / 1e4)


# these can put something else in the place of a value that was checked
SWAPS = (AfterValidator, BeforeValidator, PlainValidator, WrapValidator, PlainSerializer, WrapSerializer)
SAFE = (int, float, bool, dt.datetime, dt.date, type(None))


def allow(shape: Any, where: str) -> bool:
    """Refuse a shape that could carry a stranger's words to the planner. True when it holds `Quoted` text."""
    origin, inside = typing.get_origin(shape), typing.get_args(shape)
    if origin is Annotated:
        marks = inside[1:]
        if any(isinstance(m, _Outside) for m in marks):
            return True
        if any(isinstance(m, SWAPS) for m in marks):
            raise Unfit(f"{where}: it can show its value as something else")
        if inside[0] is str and any(isinstance(m, StringConstraints) and m.pattern == ID for m in marks):
            return False
        return allow(inside[0], where)
    if origin is Literal or shape in SAFE:
        return False
    if origin in (list, tuple, dict, typing.Union, types.UnionType):
        return any([allow(x, where) for x in inside if x is not Ellipsis])
    if isinstance(shape, type) and issubclass(shape, enum.Enum):
        if any("_missing_" in vars(c) for c in shape.__mro__ if c.__module__ != "enum"):
            raise Unfit(f"{where}: a choice that lets in what is not on its list")
        return False
    if isinstance(shape, type) and issubclass(shape, BaseModel):
        more = shape.__pydantic_decorators__
        if shape.model_config.get("extra") == "allow" or more.computed_fields:
            raise Unfit(f"{where}: it can show more than its fields say")
        if more.field_serializers or more.model_serializers or more.field_validators or more.validators:
            raise Unfit(f"{where}: it can show its fields as something else")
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
