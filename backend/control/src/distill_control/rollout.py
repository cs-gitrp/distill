"""Moves a slice from its original model to a student in steps, and back at once when something breaks (S7, S8).

shadow -> 1% -> 5% -> 25% -> 50% -> 100%. A step is left upwards only after enough requests and enough time, with every
rate within its limit, and with every must-pass case answered right by the live model. A breach sends all traffic back
to the original model and stays that way: starting again needs a new approval.

Going back and going up ask different questions. Back: is it as good as certain that a limit is broken? One bad reply
out of ten is noise for a model that may fail 1 in 200, five out of fifty are not, so that is a binomial test, and
`ALARM` is how unlikely the count must be. Up: is the share seen so far within the limit? A model that is only somewhat
too bad can go unproven for long, but it rarely climbs meanwhile.

Some of its answers get a second look: the original is asked the same afterwards, and both answers are compared as they
were in the exam (`distill_core.alike`) and in shadow (`distill_control.watched`). They are counted apart from the
requests, because there are few of them.
"""

from __future__ import annotations

import hashlib
import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from distill_core.alike import Usual

from distill_control.watched import KEPT_EVERY, Keep, Watched, at_least

STEPS = (0.01, 0.05, 0.25, 0.50, 1.0)
ALARM = 0.001
LOOKS = (20, 50, 200)  # the newest second looks, judged side by side
LEAST_LOOKS = 20  # per step
# How many standard errors below the exam send a model back: chance does that once in 10,000 times, and once in a
# million where it answers everybody, since that goes on for years. And how many keep it from going up.
LOWER, LOWER_FOR_GOOD, DOUBT = 3.72, 4.75, 2.33
OFTENER = {False: 1e-4, True: 1e-6}  # the same two chances for strange answers; True is for good


class Stage(StrEnum):
    SHADOW = "shadow"  # the student sees copies; people get the original
    CANARY = "canary"
    PRODUCTION = "production"
    ROLLED_BACK = "rolled_back"


LIVE = (Stage.CANARY, Stage.PRODUCTION)
LOOKED_AT = {Stage.CANARY: 0.10, Stage.PRODUCTION: 0.02}  # share of its answers. Each costs one call to the original


@dataclass(frozen=True, slots=True)
class Limits:
    schema_failures: float = 0.005  # share of replies the app can't read
    errors: float = 0.01  # timeouts and server errors
    escalations: float = 0.10  # replies handed on to the original model
    slow_s: float = 5.0  # a reply slower than this is slow; the evidence card says how slow
    slow: float = 0.05  # that share may be slow
    least_requests: int = 200  # per step
    least_s: float = 600.0  # per step
    windows: tuple[int, ...] = (50, 200, 1_000)  # newest requests, judged side by side: a long good past must not
    # hide a sudden failure, and a slow leak needs many requests to show


@dataclass(frozen=True, slots=True)
class Seen:
    """What happened to one request the student answered (or tried to)."""

    at: float
    readable: bool = True
    error: bool = False
    escalated: bool = False
    seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class Event:
    at: float
    stage: Stage
    share: float
    why: str


class WrongCard(Exception):
    """Not an OSError: a start may also fail because the disk refuses it, and that is something else."""


Rule = tuple[str, Callable[[Seen], bool], float]


@dataclass(slots=True)
class Rollout:
    slice_id: str
    student: str
    approval: str | None  # hash of the approved evidence card
    limits: Limits = field(default_factory=Limits)
    steps: tuple[float, ...] = STEPS
    tell: Callable[[Event], None] | None = None
    has_cases: bool = False  # must-pass cases are asked of the live model, and a step waits for them
    second: Mapping[str, Usual] = field(
        default_factory=dict
    )  # how alike the answers were in the exam, or no second looks
    stage: Stage = Stage.SHADOW
    history: list[Event] = field(default_factory=list)
    checked: float | None = None  # when the live model last answered every case right, on this step
    _step: int = -1
    _since: float = 0.0
    _count: int = 0
    _recent: deque[Seen] = field(default_factory=deque)
    _bad: list[int] = field(default_factory=lambda: [0, 0, 0, 0])  # how many of the recent ones, for each rule
    _looks: deque[dict[str, float]] = field(default_factory=lambda: deque(maxlen=max(LOOKS)))  # their places
    _looked: int = 0  # on this step
    keep: Keep | None = None  # writes the counts of copies and looks down, and waits for the disk if told to
    watched: Watched = field(init=False)
    _unkept: int = 0

    def __post_init__(self) -> None:
        self.watched = Watched(self.second)

    @property
    def share(self) -> float:
        """Share of the slice's requests the student answers."""
        if self.stage is Stage.PRODUCTION:
            return 1.0
        return self.steps[self._step] if self.stage is Stage.CANARY else 0.0

    def start(self, at: float, card: str) -> None:
        """Leave shadow. Only for the evidence card a person approved."""
        first = self.first_move(at, card)
        if self.tell:
            self.tell(first)  # before it happens: a start that can't be written down raises here, and isn't made
        self.begin(first)

    def first_move(self, at: float, card: str) -> Event:
        if self.stage is not Stage.SHADOW:
            raise ValueError(f"a rollout that is {self.stage} can't be started again")
        if not self.approval or self.approval != card:
            raise WrongCard("nobody approved this evidence card")
        if why := self.watched.against_the_exam(LOWER):
            raise ValueError(why)
        return Event(at, Stage.CANARY, self.steps[0], "approved")

    def begin(self, first: Event) -> None:
        self.watched.begin()
        self._unkept = 0
        self._go(first, 0)

    def copied(self, alike: Mapping[str, float]) -> None:
        """Take in how alike the two answers to one request were, while people only got the original's."""
        if self.stage is Stage.SHADOW and self.second:
            self.watched.copy(alike)
            self._note_down()

    def _note_down(self) -> None:
        self._unkept += 1
        if self.keep and self._unkept >= KEPT_EVERY[self.stage is Stage.SHADOW]:
            self._unkept = 0
            self.keep(self.watched.dump(), False)

    def resume(self, moves: Sequence[Event], at: float) -> None:
        """Go on where a server that stopped had got to. The step it was on starts over: its counts are gone."""
        if not moves:
            return
        last = moves[-1]
        if last.stage is Stage.CANARY:
            self._step = self.steps.index(last.share)  # ValueError when the steps were changed since
        self.stage, self._since, self.history = last.stage, at, list(moves)

    def takes(self, key: str) -> bool:
        """Whether the student answers this request. The same conversation always goes the same way at one share,
        and one that has moved to the student stays there as the share grows."""
        point = int.from_bytes(hashlib.blake2b(f"{self.slice_id}|{key}".encode(), digest_size=8).digest()) / 2**64
        return point < self.share

    def saw(self, s: Seen) -> None:
        """Take in one result, then roll back, move up or stay."""
        if self.stage not in LIVE:
            return
        self._recent.append(s)
        self._count += 1
        gone = self._recent.popleft() if len(self._recent) > max(self.limits.windows) else None
        for i, (_, bad, _) in enumerate(self._rules()):
            self._bad[i] += bad(s) - (gone is not None and bad(gone))
        if why := self._breach(s):
            self.roll_back(s.at, why)
        elif self.stage is Stage.CANARY and self._had_enough(s.at) and not self.waits_for(s.at):
            last = self._step == len(self.steps) - 1
            self._move(Stage.PRODUCTION if last else Stage.CANARY, self._step + (not last), s.at, "step held")

    def wants_a_look(self, chance: float) -> bool:
        """Whether this answer gets one. `chance` is drawn evenly between 0 and 1."""
        return bool(self.second) and chance < LOOKED_AT.get(self.stage, 0.0)

    def looked(self, at: float, alike: Mapping[str, float]) -> None:
        """Take in how alike the original's answer was to one that somebody got."""
        if self.stage not in LIVE or not self.second:
            return
        usual, for_good = self.watched.usual, self.stage is Stage.PRODUCTION
        self._looks.append({name: u.place(alike[name]) for name, u in usual.items()})
        self._looked += 1
        for name, u in usual.items():
            newest = [look[name] for look in reversed(self._looks)]
            for places in (newest[:window] for window in LOOKS):
                if u.lower_by(places) > (LOWER_FOR_GOOD if for_good else LOWER):
                    return self.roll_back(at, _unlike(name, places))
        if why := self.watched.look(alike, OFTENER[for_good]):
            return self.roll_back(at, why)
        self._note_down()

    def _had_enough(self, at: float) -> bool:
        return self._count >= self.limits.least_requests and at - self._since >= self.limits.least_s

    def cases_asked(self, at: float, wrong: Mapping[str, str]) -> None:
        """The live model was asked every must-pass case; `wrong` holds what it got wrong."""
        if self.stage not in LIVE:
            return
        if wrong:
            first, more = next(iter(wrong)), len(wrong) - 1
            self.roll_back(at, f"must-pass case {first} was broken" + (f", and {more} more" if more else ""))
        else:
            self.checked = at

    def unchecked_for(self, at: float) -> float:
        """Seconds since the live model last got every case right, or since it began to answer this many people."""
        return at - max(self.checked or 0.0, self._since)

    def waits_for(self, at: float) -> list[str]:
        """What still keeps this step from being left, in words."""
        if self.stage is Stage.SHADOW:
            return [why] if (why := self.watched.against_the_exam(LOWER)) else []
        if self.stage is not Stage.CANARY:
            return []
        out = []
        if (n := self.limits.least_requests - self._count) > 0:
            out.append(f"{n} more requests")
        if (s := self.limits.least_s - (at - self._since)) > 0:
            out.append(f"{math.ceil(s / 60)} more minutes")
        if self.has_cases and self.checked is None:
            out.append("the must-pass cases")
        if self.second and (m := LEAST_LOOKS - self._looked) > 0:
            out.append(f"{m} more second looks")
        for name, usual in self.watched.usual.items():
            if usual.lower_by(places := [look[name] for look in self._looks]) > DOUBT:
                out.append(_unlike(name, places))
        n = len(self._recent)  # the steps before count as well: 200 replies alone say little
        for k, (name, _, allowed) in zip(self._bad, self._rules(), strict=True):
            if k > allowed * n:
                out.append(f"{name}: {k} of the last {n}, allowed {allowed:.1%}")
        return out

    def roll_back(self, at: float, why: str) -> None:
        if self.stage is not Stage.ROLLED_BACK:
            self._move(Stage.ROLLED_BACK, -1, at, why)

    def _rules(self) -> tuple[Rule, ...]:
        return (
            ("replies the app can't read", lambda r: not r.readable, self.limits.schema_failures),
            ("errors", lambda r: r.error, self.limits.errors),
            ("handed on to the original", lambda r: r.escalated, self.limits.escalations),
            ("slow replies", lambda r: r.seconds > self.limits.slow_s, self.limits.slow),
        )

    def _breach(self, s: Seen) -> str | None:
        for name, bad, allowed in self._rules():
            if not bad(s):  # a good result can't be what breaks a limit
                continue
            wrong = [bad(r) for r in reversed(self._recent)]
            for window in self.limits.windows:
                n, k = min(window, len(wrong)), sum(wrong[:window])
                if at_least(k, n, allowed) < ALARM:
                    return f"{name}: {k} of the last {n}, allowed {allowed:.1%}"
        return None

    def _move(self, stage: Stage, step: int, at: float, why: str) -> None:
        share = {Stage.CANARY: self.steps[step], Stage.PRODUCTION: 1.0}.get(stage, 0.0)
        self._go(move := Event(at, stage, share, why), step)
        if self.tell:  # after it happened: nothing may stand in the way of a rollback
            self.tell(move)

    def _go(self, move: Event, step: int) -> None:
        self.stage, self._step, self._since, self._count, self._looked = move.stage, step, move.at, 0, 0
        if (
            move.stage not in LIVE
        ):  # between steps the newest results stay: a leak must not start from nothing each time
            self._recent.clear()
            self._looks.clear()
            self.watched.end()
            self._bad = [0, 0, 0, 0]
        if move.stage is Stage.CANARY:
            self.checked = None
        self.history.append(move)


def _unlike(name: str, places: Sequence[float]) -> str:
    n, mean = len(places), sum(places) / len(places)
    return (
        f"answers less like the original's in “{name}” than before it went live: "
        f"the last {n} stand at {100 * mean:.0f} of 100, and 50 is usual"
    )
