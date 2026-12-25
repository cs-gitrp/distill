"""Moves a slice from its original model to a student in steps, and back at once when something breaks (S7, S8).

shadow -> 1% -> 5% -> 25% -> 50% -> 100%. A step is left upwards only after enough requests and enough time without a
breach. A breach sends all traffic back to the original model and stays that way: starting again needs a new approval.

Rates are judged with a binomial test, not by the raw share: one bad reply out of ten is noise for a model that may
fail 1 in 200, five out of fifty are not. `ALARM` is how unlikely the count must be before it is called a breach.
"""

from __future__ import annotations

import hashlib
import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

STEPS = (0.01, 0.05, 0.25, 0.50, 1.0)
ALARM = 0.001


class Stage(StrEnum):
    SHADOW = "shadow"  # the student sees copies; people get the original
    CANARY = "canary"
    PRODUCTION = "production"
    ROLLED_BACK = "rolled_back"


@dataclass(frozen=True, slots=True)
class Limits:
    schema_failures: float = 0.005  # share of replies the app can't read
    errors: float = 0.01  # timeouts and server errors
    escalations: float = 0.10  # replies handed on to the original model
    slow_s: float = 5.0  # a reply slower than this is slow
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
    must_pass_broken: bool = False
    seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class Event:
    at: float
    stage: Stage
    share: float
    why: str


@dataclass(slots=True)
class Rollout:
    slice_id: str
    student: str
    approval: str | None  # hash of the approved evidence card
    limits: Limits = field(default_factory=Limits)
    steps: tuple[float, ...] = STEPS
    tell: Callable[[Event], None] | None = None
    stage: Stage = Stage.SHADOW
    history: list[Event] = field(default_factory=list)
    _step: int = -1
    _since: float = 0.0
    _count: int = 0
    _recent: deque[Seen] = field(default_factory=deque)

    @property
    def share(self) -> float:
        """Share of the slice's requests the student answers."""
        if self.stage is Stage.PRODUCTION:
            return 1.0
        return self.steps[self._step] if self.stage is Stage.CANARY else 0.0

    def start(self, at: float, card: str) -> None:
        """Leave shadow. Only for the evidence card a person approved."""
        if self.stage is not Stage.SHADOW:
            raise ValueError(f"a rollout that is {self.stage} can't be started again")
        if not self.approval or self.approval != card:
            raise PermissionError("nobody approved this evidence card")
        self._move(Stage.CANARY, 0, at, "approved")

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
        if self.stage not in (Stage.CANARY, Stage.PRODUCTION):
            return
        self._recent.append(s)
        self._count += 1
        while len(self._recent) > max(self.limits.windows):
            self._recent.popleft()
        if why := self._breach(s):
            self.roll_back(s.at, why)
            return
        ready = self._count >= self.limits.least_requests and s.at - self._since >= self.limits.least_s
        if ready and self.stage is Stage.CANARY:
            last = self._step == len(self.steps) - 1
            self._move(Stage.PRODUCTION if last else Stage.CANARY, self._step + (not last), s.at, "step held")

    def roll_back(self, at: float, why: str) -> None:
        if self.stage is not Stage.ROLLED_BACK:
            self._move(Stage.ROLLED_BACK, -1, at, why)

    def _breach(self, s: Seen) -> str | None:
        if s.must_pass_broken:
            return "a must-pass case was broken"
        rules: tuple[tuple[str, Callable[[Seen], bool], float], ...] = (
            ("replies the app can't read", lambda r: not r.readable, self.limits.schema_failures),
            ("errors", lambda r: r.error, self.limits.errors),
            ("handed on to the original", lambda r: r.escalated, self.limits.escalations),
            ("slow replies", lambda r: r.seconds > self.limits.slow_s, self.limits.slow),
        )
        for name, bad, allowed in rules:
            if not bad(s):  # a good result can't be what breaks a limit
                continue
            wrong = [bad(r) for r in reversed(self._recent)]
            for window in self.limits.windows:
                n, k = min(window, len(wrong)), sum(wrong[:window])
                if at_least(k, n, allowed) < ALARM:
                    return f"{name}: {k} of the last {n}, allowed {allowed:.1%}"
        return None

    def _move(self, stage: Stage, step: int, at: float, why: str) -> None:
        self.stage, self._step, self._since, self._count = stage, step, at, 0
        if stage is not Stage.PRODUCTION:
            self._recent.clear()
        event = Event(at, stage, self.share, why)
        self.history.append(event)
        if self.tell:
            self.tell(event)


def at_least(k: int, n: int, p: float) -> float:
    """Chance of k or more failures in n requests when each fails with chance p."""
    if k <= 0:
        return 1.0
    log_p, log_q = math.log(p), math.log1p(-p)
    below = sum(
        math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q)
        for i in range(k)
    )
    return max(0.0, 1.0 - below)
