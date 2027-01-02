"""Joins rollouts to the gateway: which model gets a request, and what its answer means for the rollout."""

from __future__ import annotations

import logging
import random
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import partial
from typing import Any

from distill_core import clock
from distill_core.alike import alike
from distill_core.replies import fits
from distill_gateway.students import ORIGINAL, Ask, Plan, Result, Student

from distill_control.rollout import LIVE, Rollout, Seen, Stage

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Route:
    """One slice: the requests of one app's task whose first message begins with `opening` and ends with `ending`.

    An app files different prompts under one task name (DocuMind has ten kinds of `rewrite`). A student has learnt and
    was examined on one of them, so the name alone never sends it a request. With a card these are all of the app's own
    words around the conversation: when the app changes its instructions, its calls go back to the original.
    """

    rollout: Rollout
    student: Student
    opening: str
    reads: Mapping[str, Any]
    cases: list[dict[str, Any]] = field(default_factory=list)  # must-pass cases, for the live model
    ending: str = ""
    alert: Callable[[str], object] | None = None  # tells people something that is no move of the rollout
    from_people: bool = False  # it learned from people's records, so a deletion may reach it (distill_control.registry)
    weights: str = ""  # which ones the card is about
    tools: Sequence[Mapping[str, Any]] | None = (
        None  # the ones of its exam; None without a card, where it answers nobody
    )

    def covers(self, body: Mapping[str, Any]) -> bool:
        messages = body.get("messages")
        first = messages[0] if isinstance(messages, list) and messages else None
        text = first.get("content") if isinstance(first, dict) else None
        if not isinstance(text, str) or len(text) < len(self.opening) + len(self.ending):
            return False
        if self.tools is not None and not self._knows(body):
            return False
        return text.startswith(self.opening) and text.endswith(self.ending)

    def _knows(self, body: Mapping[str, Any]) -> bool:
        """A tool it has never seen might be one that gives money back. So is one that is now said to do more."""
        tools = body.get("tools") or []
        return not body.get("functions") and isinstance(tools, list) and all(t in (self.tools or ()) for t in tools)

    def readable(self, text: str) -> bool:
        return fits(text, self.reads)


Key = tuple[str, str, str]  # tenant, app, task


class Routes:
    """The gateway's router. Requests of tasks without a rollout go to the original model."""

    def __init__(self, routes: Mapping[Key, Route]) -> None:
        self._routes = dict(routes)
        self._lock = threading.Lock()  # every request waits for it, so nothing slow is done under it
        self._starting = threading.Lock()
        self._key: Key | None = None  # the one that is just being started
        self._stop: tuple[float, str] | None = None  # somebody said stop meanwhile
        self._held: dict[Key, str] = {}

    def __call__(self, ask: Ask) -> Plan:
        route = self._routes.get((ask.app.tenant, ask.app.name, ask.task or ""))
        if route is None or not route.covers(ask.body):
            return ORIGINAL
        with self._lock:
            stage, takes = route.rollout.stage, route.rollout.takes(ask.key)
            again = takes and route.rollout.wants_a_look(random.random())  # noqa: S311 - a draw, no secret
            held = self._held and (ask.app.tenant, ask.app.name, ask.task or "") in self._held
        if held:
            return Plan(readable=route.readable)
        if takes:
            second = partial(self._compare, route) if again else None
            return Plan(route.student, readable=route.readable, seen=partial(self._note, route), second=second)
        if stage is Stage.SHADOW:
            return Plan(shadow=route.student, readable=route.readable, second=partial(self._copied, route))
        return Plan(readable=route.readable)  # the original answers; the cache keeps it only if the app can read it

    def keys(self) -> list[Key]:
        return list(self._routes)

    def route(self, key: Key) -> Route:
        return self._routes[key]

    def live(self) -> dict[Key, Route]:
        with self._lock:
            return {k: r for k, r in self._routes.items() if r.rollout.stage in LIVE}

    def start(self, key: Key, at: float, card: str) -> None:
        """Takes as long as the disk needs to write it down, so it is not for the thread that serves requests."""
        if not self._starting.acquire(blocking=False):  # nor may many of them pile up behind a disk that hangs
            raise ValueError("another rollout is just being started")
        try:
            rollout = self._routes[key].rollout
            with self._lock:
                first = rollout.first_move(at, card)
                self._key, self._stop = key, None
                counts = rollout.watched.dump()
            if rollout.keep and rollout.watched.copies:
                rollout.keep(counts, True)  # what its live answers are held against has to outlast a restart
            if rollout.tell:
                rollout.tell(first)
            with self._lock:
                rollout.begin(first)
                if self._stop:
                    rollout.roll_back(*self._stop)
        finally:
            with self._lock:
                self._key = None
            self._starting.release()

    def roll_back(self, key: Key, at: float, why: str) -> bool:
        """Whether there was anything to take back. A model in shadow answers nobody, and goes on watching. One whose
        start is still being written down is taken back before it has answered anybody."""
        with self._lock:
            rollout = self._routes[key].rollout
            if key == self._key and rollout.stage not in LIVE:
                self._stop = self._stop or (at, why)
                return True
            if rollout.stage not in LIVE:
                return False
            rollout.roll_back(at, why)
            return True

    def hold(self, key: Key, why: str | None) -> None:
        """Keeps a small model from being asked anything, not even as a copy, without a word on its rollout: that goes
        on where it was once `why` is None again."""
        with self._lock:
            if why and self._held.get(key) != why:
                log.warning("%s: its small model is asked nothing, because %s", "/".join(key), why)
            if why:
                self._held[key] = why
            else:
                self._held.pop(key, None)

    def cases_asked(self, key: Key, at: float, wrong: Mapping[str, str]) -> None:
        with self._lock:
            self._routes[key].rollout.cases_asked(at, wrong)

    def look(self, tenant: str, app: str) -> list[dict[str, Any]]:
        now = clock.now()
        with self._lock:
            return [
                {
                    "task": task,
                    "opening": r.opening,
                    "student": r.rollout.student,
                    "stage": r.rollout.stage,
                    "share": r.rollout.share,
                    "waits_for": r.rollout.waits_for(now),
                    "held": self._held.get((t, a, task)),
                    "cases_checked": r.rollout.checked,
                    "compared": r.rollout.watched.copies,  # requests of its time in shadow that both answered
                    "card": r.rollout.approval,
                    "history": [asdict(e) for e in r.rollout.history],
                }
                for (t, a, task), r in self._routes.items()
                if (t, a) == (tenant, app)
            ]

    def _compare(self, route: Route, given: str, original: str) -> None:
        how = alike(given, original, route.reads)
        with self._lock:
            route.rollout.looked(clock.now(), how)

    def _copied(self, route: Route, copy: str, original: str) -> None:
        how = alike(copy, original, route.reads)
        with self._lock:
            route.rollout.copied(how)

    def _note(self, route: Route, r: Result) -> None:
        with self._lock:
            route.rollout.saw(
                Seen(
                    at=r.at + r.seconds,
                    readable=r.readable or r.error,  # one failure counts under one rule
                    error=r.error,
                    escalated=not r.used,
                    seconds=r.seconds,
                )
            )
