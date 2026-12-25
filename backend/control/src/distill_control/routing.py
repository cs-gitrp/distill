"""Joins rollouts to the gateway: which model gets a request, and what its answer means for the rollout."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from distill_gateway.students import ORIGINAL, Ask, Plan, Result, Student

from distill_control.rollout import Rollout, Seen, Stage

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Route:
    """One slice: a named task of one app."""

    rollout: Rollout
    student: Student
    readable: Callable[[str], bool]


Key = tuple[str, str, str]  # tenant, app, task


class Routes:
    """The gateway's router. Requests of tasks without a rollout go to the original model."""

    def __init__(self, routes: Mapping[Key, Route]) -> None:
        self._routes = dict(routes)
        self._lock = threading.Lock()

    def __call__(self, ask: Ask) -> Plan:
        route = self._routes.get((ask.app.tenant, ask.app.name, ask.task or ""))
        if route is None:
            return ORIGINAL
        with self._lock:
            stage, takes = route.rollout.stage, route.rollout.takes(ask.key)
        if takes:
            return Plan(student=route.student, readable=route.readable, seen=lambda r: self._note(route, r))
        if stage is Stage.SHADOW:
            return Plan(shadow=route.student, readable=route.readable)
        return ORIGINAL

    def keys(self) -> list[Key]:
        return list(self._routes)

    def start(self, key: Key, at: float, card: str) -> None:
        with self._lock:
            self._routes[key].rollout.start(at, card)

    def roll_back(self, key: Key, at: float, why: str) -> None:
        with self._lock:
            self._routes[key].rollout.roll_back(at, why)

    def look(self, tenant: str, app: str) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "task": task,
                    "student": r.rollout.student,
                    "stage": r.rollout.stage,
                    "share": r.rollout.share,
                    "card": r.rollout.approval,
                    "history": [asdict(e) for e in r.rollout.history],
                }
                for (t, a, task), r in self._routes.items()
                if (t, a) == (tenant, app)
            ]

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


def json_with(**fields: type) -> Callable[[str], bool]:
    """Checks that an answer is a JSON object holding these fields with something in them."""

    def readable(text: str) -> bool:
        try:
            answer = json.loads(text)
        except ValueError:
            return False
        return isinstance(answer, dict) and all(isinstance(v := answer.get(k), t) and v for k, t in fields.items())

    return readable
