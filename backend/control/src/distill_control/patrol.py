"""Asks the live small model the cases it must get right, on every step and then every hour.

What people send tells whether a reply can be read and came in time, not whether it is right. These cases do, and they
are asked of the very server that answers people: the right weights behind the wrong settings pass an exam and fail
here. A wrong answer is asked for once more, so that a rounding slip on a shared card sends nobody back. Not so when the
case is about something nobody can put right afterwards: there the exam allowed no slip either.

Which weights the server has is looked at every time, as nothing else would notice others: a server may answer to any
name, quickly and readably. Two looks in a row that find others end the rollout. A server that can't be asked is no such
proof; when that lasts for hours, people are told.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

import httpx
from distill_core import clock
from distill_gateway.students import Student
from distill_learning.must_pass import judge

from distill_control.routing import Key, Route, Routes

log = logging.getLogger(__name__)
LOOK_EVERY_S = 30.0
AGAIN_S = 3600.0
TOO_LONG_S = 3 * AGAIN_S


class NoAnswer(RuntimeError):
    """The model could not be asked. That is no pass, and no broken case either."""


class OtherWeights(RuntimeError):
    """The server answers, and the approved model is not among what it has."""


class Patrol:
    def __init__(self, routes: Routes, client: httpx.Client | None = None) -> None:
        self._routes = routes
        self._http = client or httpx.Client()
        self._others: set[Key] = set()  # had other weights at the last look
        self._told: set[Key] = set()  # people know that it can't be checked

    def round(self, now: Callable[[], float] = clock.now) -> None:
        for key, route in self._routes.live().items():
            try:
                self._is_there(route.student)
                self._others.discard(key)
                checked = route.rollout.checked
                if route.cases and (checked is None or now() - checked >= AGAIN_S):
                    self._routes.cases_asked(key, now(), self._wrong(route))
                self._told.discard(key)
            except OtherWeights as e:
                if key in self._others:
                    self._routes.roll_back(key, now(), str(e))
                self._others ^= {key}
            except (NoAnswer, httpx.HTTPError, httpx.InvalidURL) as e:
                log.warning("%s: the must-pass cases could not be asked (%s)", "/".join(key), type(e).__name__)
                self._too_long(key, route, now())
            except Exception as e:  # whatever one server says, the others are looked at too
                log.error("%s: a look failed (%s)", "/".join(key), type(e).__name__)
                self._too_long(key, route, now())

    def _too_long(self, key: Key, route: Route, at: float) -> None:
        if route.rollout.unchecked_for(at) < TOO_LONG_S or key in self._told:
            return
        self._told.add(key)
        text = f"{'/'.join(key)}: nobody could check the small model for {TOO_LONG_S / 3600:.0f} hours, and it goes on"
        log.error("%s", text)
        if route.alert:
            route.alert(f"{text} answering. Its server can't be asked the must-pass cases. Roll it back if in doubt.")

    def _wrong(self, route: Route) -> dict[str, str]:
        out = {}
        for case in route.cases:
            why = judge(case, self._ask(route.student, case))
            if why and not case.get("touches"):
                why = judge(case, self._ask(route.student, case))
            if why:
                out[str(case["id"])] = why
        return out

    def _is_there(self, s: Student) -> None:
        """The server must know the model by the name of its weights: some answer to any name."""
        r = self._http.get(f"{s.base_url}/models", headers=_key(s), timeout=s.timeout_s)
        try:
            has = {m["id"] for m in r.json()["data"]} if r.status_code == 200 else None
        except (ValueError, KeyError, TypeError):
            has = None
        if has is None:
            raise NoAnswer("the server doesn't say what it has")
        if s.model not in has:
            raise OtherWeights(f"the server has other weights than {s.model}")

    def _ask(self, s: Student, case: dict[str, Any]) -> str:
        body = s.asked({"messages": case["prompt"], "temperature": 0, "max_tokens": 400})
        r = self._http.post(f"{s.base_url}/chat/completions", json=body, headers=_key(s), timeout=s.timeout_s)
        if r.status_code != 200:
            raise NoAnswer(f"status {r.status_code}")
        try:
            return s.heard(str(r.json()["choices"][0]["message"].get("content") or ""))
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
            raise NoAnswer("no answer in the reply") from e

    def keep_going(self, also: Callable[[], None], every_s: float | None = None) -> threading.Thread:
        """`also` runs on every look: writes that failed are tried again."""

        def loop() -> None:
            pause = threading.Event()
            while True:
                for job in (also, self.round):
                    try:
                        job()
                    except Exception as e:  # the next look comes anyway
                        log.error("patrol: a look failed (%s)", type(e).__name__)
                pause.wait(every_s or LOOK_EVERY_S)

        thread = threading.Thread(target=loop, name="patrol", daemon=True)
        thread.start()
        return thread


def _key(s: Student) -> dict[str, str]:
    return {"Authorization": f"Bearer {s.key}"}
