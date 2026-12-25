"""Asks the live small model the cases it must get right, on every step and then every hour.

What people send tells whether a reply can be read and came in time, not whether it is right. These cases do, and they
are asked of the very server that answers people: the right weights behind the wrong settings pass an exam and fail
here. A wrong answer is asked for once more, so that a rounding slip on a shared card sends nobody back.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import httpx
from distill_gateway.students import Student
from distill_learning.must_pass import judge

from distill_control.routing import Route, Routes

log = logging.getLogger(__name__)
LOOK_EVERY_S = 30.0
AGAIN_S = 3600.0


class NoAnswer(RuntimeError):
    """The model could not be asked. That is no pass, and no broken case either."""


class Patrol:
    def __init__(self, routes: Routes, client: httpx.Client | None = None) -> None:
        self._routes = routes
        self._http = client or httpx.Client()

    def round(self, now: Callable[[], float] = time.time) -> None:
        for key, route in self._routes.live().items():
            checked = route.rollout.checked
            if not route.cases or (checked is not None and now() - checked < AGAIN_S):
                continue
            try:
                wrong = self._wrong(route)
            except (NoAnswer, httpx.HTTPError, httpx.InvalidURL) as e:
                log.warning("%s: the must-pass cases could not be asked (%s)", "/".join(key), type(e).__name__)
                continue
            self._routes.cases_asked(key, now(), wrong)

    def _wrong(self, route: Route) -> dict[str, str]:
        self._is_there(route.student)
        out = {}
        for case in route.cases:
            if judge(case, self._ask(route.student, case)) and (why := judge(case, self._ask(route.student, case))):
                out[str(case["id"])] = why
        return out

    def _is_there(self, s: Student) -> None:
        """The server must know the model by the name of its weights: some answer to any name."""
        r = self._http.get(f"{s.base_url}/models", headers=_key(s), timeout=s.timeout_s)
        if r.status_code != 200 or s.model not in {m.get("id") for m in r.json()["data"]}:
            raise NoAnswer(f"the server does not have {s.model}")

    def _ask(self, s: Student, case: dict[str, Any]) -> str:
        body = s.asked({"messages": case["prompt"], "temperature": 0, "max_tokens": 400})
        r = self._http.post(f"{s.base_url}/chat/completions", json=body, headers=_key(s), timeout=s.timeout_s)
        if r.status_code != 200:
            raise NoAnswer(f"status {r.status_code}")
        try:
            return str(r.json()["choices"][0]["message"].get("content") or "")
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
