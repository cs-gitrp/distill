"""Asking a student model, in place of the original or next to it.

The student is never the last word: a reply that is late, broken or not in the shape the app reads is thrown away and
the original model answers, as if the student had not been asked. The shadow copy runs after the reply has gone out.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import Any

import httpx

from .config import App

log = logging.getLogger(__name__)
MAX_SHADOWS = 8  # at the same time; more are skipped, not queued


@dataclass(frozen=True, slots=True)
class Student:
    name: str
    base_url: str
    model: str
    key: str = "none"
    timeout_s: float = 5.0
    drop: tuple[str, ...] = ("reasoning_effort",)  # settings only the original understands


@dataclass(frozen=True, slots=True)
class Ask:
    """What a router may look at."""

    app: App
    task: str | None
    key: str  # the same for every request of a conversation
    body: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Result:
    """How one try of the student went."""

    student: str
    at: float
    seconds: float
    readable: bool
    error: bool
    shadow: bool

    @property
    def used(self) -> bool:
        return self.readable and not self.error


@dataclass(frozen=True, slots=True)
class Plan:
    student: Student | None = None  # answers this request
    shadow: Student | None = None  # gets a copy of it
    readable: Callable[[str], bool] = bool  # whether the app could read this answer
    seen: Callable[[Result], None] | None = None


ORIGINAL = Plan()
Router = Callable[[Ask], Plan]


@dataclass(frozen=True, slots=True)
class Answer:
    result: Result
    request: bytes
    reply: bytes
    status: int


async def ask_student(
    http: httpx.AsyncClient, student: Student, plan: Plan, body: dict[str, Any], shadow: bool = False
) -> Answer:
    """Never raises for anything the student does."""
    at, started = time.time(), time.perf_counter()
    sent = {k: v for k, v in body.items() if k not in student.drop} | {"model": student.model, "stream": False}
    sent.pop("stream_options", None)
    request, reply, status = json.dumps(sent, ensure_ascii=False).encode(), b"", 0
    readable = False
    try:
        async with asyncio.timeout(student.timeout_s):
            r = await http.post(
                f"{student.base_url}/chat/completions",
                content=request,
                headers={"Authorization": f"Bearer {student.key}", "Content-Type": "application/json"},
            )
        reply, status = r.content, r.status_code
        if status == 200:
            readable = _readable(plan, reply)
    except (httpx.HTTPError, TimeoutError) as e:
        log.warning("student %s did not answer (%s)", student.name, type(e).__name__)
    result = Result(student.name, at, time.perf_counter() - started, readable, status != 200, shadow)
    if plan.seen:
        try:
            plan.seen(result)
        except Exception as e:  # keeping count must not cost anyone their answer
            log.error("student %s: could not note a result (%s)", student.name, type(e).__name__)
    return Answer(result, request, reply, status)


def _readable(plan: Plan, reply: bytes) -> bool:
    try:
        choice = json.loads(reply)["choices"][0]
        text = choice["message"].get("content") or ""
        # a cut-off answer can still look fine
        return choice.get("finish_reason") in ("stop", "tool_calls") and bool(plan.readable(text))
    except Exception:
        return False


class Shadows:
    """Runs copies in the background, a few at a time."""

    def __init__(self) -> None:
        self._running: set[asyncio.Task[None]] = set()
        self.skipped = 0

    def run(self, work: Coroutine[Any, Any, None]) -> None:
        if len(self._running) >= MAX_SHADOWS:
            self.skipped += 1
            work.close()
            return
        task = asyncio.create_task(work)
        self._running.add(task)
        task.add_done_callback(self._done)

    def _done(self, task: asyncio.Task[None]) -> None:
        self._running.discard(task)
        if not task.cancelled() and (e := task.exception()):
            log.error("shadow: a copy failed (%s)", type(e).__name__)

    async def stop(self) -> None:
        for task in self._running:
            task.cancel()
        await asyncio.gather(*self._running, return_exceptions=True)
