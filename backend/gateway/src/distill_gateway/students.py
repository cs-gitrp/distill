"""Asking a student model, in place of the original or next to it.

The student is never the last word: a reply that is late, broken or not in the shape the app reads is thrown away and
the original model answers, as if the student had not been asked. Whether that counts against the student is known only
once the original has answered: a request that both refuse, or that asks for fewer words than any answer needs, is not
the student's fault. The shadow copy runs after the reply has gone out, and so does a second look: then the original is
asked what the student has answered, to compare the two.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx
from distill_core import clock
from distill_core.frames import Swap
from distill_core.shapes import Shape

from .config import App

log = logging.getLogger(__name__)
MAX_SHADOWS = 8  # at the same time; more are skipped, not queued
SECOND_LOOK_S = 60.0  # nobody waits for it
CUT = re.compile(rb'"finish_reason"\s*:\s*"length"')


@dataclass(frozen=True, slots=True)
class Student:
    name: str
    base_url: str
    model: str
    key: str = field(default="none", repr=False)
    timeout_s: float = 5.0
    drop: tuple[str, ...] = ("reasoning_effort",)  # settings only the original understands
    add: Mapping[str, Any] = field(default_factory=dict)  # what it was asked with in its exam
    words: Swap | None = None  # the instructions it was examined with, when they are not the app's own (ADR-0024)
    shape: Shape | None = None  # when it learned to leave out the wrapping of a reply (ADR-0025)

    def asked(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """The app's request as this model gets it. Raises `OtherWords` for one that `words` were not made for."""
        kept = {k: v for k, v in body.items() if k not in (*self.drop, "stream_options")}
        if self.words:
            kept["messages"] = self.words.put(body.get("messages"))
        return kept | dict(self.add) | {"model": self.model, "stream": False}

    def heard(self, text: str) -> str:
        """What the app gets to read of an answer."""
        return self.shape.expand(text) if self.shape else text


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
    refused: bool = False  # the server called the request itself wrong (4xx)
    cut: bool = False  # it ran out of the words the request allows

    @property
    def used(self) -> bool:
        return self.readable and not self.error

    def excused(self, status: int, reply_end: bytes) -> bool:
        """Whether the original did no better with the same request."""
        return (self.refused and refuses(status)) or (self.cut and bool(CUT.search(reply_end)))


def refuses(status: int) -> bool:
    return status in (400, 413, 422)


@dataclass(frozen=True, slots=True)
class Plan:
    student: Student | None = None  # answers this request
    shadow: Student | None = None  # gets a copy of it
    readable: Callable[[str], bool] = bool  # whether the app could read this answer
    seen: Callable[[Result], None] | None = None
    # gets the student's answer and the original's to the same request, a moment after somebody was given one of them
    second: Callable[[str, str], None] | None = None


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
    at, started = clock.now(), time.perf_counter()
    # plain ASCII: a half letter, which JSON allows and UTF-8 doesn't, goes through as it came
    request, reply, status = json.dumps(student.asked(body)).encode(), b"", 0
    readable = cut = False
    try:
        async with asyncio.timeout(student.timeout_s):
            r = await http.post(
                f"{student.base_url}/chat/completions",
                content=request,
                headers={"Authorization": f"Bearer {student.key}", "Content-Type": "application/json"},
            )
        reply, status = r.content, r.status_code
        if status == 200:
            reply = _heard(student, reply)
            readable, cut = _readable(plan, reply), bool(CUT.search(reply))
    except (httpx.HTTPError, httpx.InvalidURL, TimeoutError) as e:
        log.warning("student %s did not answer (%s)", student.name, type(e).__name__)
    took = time.perf_counter() - started
    return Answer(
        Result(student.name, at, took, readable, status != 200, shadow, refuses(status), cut), request, reply, status
    )


def the_original(app: App, model: object) -> Student:
    """The app's own model as somebody who can be asked in the background, with every setting of the app."""
    return Student("original", app.base_url, str(model), app.upstream_key, timeout_s=SECOND_LOOK_S, drop=())


def compare(plan: Plan, students: Answer, originals: bytes) -> None:
    """Only two answers that the app can read say something about each other."""
    if plan.second and students.result.used and _readable(plan, originals):
        plan.second(_text(students.reply), _text(originals))


def note(plan: Plan, result: Result) -> None:
    """Tell the rollout how it went. Keeping count must not cost anyone their answer."""
    if plan.seen:
        try:
            plan.seen(result)
        except Exception as e:
            log.error("student %s: could not note a result (%s)", result.student, type(e).__name__)


def _heard(student: Student, reply: bytes) -> bytes:
    """The reply with every answer in it as the app reads it. A broken one goes on as it came, to be found out next."""
    if not student.shape:
        return reply
    try:
        whole = json.loads(reply)
        for choice in whole["choices"]:
            if isinstance(text := choice["message"].get("content"), str):
                choice["message"]["content"] = student.heard(text)
        return json.dumps(whole).encode()
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return reply


def _text(reply: bytes) -> str:
    return str(json.loads(reply)["choices"][0]["message"].get("content") or "")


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
