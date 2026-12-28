"""Capture runs beside the request, never in front of it: a bounded buffer and a background writer."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import unicodedata
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Protocol
from urllib.parse import unquote

from distill_core.codes import Coder
from distill_core.events import CaptureEvent, Keep, Links

from .config import App

log = logging.getLogger(__name__)
BATCH = 100
BATCH_BYTES = 10_000_000  # one event more than this, so that a batch of long ones doesn't come on top of the memory
GIVE_UP = 3  # single events that fail one after another: then it is the store, not the events


class Sink(Protocol):
    def write(self, events: list[CaptureEvent]) -> None: ...


class Capture:
    """`put` never blocks and never raises. When the buffer is full, by number or by weight, the oldest events go, and
    are counted. Replies that are still coming in weigh too, and may take half of it."""

    def __init__(self, sink: Sink | None, size: int, memory: int = 400_000_000) -> None:
        self._sink = sink
        self._buffer: deque[CaptureEvent] = deque()
        self._size, self._memory = size, memory
        self._waiting = self._coming = 0  # bytes
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._writing: asyncio.Future[None] | None = None
        self._others: deque[tuple[Callable[[], Any], asyncio.Future[Any]]] = deque()
        self.written = self.dropped = self.failed = 0

    def put(self, event: CaptureEvent) -> None:
        if self._sink is None or event.keep is Keep.OFF:
            return
        while self._buffer and (
            len(self._buffer) >= self._size or self._waiting + self._coming + _weight(event) > self._memory
        ):
            self._next()
            self.dropped += 1
        self._buffer.append(event)
        self._waiting += _weight(event)
        self._wake.set()

    def lift(self, n: int) -> bool:
        """Whether there is room for so many more bytes of a reply that is coming in. Who gets it puts it down again."""
        if self._coming + n > self._memory // 2:
            return False
        self._coming += n
        return True

    def put_down(self, n: int) -> None:
        self._coming -= n

    def _next(self) -> CaptureEvent:
        event = self._buffer.popleft()
        self._waiting -= _weight(event)
        return event

    async def in_between[T](self, job: Callable[[], T], wait_s: float) -> T:
        """Do other slow work, such as an import, in the writer's own place while no request waits to be written. So the
        two never run side by side, and what has just happened goes first. Raises TimeoutError when its turn did not
        come in time: then it never will. A job that has begun is waited for."""
        done: asyncio.Future[T] = asyncio.get_running_loop().create_future()
        self._others.append(mine := (job, done))
        self._wake.set()
        await asyncio.wait({done}, timeout=wait_s)
        if mine in self._others:
            self._others.remove(mine)
            raise TimeoutError
        return await done

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        if self._writing:  # the batch it was writing when it was told to stop
            await self._writing
        while self._buffer:
            await self._flush()
        for _, done in self._others:
            done.set_exception(TimeoutError())
        self._others.clear()

    async def _run(self) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()
            while self._buffer or self._others:
                # taken out here, not when it starts: until then its caller may still take it back
                now = self._flush() if self._buffer else self._other(*self._others.popleft())
                self._writing = asyncio.ensure_future(now)
                await asyncio.shield(self._writing)  # `stop` ends the waiting, not the writing

    async def _other(self, job: Callable[[], Any], done: asyncio.Future[Any]) -> None:
        try:
            result = await asyncio.to_thread(job)
        except Exception as e:
            if not done.cancelled():
                done.set_exception(e)
        else:
            if not done.cancelled():
                done.set_result(result)

    async def _flush(self) -> None:
        assert self._sink is not None  # noqa: S101 - put() keeps the buffer empty without a sink
        batch: list[CaptureEvent] = []
        weight = 0
        while self._buffer and len(batch) < BATCH and weight < BATCH_BYTES:
            batch.append(event := self._next())
            weight += _weight(event)
        if await self._write(batch):
            return
        lost = failures = 0
        for i, event in enumerate(batch):  # one event the store can't take must not cost the others
            if failures == GIVE_UP:
                lost += len(batch) - i
                break
            stored = len(batch) > 1 and await self._write([event])
            failures = 0 if stored else failures + 1
            lost += not stored
        self.failed += lost
        if lost:
            log.error("capture: could not store %d of %d events", lost, len(batch))

    async def _write(self, events: list[CaptureEvent]) -> bool:
        assert self._sink is not None  # noqa: S101
        try:
            await asyncio.to_thread(self._sink.write, events)
        except Exception as e:
            # losing capture is allowed, failing a request is not. Only the kind: the text could quote a request.
            log.warning("capture: a write failed (%s)", type(e).__name__)
            return False
        self.written += len(events)
        return True

    def stats(self) -> dict[str, int]:
        return {
            "waiting": len(self._buffer),
            "written": self.written,
            "dropped": self.dropped,
            "failed": self.failed,
        }


def _weight(event: CaptureEvent) -> int:
    return len(event.request_body or b"") + len(event.response_body or b"")


LONGEST_ID = 5_000  # letters. A longer one is kept nowhere, so nothing is recorded that no deletion could name
MOST_ROUNDS = 8


class Unclear(ValueError):
    """A header that says two things, or an id that nobody can read for sure."""


def told(headers: Iterable[tuple[str, str]]) -> dict[str, str]:
    """What the request tells Distill. HTTP lets a header come as several lines: a list goes on in the next one, and
    anything else must say the same each time."""
    out: dict[str, str] = {}
    for name, value in headers:
        if not (name := name.lower()).startswith("x-distill-"):
            continue
        if name in out and name != "x-distill-sources" and out[name] != value:
            raise Unclear(name)
        out[name] = f"{out[name]},{value}" if name in out and name == "x-distill-sources" else value
    return out


def plain_id(raw: str) -> str:
    """An id as its records are filed. Headers only carry ASCII safely, so an app sends other letters percent-encoded.
    A deletion may name the same id either way, and must find the same records. A name can also have such a code of its
    own, like the file `report%20final.pdf`, and nobody can tell the two apart. So it is read until no code is left:
    then every way of writing it ends in the same place. One that takes longer to read is refused, because everybody
    else's calls wait meanwhile."""
    if len(raw) > 12 * LONGEST_ID:  # the most codes a letter can take
        raise Unclear("an id that is too long")
    try:
        for _ in range(MOST_ROUNDS):
            if (read := unquote(raw, errors="strict")) == raw:
                break
            raw = read
        else:
            raise Unclear("an id with codes of codes")
        raw.encode()  # half an emoji
    except UnicodeError as e:  # "M%FCller" is in an old encoding, and Möller would look the same to us
        raise Unclear("an id") from e
    name = unicodedata.normalize("NFC", raw).strip()  # é can be one letter or two
    if len(name) > LONGEST_ID:
        raise Unclear("an id that is too long")
    return name


def _header_id(raw: str | None) -> str:
    with contextlib.suppress(UnicodeError):  # sent as bare UTF-8 after all: the server read it as Latin-1
        raw = (raw or "").encode("latin-1").decode("utf-8")
    return plain_id(raw or "")


def _sources(headers: Mapping[str, str]) -> list[str]:
    ids = [_header_id(s) for s in (headers.get("x-distill-sources") or "").split(",")]
    return [s for s in ids if s and s != "none"]


def links_for(app: App, headers: Mapping[str, str], coder: Coder) -> Links:
    def code(kind: str, name: str) -> str | None:
        return coder.code(kind, app.tenant, found) if (found := _header_id(headers.get(name))) else None

    return Links(
        user=code("user", "x-distill-user"),
        conversation=code("conversation", "x-distill-conversation"),
        sources=tuple(sorted({coder.code("source", app.tenant, s) for s in _sources(headers)})),
    )


def can_be_found(headers: Mapping[str, str]) -> bool:
    """Whether a later deletion could find this call: it names its user and conversation, and its sources or that it has
    none."""
    named = all(_header_id(headers.get(h)) for h in ("x-distill-user", "x-distill-conversation"))
    sources = [_header_id(s) for s in (headers.get("x-distill-sources") or "").split(",")]
    # a document without an id, or one that is called "none", is one that a deletion can't find
    return named and (sources == ["none"] or not {"", "none"} & set(sources))


def keep_for(app: App, headers: Mapping[str, str]) -> Keep:
    """The least of what the app allows and what the request asks for. Anything unclear keeps less, never more."""
    order = [Keep.OFF, Keep.METADATA, Keep.CONTENT]
    asked = headers.get("x-distill-capture")
    if asked is not None and asked.strip().lower() not in {k.value for k in Keep}:
        return Keep.OFF
    if asked is None:
        wanted = Keep.METADATA if app.explicit_content else app.keep
    else:
        wanted = Keep(asked.strip().lower())
    keep = min(app.keep, wanted, key=order.index)
    if keep is Keep.CONTENT and app.explicit_content and not can_be_found(headers):
        return Keep.METADATA  # a record nobody could find again to delete is not kept
    return keep
