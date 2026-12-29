"""Capture runs beside the request, never in front of it: a bounded buffer, and two writers in the background. One
stores the counts of a call as soon as it is over. The other adds the text, which is scrubbed first and takes long."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import unicodedata
from collections import deque
from collections.abc import Callable, Coroutine, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any, Protocol
from urllib.parse import unquote

from distill_core.codes import Coder
from distill_core.events import CaptureEvent, Keep, Links

from .config import App

log = logging.getLogger(__name__)
BATCH = 100
BATCH_BYTES = 10_000_000  # one event more than this, so that long ones can still make room for each other
# single events that fail one after another, and take so long: then it is the store, not the events. One that is refused
# for what it says is refused at once
GIVE_UP, GIVE_UP_S = 3, 1.0
LAST_TEXTS_S = 45.0  # what a stop gives the texts that still wait. Whoever stops us waits for a minute


class Sink(Protocol):
    def write(self, events: list[CaptureEvent]) -> Sequence[CaptureEvent] | None:
        """Gives back those whose text it takes later, one by one, by `add_text`."""

    def add_text(self, event: CaptureEvent) -> None: ...


class Capture:
    """`put` never blocks and never raises. When there is too much, by number or by weight, the oldest texts go first:
    their calls keep their counts. Whole records go last. Both are counted. Replies that are still coming in weigh too,
    and may take half of the room."""

    def __init__(self, sink: Sink | None, size: int, memory: int = 400_000_000) -> None:
        self._sink = sink
        self._buffer: deque[CaptureEvent] = deque()
        self._texts: deque[CaptureEvent] = deque()  # their counts are stored
        self._size, self._memory = size, memory
        self._waiting = self._coming = 0  # bytes, with those that are being written
        self._wake, self._wake_texts = asyncio.Event(), asyncio.Event()
        self._tasks: list[asyncio.Task[None]] = []
        self._going: dict[asyncio.Event, asyncio.Future[None]] = {}  # what each of the two is at
        self._others: deque[tuple[Callable[[], Any], asyncio.Future[Any]]] = deque()
        self._writing = self._scrubbing = 0
        self.written = self.dropped = self.failed = self.texts = self.texts_dropped = 0

    def put(self, event: CaptureEvent) -> None:
        if self._sink is None or event.keep is Keep.OFF:
            return
        self._buffer.append(event)
        self._waiting += _weight(event)
        while self._waiting + self._coming > self._memory and self._let_a_text_go():
            pass
        if len(self._buffer) > self._size:
            self._waiting -= _weight(self._buffer.popleft())
            self.dropped += 1
        self._wake.set()

    def _let_a_text_go(self) -> bool:
        if self._texts:
            self._waiting -= _weight(self._texts.popleft())
        else:  # the store is slow, or stands still
            i = next((i for i, e in enumerate(self._buffer) if _weight(e)), None)
            if i is None:
                return False
            self._waiting -= _weight(self._buffer[i])
            self._buffer[i] = replace(self._buffer[i], request_body=None, response_body=None)
        self.texts_dropped += 1
        return True

    def lift(self, n: int) -> bool:
        """Whether there is room for so many more bytes of a reply that is coming in. Who gets it puts it down again."""
        if self._coming + n > self._memory // 2:
            return False
        self._coming += n
        return True

    def put_down(self, n: int) -> None:
        self._coming -= n

    async def in_between[T](self, job: Callable[[], T], wait_s: float) -> T:
        """Do other slow work, such as an import, in the place of the one who scrubs, while no text waits there. So
        there is one who scrubs at a time, and what has just happened goes first. Raises TimeoutError when its turn did
        not come in time: then it never will. A job that has begun is waited for."""
        done: asyncio.Future[T] = asyncio.get_running_loop().create_future()
        self._others.append(mine := (job, done))
        self._wake_texts.set()
        await asyncio.wait({done}, timeout=wait_s)
        if mine in self._others:
            self._others.remove(mine)
            raise TimeoutError
        return await done

    async def start(self) -> None:
        lanes = (self._wake, self._next_batch), (self._wake_texts, self._next_text)
        self._tasks = [asyncio.create_task(self._work(*lane)) for lane in lanes]

    async def stop(self, texts_s: float = LAST_TEXTS_S) -> None:
        """All counts are written, however many they are, and then as many texts as there is time for."""
        end = asyncio.get_running_loop().time() + texts_s
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        for _, done in self._others:
            done.set_exception(TimeoutError())
        self._others.clear()
        if counting := self._going.get(self._wake):  # the batch it was writing when it was told to stop
            await counting
        while self._buffer:
            await self._flush()
        begun = {f for f in [self._going.get(self._wake_texts)] if f and not f.done()}
        while (begun or self._texts) and (left := end - asyncio.get_running_loop().time()) > 0:
            begun = begun or {asyncio.ensure_future(self._text(self._texts.popleft()))}
            _, begun = await asyncio.wait(begun, timeout=left)
        if lost := len(self._texts) + len(begun):
            log.warning("capture: %d texts were not scrubbed before the end; their counts are kept", lost)

    async def _work(self, wake: asyncio.Event, following: Callable[[], Coroutine[Any, Any, None] | None]) -> None:
        while True:
            await wake.wait()
            wake.clear()
            while (job := following()) is not None:
                self._going[wake] = asyncio.ensure_future(job)
                await asyncio.shield(self._going[wake])  # `stop` ends the waiting, not the writing

    def _next_batch(self) -> Coroutine[Any, Any, None] | None:
        return self._flush() if self._buffer else None

    def _next_text(self) -> Coroutine[Any, Any, None] | None:
        # taken out here, not when it starts: until then its caller may still take it back
        if self._texts:
            return self._text(self._texts.popleft())
        return self._other(*self._others.popleft()) if self._others else None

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
        batch: list[CaptureEvent] = []
        weight = 0
        while self._buffer and len(batch) < BATCH and weight < BATCH_BYTES:
            batch.append(event := self._buffer.popleft())
            weight += _weight(event)
        self._writing = len(batch)
        if not await self._write(batch):
            lost, failures, failing_since = 0, 0, time.monotonic()
            for i, event in enumerate(batch):  # one event the store can't take must not cost the others
                if failures >= GIVE_UP and time.monotonic() - failing_since > GIVE_UP_S:
                    lost += len(batch) - i
                    break
                stored = len(batch) > 1 and await self._write([event])
                failures = 0 if stored else failures + 1
                failing_since = time.monotonic() if stored else failing_since
                lost += not stored
            self.failed += lost
            if lost:
                log.error("capture: could not store %d of %d events", lost, len(batch))
        self._waiting -= weight
        self._writing = 0

    async def _write(self, events: list[CaptureEvent]) -> bool:
        assert self._sink is not None  # noqa: S101 - put() keeps the buffer empty without a sink
        try:
            later = await asyncio.to_thread(self._sink.write, events)
        except Exception as e:
            # losing capture is allowed, failing a request is not. Only the kind: the text could quote a request.
            log.warning("capture: a write failed (%s)", type(e).__name__)
            return False
        self.written += len(events)
        for event in later or ():
            self._texts.append(event)
            self._waiting += _weight(event)
            if len(self._texts) > self._size:
                self._let_a_text_go()
            self._wake_texts.set()
        return True

    async def _text(self, event: CaptureEvent) -> None:
        assert self._sink is not None  # noqa: S101
        self._scrubbing += 1
        try:
            await asyncio.to_thread(self._sink.add_text, event)
            self.texts += 1
        except Exception as e:
            self.texts_dropped += 1
            log.warning("capture: a text could not be stored (%s)", type(e).__name__)
        finally:
            self._scrubbing -= 1
            self._waiting -= _weight(event)

    def stats(self) -> dict[str, int]:
        return {
            "waiting": len(self._buffer) + self._writing,
            "written": self.written,
            "dropped": self.dropped,
            "failed": self.failed,
            "texts_waiting": len(self._texts) + self._scrubbing,
            "texts_done": self.texts,
            "texts_dropped": self.texts_dropped,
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


def run_of(said: Mapping[str, str]) -> str | None:
    return short(said.get("x-distill-run"))


def short(value: str | None) -> str | None:
    return value[:128] if value else None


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
