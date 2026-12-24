"""Capture runs beside the request, never in front of it: a bounded buffer and a background writer."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque
from collections.abc import Mapping
from typing import Protocol

from distill_core.codes import Coder
from distill_core.events import CaptureEvent, Keep, Links

from .config import App

log = logging.getLogger(__name__)
BATCH = 100


class Sink(Protocol):
    def write(self, events: list[CaptureEvent]) -> None: ...


class Capture:
    """`put` never blocks and never raises. When the buffer is full the oldest event goes, and is counted."""

    def __init__(self, sink: Sink | None, size: int) -> None:
        self._sink = sink
        self._buffer: deque[CaptureEvent] = deque()
        self._size = size
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self.written = self.dropped = self.failed = 0

    def put(self, event: CaptureEvent) -> None:
        if self._sink is None or event.keep is Keep.OFF:
            return
        if len(self._buffer) >= self._size:
            self._buffer.popleft()
            self.dropped += 1
        self._buffer.append(event)
        self._wake.set()

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        while self._buffer:
            await self._flush()

    async def _run(self) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()
            while self._buffer:
                # shielded, so stopping mid-write finishes the batch instead of losing it
                await asyncio.shield(asyncio.ensure_future(self._flush()))

    async def _flush(self) -> None:
        assert self._sink is not None  # noqa: S101 - put() keeps the buffer empty without a sink
        batch = [self._buffer.popleft() for _ in range(min(BATCH, len(self._buffer)))]
        try:
            await asyncio.to_thread(self._sink.write, batch)
            self.written += len(batch)
        except Exception:
            # losing capture is allowed, failing a request is not. No traceback text: it could quote a request.
            self.failed += len(batch)
            log.error("capture: could not store %d events", len(batch))

    def stats(self) -> dict[str, int]:
        return {
            "waiting": len(self._buffer),
            "written": self.written,
            "dropped": self.dropped,
            "failed": self.failed,
        }


def links_for(app: App, headers: Mapping[str, str], coder: Coder) -> Links:
    def code(kind: str, raw: str | None) -> str | None:
        return coder.code(kind, app.tenant, raw.strip()) if raw and raw.strip() else None

    sources = [s for s in (headers.get("x-distill-sources") or "").split(",") if s.strip() and s.strip() != "none"]
    return Links(
        user=code("user", headers.get("x-distill-user")),
        conversation=code("conversation", headers.get("x-distill-conversation")),
        sources=tuple(sorted({c for s in sources if (c := code("source", s))})),
    )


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
    if keep is Keep.CONTENT and app.explicit_content:
        needed = ("x-distill-user", "x-distill-conversation", "x-distill-sources")
        if not all((headers.get(h) or "").strip() for h in needed):
            return Keep.METADATA  # a record nobody could find again to delete is not kept
    return keep
