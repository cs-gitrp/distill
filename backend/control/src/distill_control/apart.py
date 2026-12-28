"""Does the recorder's thinking (which run a call belongs to, whose details are in it) in processes of their own.

Python computes in one thread at a time, so next to the gateway a long prompt would hold up everybody's requests. There
are two, because a name for the run is needed at once and scrubbing takes long. A helper only gets texts and gives texts
back. When it dies, hangs or fails, that call's text isn't kept or its run isn't known, and the next one gets a new
helper.
"""

from __future__ import annotations

import logging
import multiprocessing
import signal
import threading
from collections.abc import Callable, Mapping
from multiprocessing.connection import wait
from multiprocessing.context import SpawnProcess
from typing import Any, Protocol

from distill_core.events import CaptureEvent
from distill_core.store import Scrubbed

log = logging.getLogger(__name__)
Jobs = Mapping[str, Callable[..., Any]]


class Pipe(Protocol):
    def send(self, thing: Any, /) -> None: ...
    def recv(self) -> Any: ...
    def poll(self, timeout: float, /) -> bool: ...
    def close(self) -> None: ...


class Apart:
    """`make` is called in the helper and gives it its jobs, such as `scrub` or `run_for`. Raises when that fails."""

    def __init__(
        self, make: Callable[[], Jobs], limit_s: float = 180.0, start_s: float = 900.0, name: str = "scrubber"
    ) -> None:
        self._make, self._limit_s, self._start_s, self._name = make, limit_s, start_s, name
        self._lock = threading.Lock()
        self._over = False
        self._helper: SpawnProcess
        self._helper, self._pipe = self._new()

    def scrub(self, run: str, request: bytes, reply: bytes) -> tuple[Scrubbed, Scrubbed] | None:
        sides: tuple[Scrubbed, Scrubbed] | None = self._ask("scrub", run, request, reply)
        return sides

    def run_for(self, e: CaptureEvent) -> str | None:
        run: str | None = self._ask("run_for", e)
        return run

    def do(self, job: str, *args: Any) -> Any:
        """Any other job. None when it failed. A helper that was lost starts again, knowing nothing of earlier jobs."""
        return self._ask(job, *args)

    def close(self) -> None:
        """At once: whoever waits for an answer gets none."""
        self._over = True
        self._helper.kill()
        with self._lock:
            self._end()

    def _ask(self, job: str, *args: Any) -> Any:
        with self._lock:
            try:
                if self._over:
                    raise RuntimeError("closed")
                if not self._helper.is_alive():
                    self._end()
                    self._helper, self._pipe = self._new()
                self._pipe.send((job, args))
                return _answer(self._pipe, self._helper, self._limit_s)
            except Failed as e:  # it said so itself, and goes on
                log.warning("%s: not kept, as %s failed (%s)", self._name, job, e)
            except (OSError, EOFError, RuntimeError) as e:
                log.error("%s: not kept, as it was lost during %s (%s)", self._name, job, type(e).__name__)
                self._end()
            return None

    def _new(self) -> tuple[SpawnProcess, Pipe]:
        ours, theirs = multiprocessing.Pipe()
        # started afresh, not copied: a copy of a process with threads can hang
        helper = multiprocessing.get_context("spawn").Process(
            target=_work, args=(theirs, self._make), name=self._name, daemon=True
        )
        helper.start()
        theirs.close()
        self._helper = helper  # `close` must find it while it starts, too
        if self._over:
            helper.kill()
        try:
            _answer(ours, helper, self._start_s)
        except (OSError, EOFError, RuntimeError) as e:
            helper.kill()
            ours.close()
            raise RuntimeError(f"the {self._name} could not be started: {e or type(e).__name__}") from e
        return helper, ours

    def _end(self) -> None:
        self._pipe.close()
        self._helper.kill()  # it holds nothing that has to be put away
        self._helper.join(5)


class Failed(RuntimeError):
    """The helper is well, and could not do this."""


def _answer(pipe: Any, helper: SpawnProcess, limit_s: float) -> Any:
    # the process too: one that dies while it starts leaves its end of the pipe open on Windows
    if not wait([pipe, helper.sentinel], limit_s):
        raise TimeoutError(f"no answer in {limit_s:.0f} s")
    if not pipe.poll(0):
        raise EOFError
    went_well, value = pipe.recv()
    if not went_well:
        raise Failed(value)
    return value


def _work(pipe: Pipe, make: Callable[[], Jobs]) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is for the server, which still has records to write
    try:
        jobs = make()
    except Exception as e:
        pipe.send((False, f"{type(e).__name__}: {e}"))
        return
    pipe.send((True, None))
    while True:
        try:
            job, args = pipe.recv()
        except (EOFError, OSError):  # the server is gone
            return
        try:
            said = True, jobs[job](*args)
        except Exception as e:
            said = False, type(e).__name__  # the message could quote the text
        pipe.send(said)
