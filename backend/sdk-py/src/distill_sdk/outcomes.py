"""Sends outcomes beside the app, in threads of its own: up to `AT_ONCE` runs at the same time, and one outcome of a run
after the other, because its last word counts.

Plain threads and no event loop: with gevent every request of an app shares one thread, and a loop that runs in there
makes Django and others refuse to work.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import queue
import threading
import weakref
from collections.abc import Callable
from time import monotonic
from typing import Any
from urllib.parse import quote

import httpx

from distill_sdk._log import warn

AT_ONCE = 8
HELD = 10_000  # runs whose outcome is waiting to be sent
PAUSES_S = (0.5, 2.0)  # before an outcome that didn't get through is tried again
AWAY = 3  # outcomes in a row that didn't get through at all: then nobody is there
AT_THE_END_S = 2.0  # what the program's end may wait for the last ones
MOST_REPLY = 2_000  # bytes

Heard = tuple[str, bool]  # what went wrong with an outcome, if anything, and whether it may go better another time
LATE: Heard = "could not be sent (it took too long)", True

# The server's own rules (`distill_control.runs`). It refuses an outcome whole, and those that wait are sent as one, so
# what doesn't fit is left out here
FITS: dict[str, tuple[Callable[[Any], bool], str]] = {
    "success": (lambda v: isinstance(v, bool), "True or False"),
    "score": (lambda v: isinstance(v, int | float) and not isinstance(v, bool) and 0 <= v <= 1, "from 0 to 1"),
    "thumbs": (lambda v: isinstance(v, str) and v in ("up", "down"), '"up" or "down"'),
    "event": (
        lambda v: isinstance(v, str) and v.isascii() and v.isidentifier() and len(v) <= 40,
        'a short code such as "ticket_reopened": English letters, digits and _, at most 40, and no digit first',
    ),
}


def fitting(said: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for name, value in said.items():
        fits, what = FITS[name]
        if value is None:
            continue
        if fits(value):
            out[name] = value
        else:  # without the value, which may be somebody's words
            warn(f"`{name}` is left out of an outcome ({type(value).__name__}). It has to be {what}")
    return out


class Outcomes:
    def __init__(self, base_url: str, key: str, timeout_s: float) -> None:
        self._url, self._key, self._timeout_s = base_url, key, timeout_s
        self.start_afresh()
        _all.add(self)

    def start_afresh(self) -> None:
        """Also in a new process after a fork: it has none of the threads, and the old one sends what was waiting."""
        self._changed = threading.Condition()
        self._waiting: dict[str, dict[str, Any]] = {}
        self._busy: dict[str, object] = {}  # run -> whose turn it is. A thread whose turn is over stops
        self._unheard = self._lost = 0
        self._room = threading.Semaphore(2 * AT_ONCE)  # for requests, with those that hang although their time is up
        self._http: httpx.Client | None = None
        self._opening = threading.Lock()

    def add(self, run: str, said: dict[str, Any]) -> None:
        """Never waits for the network, unless the program is ending."""
        lost, started = 0, True
        with self._changed:
            if run in self._waiting or len(self._waiting) < HELD:
                self._waiting[run] = self._waiting.get(run, {}) | said
                started = self._start_more()
            else:
                self._lost += 1
                lost = self._lost
        if lost % 100 == 1:
            warn(f"{HELD:,} outcomes are waiting already, so new ones are dropped ({lost:,} so far)")
        if not started:
            warn("no thread can be started, so outcomes wait until the next one comes")
        if _the_end:
            self.close(_the_end)

    def flush(self, end: float) -> None:
        """Until nothing is on its way any more."""
        with self._changed:
            self._start_more()
            self._changed.wait_for(lambda: not self._busy, max(0.0, end - monotonic()))

    def close(self, end: float) -> None:
        self.flush(end)
        with self._changed:
            left = len(self._waiting) + len(self._busy)
            self._waiting.clear()
            self._busy.clear()
            no_room = self._no_room()
            http, self._http = self._http, None
            self._changed.notify_all()
        if left:
            warn(f"outcomes that were not sent in time, and are lost: {left:,}")
        if no_room:
            warn(no_room)
        if http:
            with contextlib.suppress(Exception):
                http.close()

    def _no_room(self) -> str:
        """With the lock held. The last word on those that `add` dropped, when the last outcome is done."""
        if self._waiting or len(self._busy) > 1:
            return ""
        lost, self._lost = self._lost, 0
        return f"outcomes that were dropped in all, because too many were waiting: {lost:,}" if lost > 1 else ""

    def _start_more(self) -> bool:
        """With the lock held. A thread for each run whose turn it is, or False when no thread can be started."""
        while len(self._busy) < AT_ONCE and (run := next((r for r in self._waiting if r not in self._busy), None)):
            said, turn = self._waiting.pop(run), object()
            thread = threading.Thread(target=self._deliver, args=(run, said, turn), name="distill-outcome", daemon=True)
            self._busy[run] = turn
            try:
                thread.start()
            except RuntimeError:
                del self._busy[run]
                self._waiting[run] = said
                return False
        return True

    def _deliver(self, run: str, said: dict[str, Any], turn: object) -> None:
        def is_over() -> bool:
            return self._busy.get(run) is not turn

        for pause in (0.0, *PAUSES_S):
            with self._changed:
                if self._changed.wait_for(is_over, pause):
                    return
            trouble, again = self._in_time(run, said)
            if not again:
                break
        with self._changed:
            if is_over():
                return
            self._unheard, dropped = self._unheard + 1 if again else 0, 0
            if self._unheard >= AWAY:
                self._unheard, dropped = 0, len(self._waiting)
                self._waiting.clear()
        if trouble:
            warn(f"an outcome {trouble}")
        if dropped:
            warn(f"the server can't be reached, so the outcomes that were waiting are dropped: {dropped:,}")
        # Everything is said before the turn is over, as the program may end as soon as nothing is on its way
        while True:
            with self._changed:
                if not (no_room := self._no_room()):
                    if not is_over():
                        del self._busy[run]
                    self._start_more()
                    return self._changed.notify_all()
            warn(no_room)

    def _in_time(self, run: str, said: dict[str, Any]) -> Heard:
        """One try, which ends when its time is up. httpx limits each step of a request and not all of them together, so
        the request has a thread of its own, and one that hangs is left to itself."""
        end, room, heard = monotonic() + self._timeout_s, self._room, queue.SimpleQueue[Heard]()

        def ask() -> None:
            try:
                self._post(run, said, end, heard.put)
            finally:
                room.release()

        if not room.acquire(timeout=self._timeout_s):
            return LATE
        try:
            threading.Thread(target=ask, name="distill-request", daemon=True).start()
        except RuntimeError:  # no thread can be started, for instance because the program is ending
            ask()
        try:
            return heard.get(timeout=max(0.0, end - monotonic()))
        except queue.Empty:
            return LATE

    def _post(self, run: str, said: dict[str, Any], end: float, tell: Callable[[Heard], None]) -> None:
        status, text = 0, b""
        try:
            url = httpx.URL(f"{self._url}/runs/{quote(run, safe='', errors='replace')}/outcome")
            headers = {"Authorization": f"Bearer {self._key}", "Accept-Encoding": "identity"}
            with self._client().stream("POST", url, json=said, headers=headers) as r:
                status = r.status_code
                if status == 200:
                    tell(("", False))
                elif url.scheme == "http" and status in (301, 302, 307, 308) and "location" in r.headers:
                    to = url.join(r.headers["location"])
                    # The same server, so it may have the key too. Another path is a page to sign in, or the like
                    if to.scheme == "https" and (to.host, to.raw_path) == (url.host, url.raw_path):
                        self._url = str(httpx.URL(self._url).copy_with(scheme="https", port=to.port))
                        return self._post(run, said, end, tell)
                for piece in r.iter_raw():  # also when all is well: only then the connection can be used again
                    text += piece
                    if len(text) >= MOST_REPLY or monotonic() > end:
                        break
        except Exception as e:
            if status != 200:
                tell((f"could not be sent ({type(e).__name__})", isinstance(e, httpx.TransportError)))
        else:
            if status != 200:
                reply = text[:200].decode(errors="replace")
                tell((f"was not taken ({status}): {reply}", status == 429 or status >= 500))

    def _client(self) -> httpx.Client:
        with self._opening:
            if self._http is None:
                self._http = httpx.Client(timeout=self._timeout_s)
            return self._http


_all: weakref.WeakSet[Outcomes] = weakref.WeakSet()


_the_end = 0.0  # when the program has to be over, once it is ending


@atexit.register
def _at_the_end() -> None:
    global _the_end
    _the_end = monotonic() + AT_THE_END_S  # one for all of them, and for what the app says after this
    for outcomes in list(_all):
        outcomes.close(_the_end)


def _after_a_fork() -> None:
    for outcomes in list(_all):
        outcomes.start_afresh()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_a_fork)
