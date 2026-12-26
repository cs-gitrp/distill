"""Connections to the models, a set of its own for each app and each small model, and how much one app may hold open.

One set for everybody would tie them together: when one app's provider hangs, that app's calls hold on to every
connection there is, and all the other apps wait in the same line for models that are working fine.

Nor may an app's own calls stand in line. For every one that waits the HTTP library looks through all the connections
of the set, and it does so in the one thread that serves everybody: with a thousand calls open and a hundred waiting,
other apps waited seconds for it. So who finds every place taken hears so at once.
"""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from http.cookiejar import CookieJar, DefaultCookiePolicy

import httpx

from .config import App, Settings
from .students import Student

log = logging.getLogger(__name__)
KEPT = 100  # open connections that wait for the next call, in each set
LIGHT = 64_000  # bytes: a body up to here isn't weighed


class Connections:
    """`only` is one client for all of them, for tests."""

    def __init__(self, settings: Settings, only: httpx.AsyncClient | None = None) -> None:
        self._timeout = httpx.Timeout(settings.read_timeout_s, connect=settings.connect_timeout_s)
        self._limits = httpx.Limits(max_connections=None, max_keepalive_connections=KEPT)
        self._sets: dict[tuple[str, ...], httpx.AsyncClient] = {}
        self._only = only
        self._trust = httpx.create_ssl_context()  # reading the certificates takes a while, so once for all

    def of(self, whose: App | Student) -> httpx.AsyncClient:
        if self._only:
            return self._only
        key = ("app", whose.tenant, whose.name) if isinstance(whose, App) else ("student", whose.base_url)
        if key not in self._sets:
            # a cookie would go from one person's answer to the next person's question
            no_cookies = CookieJar(DefaultCookiePolicy(allowed_domains=[]))
            self._sets[key] = httpx.AsyncClient(
                timeout=self._timeout, limits=self._limits, verify=self._trust, cookies=no_cookies
            )
        return self._sets[key]

    async def close(self) -> None:
        await asyncio.gather(*(c.aclose() for c in self._sets.values()))


class Room:
    """What each app holds: calls that are open at its provider, and the memory that their bodies take."""

    def __init__(self, settings: Settings) -> None:
        self._most_calls, self._most_bytes = settings.max_open_per_app, settings.max_open_bytes
        self._calls: Counter[tuple[str, str]] = Counter()
        self._bytes: Counter[tuple[str, str]] = Counter()
        self._told: set[tuple[str, str]] = set()  # it is in the log, once until a call gets through again
        self.refused = 0

    def enter(self, app: App) -> bool:
        whose = app.tenant, app.name
        if self._calls[whose] >= self._most_calls:
            return self._no(whose, f"it has {self._most_calls} calls open, and no more fit")
        self._calls[whose] += 1
        self._told.discard(whose)
        return True

    def leave(self, app: App) -> None:
        self._calls[app.tenant, app.name] -= 1

    def lift(self, app: App, n: int) -> bool:
        """An app alone gets half of it at most, so that the others still have some."""
        whose = app.tenant, app.name
        if self._bytes[whose] + n > self._most_bytes // 2 or self._bytes.total() + n > self._most_bytes:
            return self._no(whose, "the bodies of its open calls take all the memory it may have")
        self._bytes[whose] += n
        return True

    def _no(self, whose: tuple[str, str], why: str) -> bool:
        self.refused += 1
        if whose not in self._told:
            log.error("gateway: %s is sent away: %s", "/".join(whose), why)
            self._told.add(whose)
        return False

    def put_down(self, app: App, n: int) -> None:
        self._bytes[app.tenant, app.name] -= n


class Load:
    """The body of one call, as far as it has been weighed."""

    def __init__(self, room: Room, app: App) -> None:
        self._room, self._app, self._weighed = room, app, 0

    def fits(self, size: int) -> bool:
        more = size - self._weighed
        if size <= LIGHT or more <= 0:
            return True
        if not self._room.lift(self._app, more):
            return False
        self._weighed = size
        return True

    def put_down(self) -> None:
        self._room.put_down(self._app, self._weighed)
        self._weighed = 0
