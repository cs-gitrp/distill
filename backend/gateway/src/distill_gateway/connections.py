"""Connections to the models: a set of its own for each app and for each small model.

One set for everybody would tie them together: when one app's provider hangs, that app's calls hold on to every
connection there is, and all the other apps wait in the same line for models that are working fine.
"""

from __future__ import annotations

import asyncio

import httpx

from .config import App, Settings
from .students import Student

KEPT = 100  # open connections that wait for the next call, in each set


class Connections:
    """`only` is one client for all of them, for tests."""

    def __init__(self, settings: Settings, only: httpx.AsyncClient | None = None) -> None:
        # who finds every place of its own app taken hears so soon, instead of waiting as long as a model may think
        soon = settings.connect_timeout_s
        self._timeout = httpx.Timeout(settings.read_timeout_s, connect=soon, pool=soon)
        self._limits = httpx.Limits(max_connections=settings.max_open_per_app, max_keepalive_connections=KEPT)
        self._sets: dict[tuple[str, ...], httpx.AsyncClient] = {}
        self._only = only
        self._trust = httpx.create_ssl_context()  # reading the certificates takes a while, so once for all

    def of(self, whose: App | Student) -> httpx.AsyncClient:
        if self._only:
            return self._only
        key = ("app", whose.tenant, whose.name) if isinstance(whose, App) else ("student", whose.base_url)
        if key not in self._sets:
            self._sets[key] = httpx.AsyncClient(timeout=self._timeout, limits=self._limits, verify=self._trust)
        return self._sets[key]

    async def close(self) -> None:
        await asyncio.gather(*(c.aclose() for c in self._sets.values()))
