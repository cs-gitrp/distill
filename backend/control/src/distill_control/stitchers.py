"""Which run a call belongs to, for every app, in a process of its own (`Apart`). That one stays small, because this
imports nothing that the server needs."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from distill_core.events import CaptureEvent
from distill_learning.stitch import GAP_S, Stitcher

REMEMBERED_APPS = 20


class Stitchers:
    """Live calls and the history of each app have a stitcher of their own. It forgets a run by the time of the calls
    after it, so a call from last month and one from today would end each other's runs. Two may ask at the same time:
    the one who writes what has just happened, and the one who takes in a history."""

    def __init__(self, key: bytes) -> None:
        self._key, self._lock = key, threading.Lock()
        self._live = Stitcher(key)
        self._old: OrderedDict[tuple[str, str], tuple[Stitcher, float]] = OrderedDict()

    def run_for(self, e: CaptureEvent) -> str | None:
        with self._lock:
            return self._run_for(e)

    def _run_for(self, e: CaptureEvent) -> str | None:
        if e.route != "import":
            return self._live.run_for(e)
        stitcher, newest = self._old.pop((e.tenant, e.app), (None, e.at))
        if stitcher is None or e.at < newest - GAP_S:  # another file, or the same one from its beginning
            stitcher, newest = Stitcher(self._key), e.at
        self._old[e.tenant, e.app] = stitcher, max(newest, e.at)
        while len(self._old) > REMEMBERED_APPS:
            self._old.popitem(last=False)
        return stitcher.run_for(e)


def stitching(key: bytes) -> dict[str, Callable[..., Any]]:
    """What the helper process does."""
    return {"run_for": Stitchers(key).run_for}
