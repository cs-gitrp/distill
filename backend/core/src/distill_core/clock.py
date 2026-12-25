"""The time, as everything in one process sees it. It never goes back.

A machine's clock is corrected now and then. If it steps back between a request and the deletion that follows, the
request looks newer than the deletion and would be kept. So the clock is read once, when the process starts, and counted
on from there.
"""

from __future__ import annotations

import time

_START = time.time() - time.monotonic()


def now() -> float:
    return _START + time.monotonic()
