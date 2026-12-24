"""The prototype server: gateway, run stitcher, scrubber and trace store in one process.

uvicorn --factory distill_control.server:from_environment

DISTILL_APPS, DISTILL_CODE_KEY   who may call, and the key codes are made with (see distill_gateway.config)
DISTILL_DB                       the trace store's file; without it requests pass through and nothing is recorded
DISTILL_KEEP_TEXT=1              also keep scrubbed text. Loads the name finder (the `names` extra) and refuses to
                                 start without it. Otherwise only counts, timings and codes are stored.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable, Mapping

import httpx
from distill_core.store import TraceStore
from distill_gateway.app import create_app
from distill_gateway.config import Settings, from_env
from distill_learning.names import NameFinder
from distill_learning.scrub import Names, Scrubber
from distill_learning.stitch import Stitcher, Stitching
from fastapi import FastAPI

log = logging.getLogger(__name__)
PURGE_EVERY_S = 6 * 3600.0


def build(
    settings: Settings,
    db: str | None,
    names: Names | None = None,
    client: httpx.AsyncClient | None = None,
    purge_every_s: float = PURGE_EVERY_S,
) -> FastAPI:
    if not db:
        return create_app(settings, client=client)
    store = TraceStore(db, Scrubber(names, settings.code_key) if names else None)
    keep_purging(store.purge, purge_every_s)
    sink = Stitching(store, Stitcher(settings.code_key).run_for)
    return create_app(settings, sink, client, forget=store.delete)


def keep_purging(purge: Callable[[], int], every_s: float) -> threading.Thread:
    """Records past their keeping time go at start and then regularly, for as long as the server runs."""

    def loop() -> None:
        pause = threading.Event()
        while True:
            try:
                if gone := purge():
                    log.info("purged %d records past their keeping time", gone)
            except Exception as e:  # a failed purge is tried again; reads skip old records meanwhile
                log.error("purge failed (%s)", type(e).__name__)
            pause.wait(every_s)

    thread = threading.Thread(target=loop, name="purge", daemon=True)
    thread.start()
    return thread


def from_environment(env: Mapping[str, str] = os.environ) -> FastAPI:
    keep_text = env.get("DISTILL_KEEP_TEXT", "").strip() == "1"
    return build(from_env(env), env.get("DISTILL_DB", "").strip() or None, NameFinder() if keep_text else None)
