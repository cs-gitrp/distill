"""The prototype server: gateway, run stitcher, scrubber and trace store in one process.

uvicorn --factory distill_control.server:from_environment

DISTILL_APPS, DISTILL_CODE_KEY   who may call, and the key codes are made with (see distill_gateway.config)
DISTILL_DB                       the trace store's file; without it requests pass through and nothing is recorded
DISTILL_KEEP_TEXT=1              also keep scrubbed text. Loads the name finder (torch and gliner) and refuses to
                                 start without it. Otherwise only counts, timings and codes are stored.
DISTILL_SLICES                   tasks that have a small model (see distill_control.slices)
DISTILL_ROOT                     the folder their evidence cards' paths count from; without it, where the server starts
DISTILL_ROLLOUTS                 the file every move of a rollout is written to; without it a restart means shadow
DISTILL_APPROVER_KEY             the key that may start a rollout. Held by a person, never by an app
DISTILL_WEBHOOK                  a Slack-style address that hears about every move
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable, Mapping
from pathlib import Path

import httpx
from distill_core.store import TraceStore
from distill_gateway.app import create_app
from distill_gateway.config import Settings, from_env
from distill_learning.names import NameFinder
from distill_learning.scrub import Names, Scrubber
from distill_learning.stitch import Stitcher, Stitching
from fastapi import FastAPI

from distill_control import slices
from distill_control.patrol import Patrol
from distill_control.routing import Routes
from distill_control.slices import Diary, add_controls, routes_for

log = logging.getLogger(__name__)
PURGE_EVERY_S = 6 * 3600.0


def build(
    settings: Settings,
    db: str | None,
    names: Names | None = None,
    client: httpx.AsyncClient | None = None,
    purge_every_s: float = PURGE_EVERY_S,
    routes: Routes | None = None,
    approver_key: str | None = None,
    diary: Diary | None = None,
) -> FastAPI:
    routes = routes or Routes({})
    if approver_key and settings.app_for(f"Bearer {approver_key}"):
        raise ValueError("an app holds the approver's key, so it could approve itself")
    api = _gateway(settings, db, names, client, purge_every_s, routes)
    add_controls(api, settings, routes, approver_key, diary)
    return api


def _gateway(
    settings: Settings,
    db: str | None,
    names: Names | None,
    client: httpx.AsyncClient | None,
    purge_every_s: float,
    routes: Routes,
) -> FastAPI:
    if not db:
        return create_app(settings, client=client, router=routes)
    store = TraceStore(db, Scrubber(names, settings.code_key) if names else None)
    keep_purging(store.purge, purge_every_s)
    sink = Stitching(store, Stitcher(settings.code_key).run_for)
    return create_app(settings, sink, client, routes, store.delete, store.close)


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
    logging.getLogger("httpx").setLevel(logging.WARNING)  # it writes whole addresses, and the webhook's is a secret
    rollouts, webhook = _set(env, "DISTILL_ROLLOUTS"), _set(env, "DISTILL_WEBHOOK")
    diary = Diary(Path(rollouts) if rollouts else None)
    routes = routes_for(slices.from_env(env), diary, webhook)
    if routes.keys():
        Patrol(routes).keep_going(diary.catch_up)
    keep_text = env.get("DISTILL_KEEP_TEXT", "").strip() == "1"
    return build(
        from_env(env),
        _set(env, "DISTILL_DB"),
        NameFinder() if keep_text else None,
        routes=routes,
        approver_key=_set(env, "DISTILL_APPROVER_KEY"),
        diary=diary,
    )


def _set(env: Mapping[str, str], name: str) -> str | None:
    return env.get(name, "").strip() or None
