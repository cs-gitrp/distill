"""The prototype server: gateway, run stitcher, scrubber and trace store in one process.

uvicorn --factory distill_control.server:from_environment

DISTILL_APPS, DISTILL_CODE_KEY   who may call, and the key codes are made with (see distill_gateway.config)
DISTILL_DB                       the trace store's file; without it requests pass through and nothing is recorded
DISTILL_KEEP_TEXT=1              also keep scrubbed text. Starts a second process with the name finder (torch and
                                 gliner), and refuses to start without it. Otherwise only counts, timings and codes are
                                 stored.
DISTILL_SLICES                   tasks that have a small model (see distill_control.slices)
DISTILL_ROOT                     the folder their evidence cards' paths count from; without it, where the server starts
DISTILL_LEDGER                   the experiment ledger that asks for new ladder runs are written to when a slice's calls
                                 have changed (distill_control.drift); without it people only get an alert
DISTILL_ROLLOUTS                 the file every move of a rollout is written to; without it a restart means shadow
DISTILL_APPROVER_KEY             the key that may start a rollout. Held by a person, never by an app
DISTILL_READERS                  who may read what was recorded, and which keys they hold (see distill_control.runs)
DISTILL_PRICES                   a file with what the providers charge, to say what a run cost (config/prices.json)
DISTILL_WEBHOOK                  a Slack-style address that hears about every move
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path

import duckdb
import httpx
from distill_core.store import Scrubber as Scrub
from distill_core.store import TraceStore
from distill_gateway.app import create_app
from distill_gateway.config import Settings, from_env
from distill_learning.names import NameFinder
from distill_learning.scrub import Names, Scrubber
from distill_learning.stitch import Stitching
from fastapi import FastAPI

from distill_control import slices
from distill_control.alerts import Webhook
from distill_control.apart import Apart, Jobs
from distill_control.drift import Drift
from distill_control.ingest import Stitchers, add_ingest
from distill_control.patrol import Patrol
from distill_control.routing import Routes
from distill_control.runs import Prices, add_runs, prices_from, readers_from
from distill_control.slices import Diary, add_controls, routes_for

log = logging.getLogger(__name__)
PURGE_EVERY_S = 6 * 3600.0
WAIT_FOR_STORE_S = 30.0  # a server that is being replaced may still be writing what it had


def build(
    settings: Settings,
    db: str | None,
    names: Names | None = None,
    client: httpx.AsyncClient | None = None,
    purge_every_s: float = PURGE_EVERY_S,
    routes: Routes | None = None,
    approver_key: str | None = None,
    diary: Diary | None = None,
    helper: Apart | None = None,
    wait_for_store_s: float = WAIT_FOR_STORE_S,
    readers: Settings | None = None,
    prices: Prices | None = None,
    watch: Callable[[TraceStore], object] | None = None,
) -> FastAPI:
    """`helper` scrubs in a process of its own; `names` alone does it in this one, for tests."""
    routes = routes or Routes({})
    if approver_key and settings.app_for(f"Bearer {approver_key}"):
        raise ValueError("an app holds the approver's key, so it could approve itself")
    scrub = helper.scrub if helper else Scrubber(names, settings.code_key) if names else None
    store = open_store(db, scrub, wait_for_store_s) if db else None
    last = [diary.catch_up if diary else None, store.close if store else None, helper.close if helper else None]
    stop = partial(put_away, [job for job in last if job])
    run_for = helper.run_for if helper else Stitchers(settings.code_key).run_for
    if store:
        keep_purging(store.purge, purge_every_s)
        if watch:
            watch(store)
        sink = Stitching(store, run_for)
        api = create_app(settings, sink, client, routes, store.delete, stop)
    else:
        api = create_app(settings, client=client, router=routes, on_stop=stop)
    add_controls(api, settings, routes, approver_key, diary)
    add_runs(api, settings, readers or Settings({}, settings.code_key), store, prices)
    add_ingest(api, settings, store, run_for)
    return api


def open_store(db: str, scrub: Scrub | None, wait_s: float) -> TraceStore | None:
    """None when the file is damaged or stays in use. Requests pass all the same, deletions are answered with "send it
    again", and `/v1/health` says that there is no store. A new file never takes its place: what was deleted is written
    in the old one."""
    end = time.monotonic() + wait_s
    while True:
        try:
            return TraceStore(db, scrub)
        except (duckdb.Error, OSError) as e:
            if time.monotonic() >= end:
                log.error("the trace store can't be opened (%s): nothing is recorded until a restart", type(e).__name__)
                return None
        time.sleep(min(1.0, wait_s))


def put_away(jobs: list[Callable[[], None]]) -> None:
    for job in jobs:
        try:
            job()
        except Exception as e:  # the others still have to be done
            log.error("while stopping: %s failed (%s)", getattr(job, "__qualname__", job), type(e).__name__)


def recorder(key: bytes) -> Jobs:
    """What the helper process does."""
    return {"scrub": Scrubber(NameFinder(), key), "run_for": Stitchers(key).run_for}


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
    found = slices.from_env(env)
    routes = routes_for(found, diary, webhook)
    if routes.keys():
        Patrol(routes).keep_going(diary.catch_up)
    settings, db = from_env(env), _set(env, "DISTILL_DB")
    if not db and any(s.learnt for s in found):
        raise ValueError("whether a slice's calls have changed can only be told from what was recorded: set DISTILL_DB")
    listed = _set(env, "DISTILL_PRICES")
    keep_text = db and env.get("DISTILL_KEEP_TEXT", "").strip() == "1"

    def watch(store: TraceStore) -> None:
        hooks = {s.name: Webhook(webhook, s.name).say for s in found} if webhook else {}
        ledger = _set(env, "DISTILL_LEDGER")
        tell = (lambda name, text: hooks[name](text)) if hooks else None
        Drift(found, routes, store, Path(ledger) if ledger else None, tell).keep_going()

    return build(
        settings,
        db,
        routes=routes,
        approver_key=_set(env, "DISTILL_APPROVER_KEY"),
        diary=diary,
        helper=Apart(partial(recorder, settings.code_key)) if keep_text else None,
        readers=readers_from(env, settings),
        prices=prices_from(json.loads(Path(listed).read_text(encoding="utf-8"))) if listed else None,
        watch=watch if any(s.learnt for s in found) else None,
    )


def _set(env: Mapping[str, str], name: str) -> str | None:
    return env.get(name, "").strip() or None
