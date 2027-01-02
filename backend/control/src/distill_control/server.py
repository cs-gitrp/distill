"""The prototype server: gateway, run stitcher, scrubber and trace store in one process.

uvicorn --factory distill_control.server:from_environment

DISTILL_APPS, DISTILL_CODE_KEY   who may call, and the key codes are made with (see distill_gateway.config)
DISTILL_DB                       the trace store's file; without it requests pass through and nothing is recorded
DISTILL_KEEP_DAYS                how long a record is kept: 90 days, or fewer. More is refused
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
DISTILL_TRAINERS                 who may say what a model is about to learn from (see distill_control.registry)
DISTILL_REPLACE_DAYS             how long a model may go on answering after somebody it learned from has deleted their
                                 records: 7 days, or up to 30
DISTILL_PRICES                   a file with what the providers charge, to say what a run cost (config/prices.json)
DISTILL_WEBHOOK                  a Slack-style address that hears about every move
"""

from __future__ import annotations

import gc
import json
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path

import duckdb
import httpx
from distill_core.codes import Coder
from distill_core.events import Kind
from distill_core.lineage import REPLACE_WITHIN_DAYS, Lineage
from distill_core.store import MAX_RETENTION_DAYS, CountsFirst, TraceStore
from distill_core.store import Scrubber as Scrub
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
from distill_control.ingest import add_ingest
from distill_control.patrol import Patrol
from distill_control.registry import Watch, add_registry
from distill_control.routing import Key, Routes
from distill_control.runs import Prices, add_runs, prices_from, readers_from
from distill_control.slices import Diary, Slice, add_controls, routes_for
from distill_control.stitchers import Stitchers, stitching

log = logging.getLogger(__name__)
PURGE_EVERY_S = 6 * 3600.0
WAIT_FOR_STORE_S = 60.0  # a server that is being replaced may still be writing what it had, and take 45 s over it
# the counts of every app wait for the sorter, so it can't have as long as the scrubber. The longest prompt that is kept
# takes it under a second
SORTING_S, SORTER_STARTS_S = 10.0, 60.0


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
    sorter: Apart | None = None,
    wait_for_store_s: float = WAIT_FOR_STORE_S,
    keep_days: float = MAX_RETENTION_DAYS,
    readers: Settings | None = None,
    prices: Prices | None = None,
    trainers: Settings | None = None,
    replace_days: float = REPLACE_WITHIN_DAYS,
    watch: Callable[[TraceStore], object] | None = None,
) -> FastAPI:
    """`helper` scrubs and `sorter` puts calls into runs, each in a process of its own; `names` alone scrubs in this
    one, for tests."""
    routes = routes or Routes({})
    nobody = Settings({}, settings.code_key)
    readers, trainers = readers or nobody, trainers or nobody
    _keys_apart(settings, readers, trainers, approver_key, routes)
    scrub = helper.scrub if helper else Scrubber(names, settings.code_key) if names else None
    store = open_store(db, scrub, wait_for_store_s, keep_days) if db else None
    last = [diary.catch_up if diary else None, store.close if store else None]
    last += [apart.close for apart in (helper, sorter) if apart]
    stop = partial(put_away, [job for job in last if job])
    run_for = sorter.run_for if sorter else Stitchers(settings.code_key).run_for
    if store:
        keep_purging(store.purge, purge_every_s)
        if watch:
            watch(store)
        sink = Stitching(CountsFirst(store), run_for)
        api = create_app(settings, sink, client, routes, store.delete, stop)
    else:
        api = create_app(settings, client=client, router=routes, on_stop=stop)
    lineage = Lineage(store, replace_days) if store else None
    recalls = Watch(routes, lineage)
    if routes.keys():
        recalls.look()  # before the first request
        recalls.keep_going()
    add_controls(api, settings, routes, approver_key, diary, recalls.refuses)
    add_registry(api, trainers, readers, Coder(settings.code_key), routes, lineage, recalls)
    add_runs(api, settings, readers, store, prices)
    add_ingest(api, settings, store, run_for)
    return api


def _keys_apart(
    settings: Settings, readers: Settings, trainers: Settings, approver: str | None, routes: Routes
) -> None:
    """A key that a model's server is shown opens nothing here, and only a person holds the approver's."""
    rights = {
        "approve": lambda key: approver is not None and key == f"Bearer {approver}",
        "read": readers.app_for,
        "train": trainers.app_for,
        "record and delete": settings.app_for,
    }
    shown = [routes.route(key).student.key for key in routes.keys()] + [a.upstream_key for a in settings.apps.values()]
    if too_much := [right for right, may in rights.items() if any(may(f"Bearer {key}") for key in shown)]:
        raise ValueError(f"a key that is sent to a model's server may also {' and '.join(too_much)} here")
    for who, holds in {"an app": settings, "a reader": readers, "a training job": trainers}.items():
        if approver and holds.app_for(f"Bearer {approver}"):
            raise ValueError(f"{who} holds the approver's key, so it could approve a model by itself")


def open_store(db: str, scrub: Scrub | None, wait_s: float, keep_days: float = MAX_RETENTION_DAYS) -> TraceStore | None:
    """None when the file is damaged or stays in use. Requests pass all the same, deletions are answered with "send it
    again", and `/v1/health` says that there is no store. A new file never takes its place: what was deleted is written
    in the old one."""
    end = time.monotonic() + wait_s
    while True:
        try:
            return TraceStore(db, scrub, keep_days)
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


def scrubbing(key: bytes) -> Jobs:
    """What the helper process does."""
    return {"scrub": Scrubber(NameFinder(), key)}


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


def more_files() -> None:
    """An open call takes two files, and some machines let a process start with 1,024."""
    if sys.platform != "win32":
        import resource

        most = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (most, most))
        except (OSError, ValueError) as e:
            log.warning("the limit on open files stays as it is (%s)", type(e).__name__)


def settle() -> None:
    """Python's collector goes through everything that was ever made, again and again, and nobody is served meanwhile:
    at 200 requests a second that was 30 ms every six seconds. What is here when the server starts stays until it stops,
    so it is looked at once more and never again."""
    gc.collect()
    gc.freeze()


def from_environment(env: Mapping[str, str] = os.environ) -> FastAPI:
    more_files()
    logging.getLogger("httpx").setLevel(logging.WARNING)  # it writes whole addresses, and the webhook's is a secret
    rollouts, webhook = _set(env, "DISTILL_ROLLOUTS"), _set(env, "DISTILL_WEBHOOK")
    diary = Diary(Path(rollouts) if rollouts else None)
    settings, db = from_env(env), _set(env, "DISTILL_DB")
    found = slices.from_env(env, owner_says=_said_by_owners(settings))
    routes = routes_for(found, diary, webhook)
    _tell_owners(found, _said_by_owners(settings))
    if routes.keys():
        Patrol(routes).keep_going(diary.catch_up)
    if not db and any(s.learnt for s in found):
        raise ValueError("whether a slice's calls have changed can only be told from what was recorded: set DISTILL_DB")
    listed = _set(env, "DISTILL_PRICES")
    keep_text = db and env.get("DISTILL_KEEP_TEXT", "").strip() == "1"

    def watch(store: TraceStore) -> None:
        hooks = {s.name: Webhook(webhook, s.name).say for s in found} if webhook else {}
        ledger = _set(env, "DISTILL_LEDGER")
        tell = (lambda name, text: hooks[name](text)) if hooks else None
        Drift(found, routes, store, Path(ledger) if ledger else None, tell).keep_going()

    api = build(
        settings,
        db,
        routes=routes,
        approver_key=_set(env, "DISTILL_APPROVER_KEY"),
        diary=diary,
        helper=Apart(partial(scrubbing, settings.code_key)) if keep_text else None,
        sorter=Apart(partial(stitching, settings.code_key), SORTING_S, SORTER_STARTS_S, "sorter")
        if keep_text
        else None,
        keep_days=float(_set(env, "DISTILL_KEEP_DAYS") or MAX_RETENTION_DAYS),
        readers=readers_from(env, settings),
        trainers=readers_from(env, settings, "DISTILL_TRAINERS"),
        replace_days=float(_set(env, "DISTILL_REPLACE_DAYS") or REPLACE_WITHIN_DAYS),
        prices=prices_from(json.loads(Path(listed).read_text(encoding="utf-8"))) if listed else None,
        watch=watch if any(s.learnt for s in found) else None,
    )
    settle()
    return api


def _said_by_owners(settings: Settings) -> dict[Key, tuple[Kind, ...]]:
    apps = {(a.tenant, a.name) for a in settings.apps.values()}
    return {(*app, task): kinds for app in apps for task, kinds in settings.touches(*app).items()}


def _tell_owners(found: Sequence[Slice], said: Mapping[Key, Sequence[Kind]]) -> None:
    """Who takes a tag off, or misspells a task, finds it in the log."""
    for key, kinds in sorted(said.items()):
        name, small = "/".join(key), key in {s.key for s in found}
        log.info("%s: its owner says that it touches %s", name, " and ".join(kinds) or "nothing")
        if not small and any(s.key[:2] == key[:2] for s in found):
            log.warning("%s: its owner says what it touches, and no task of that name has a small model here", name)


def _set(env: Mapping[str, str], name: str) -> str | None:
    return env.get(name, "").strip() or None
