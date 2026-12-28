"""Every model, whom it learned from, and what a deletion still has to reach (K3, C7; ADR-0022).

A training job says what it's about to learn from and hears what it may not use any more. People read which models there
are and what became of each deletion. And a model that learned from somebody who has deleted their records answers for a
few days more at most, then the original does again. So does, at once, one that learned from people and isn't written
down here, or is written down with other weights than its card's: nobody could say whether a deletion had reached it.

A model that has ended, or whose time is over, isn't asked anything any more, not even as a copy in shadow. While the
store can't be read the last known deadlines hold, and a model nobody can look up waits. That is no rollback: one is for
good, and the store may be back after a restart.

DISTILL_TRAINERS is written like DISTILL_READERS: who may register models, and which keys they hold.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from typing import Any

from distill_core import clock
from distill_core.codes import Coder
from distill_core.lineage import KINDS, Finished, Lineage, NotNow, Plan, Start
from distill_gateway.app import SMALL, UNREAD, WITH_ID, error, read_within
from distill_gateway.capture import LONGEST_ID, Unclear, plain_id
from distill_gateway.config import App, Settings
from fastapi import FastAPI, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from distill_control.routing import Key, Route, Routes
from distill_control.runs import when

log = logging.getLogger(__name__)
LOOK_EVERY_S = 60.0
SET = 20_000_000  # bytes: the ids of some hundred thousand records
UNKNOWN = "it learned from people's records and isn't in this server's list of models, so no deletion could reach it"
OTHERS = "this server's list of models knows its name with other weights than its card's"
NOBODYS = "its card says that it learned from people's records, and the list says that it learned from nobody"
SOMEBODYS = "its card says that it learned from nobody's records, and the list says that it learned from people's"
ENDED = "it has ended"
OVERDUE = "somebody whose records it learned from has deleted them, and the time to replace it is over"
NO_LIST = "it learned from people's records, and this server's list of models can't be read"
Known = dict[tuple[str, str], list[Finished]]


class Watch:
    """Takes models back that may not answer any longer. `lineage` is None on a server whose store isn't there."""

    def __init__(self, routes: Routes, lineage: Lineage | None) -> None:
        self._routes, self._lineage = routes, lineage
        self._known: Known | None = None  # as of the last look that worked
        self._told: set[tuple[Key, str, float]] = set()

    def refuses(self, key: Key) -> str | None:
        """Why this task's small model may not start to answer, or None. For this what was known before won't do."""
        route = self._routes.route(key)
        try:
            known = self._lineage.finished() if self._lineage else None
        except Exception as e:  # a store that fails in any way is a store that can't be asked
            log.error("registry: the list can't be read (%s)", type(e).__name__)
            known = None
        if known is None:
            return NO_LIST if route.from_people else None
        return _why_not(key, route, known, clock.now())

    def replace_by(self) -> dict[Key, float]:
        """Until when the small models may answer that a deletion has reached."""
        found = {key: _one(key, self._routes.route(key), self._known or {}) for key in self._routes.keys()}
        return {key: m.replace_by for key, m in found.items() if m and m.replace_by is not None}

    def look(self, now: Callable[[], float] = clock.now) -> None:
        for key in self._routes.keys():  # a store that hangs would keep us waiting, and these days are known
            m = _one(key, self._routes.route(key), self._known or {})
            if m and m.replace_by is not None and (at := now()) >= m.replace_by:
                self._routes.roll_back(key, at, OVERDUE)
                self._routes.hold(key, OVERDUE)
        try:
            self._known = self._lineage.finished() if self._lineage else None
        except Exception as e:
            log.error("registry: the list can't be read (%s), so the last known one holds", type(e).__name__)
        for key in self._routes.keys():
            route = self._routes.route(key)
            if self._known is None:
                self._routes.hold(key, NO_LIST if route.from_people else None)
                continue
            why = _why_not(key, route, self._known, now())
            if why:
                self._routes.roll_back(key, now(), why)
            self._routes.hold(key, why)
            if (m := _one(key, route, self._known)) and m.replace_by and not why:
                self._tell(key, route, m.replace_by, now())

    def answers(self, tenant: str, app: str, name: str) -> str | None:
        """The task that this model answers now, whichever app's it is."""
        for key, route in self._routes.live().items():
            m = _one(key, route, self._lineage.finished() if self._lineage else {}) if key[0] == tenant else None
            if m and (m.app, m.name) == (app, name):
                return key[2] if key[1] == app else "a task of another app"
        return None

    def _tell(self, key: Key, route: Route, until: float, at: float) -> None:
        """Once when a deletion has reached it, and again on the last day."""
        last = until - at < 86_400
        if route.alert and (key, "last" if last else "first", until) not in self._told:
            self._told.add((key, "last" if last else "first", until))
            route.alert(
                f"{'/'.join(key)}: somebody whose records the small model learned from has deleted them. Train it "
                f"again without them by {when(until)[:16].replace('T', ' ')} UTC, or the original model answers again."
            )

    def keep_going(self, every_s: float = LOOK_EVERY_S) -> threading.Thread:
        def loop() -> None:
            pause = threading.Event()
            while True:
                try:
                    self.look()
                except Exception as e:  # the next look comes anyway
                    log.error("registry: a look failed (%s)", type(e).__name__)
                pause.wait(every_s)

        thread = threading.Thread(target=loop, name="registry", daemon=True)
        thread.start()
        return thread


def _one(key: Key, route: Route, known: Known) -> Finished | None:
    """The model this task uses. A card says which weights, and those count under any name; without one there is only
    the name."""
    if route.weights:
        ours = (m for (tenant, _), some in known.items() if tenant == key[0] for m in some)
        return next((m for m in ours if m.weights == route.weights), None)
    return next((m for m in known.get((key[0], route.student.model), []) if m.app == key[1]), None)


def _why_not(key: Key, route: Route, known: Known, at: float) -> str | None:
    m = _one(key, route, known)
    if m is None:
        if any(other.app == key[1] for other in known.get((key[0], route.student.model), [])):
            return OTHERS
        return UNKNOWN if route.from_people else None
    if m.ended:
        return ENDED
    if route.from_people and m.made_up:
        return NOBODYS
    if route.weights and not route.from_people and not m.made_up:
        return SOMEBODYS
    return OVERDUE if m.replace_by is not None and at >= m.replace_by else None


def add_registry(
    api: FastAPI,
    trainers: Settings,
    readers: Settings,
    coder: Coder,
    routes: Routes,
    lineage: Lineage | None,
    watch: Watch,
) -> None:
    def who(request: Request, may: Settings, right: str) -> App | Response:
        if not may.apps:
            return error(503, f"No key that may {right} is set up on this server.", "not_set_up")
        if app := may.app_for(request.headers.get("authorization")):
            return app if lineage else error(503, "This server has no store.", "store_unavailable")
        return error(401, f"That key may not {right}.", "invalid_key")

    def trainer(request: Request) -> App | Response:
        return who(request, trainers, "register models")

    def reader(request: Request) -> App | Response:
        return who(request, readers, "read records")

    @api.post("/v1/registry", response_model=None)
    async def begin(request: Request) -> Response:
        """Asked right before training. The job leaves out what is in `leave_out`, or it doesn't train. `earlier` names
        starts that came to nothing: whatever weights they left have to go as well."""
        app = trainer(request)
        if isinstance(app, Response) or lineage is None:
            return app  # type: ignore[return-value]
        try:
            plan, records = _plan(app, json.loads(await read_within(request, SET) or b""))
        except (ValueError, RecursionError):
            return error(400, BEGIN, "invalid_request")
        try:
            start: Start = (
                await run_in_threadpool(lineage.begin_made_up, plan)
                if records is None
                else await run_in_threadpool(lineage.begin, plan, records)
            )
        except NotNow as e:
            return _not_now(e)
        counts = {"learns_from": start.records, "people": start.people}
        said = {"ticket": start.ticket, "leave_out": sorted(start.leave_out), "earlier": list(start.earlier)}
        return JSONResponse(said | counts)

    @api.post("/v1/registry/{name}/{what}", response_model=None)
    async def change(request: Request, name: str, what: str) -> Response:
        """`ready` with its weights, `end` with a reason, and `files-gone` once somebody has deleted the weights."""
        app = trainer(request)
        if isinstance(app, Response) or lineage is None:
            return app  # type: ignore[return-value]
        if what not in CHANGES:
            return error(404, f"There is {', '.join(CHANGES)}.", "unknown_change")
        try:
            said = json.loads(await read_within(request, SMALL) or b"{}")
            values = [_word(said, field) for field in CHANGES[what]]
        except (ValueError, RecursionError):
            return error(400, f"Send {', '.join(CHANGES[what])}.", "invalid_request")

        def ready(*said: str) -> None:
            lineage.ready(*said)
            watch.look()  # it may be asked from now on

        def end(tenant: str, app: str, name: str, why: str) -> None:
            if busy := watch.answers(tenant, app, name):
                raise NotNow(f"it still answers {busy}: roll that back first")
            lineage.end(tenant, app, name, why)
            watch.look()  # from here on it isn't asked anything, in shadow either

        do: dict[str, Callable[..., None]] = {"ready": ready, "end": end, "files-gone": lineage.files_are_gone}
        try:
            await run_in_threadpool(do[what], app.tenant, app.name, name, *values)
        except NotNow as e:
            return _not_now(e)
        return JSONResponse({"model": name, "noted": what})

    @api.get("/v1/registry", response_model=None)
    async def models(request: Request) -> Response:
        app = reader(request)
        if isinstance(app, Response) or lineage is None:
            return app  # type: ignore[return-value]
        rows = await run_in_threadpool(lineage.models, app.tenant, app.name)
        slices = {s["student"]: s for s in routes.look(app.tenant, app.name)}
        return JSONResponse({"models": [_shown(m, slices.get(m["serves_as"])) for m in rows]})

    @api.get("/v1/deletions", response_model=None)
    async def deletions(request: Request) -> Response:
        """What became of each deletion. Models of the tenant's other apps are only counted."""
        app = reader(request)
        if isinstance(app, Response) or lineage is None:
            return app  # type: ignore[return-value]
        rows = await run_in_threadpool(lineage.deletions, app.tenant)
        return JSONResponse({"deletions": [_report(r, app.name) for r in rows]})

    @api.post("/v1/learned-from", response_model=None)
    async def learned_from(request: Request) -> Response:
        """Which models learned from this user, conversation, source or run. By POST: an id stays out of addresses."""
        app = reader(request)
        if isinstance(app, Response) or lineage is None:
            return app  # type: ignore[return-value]
        try:
            asked = json.loads(await read_within(request, WITH_ID) or b"")
            kind, raw = _word(asked, "kind"), _word(asked, "id", 12 * LONGEST_ID)
            raw = raw if kind == "run" else plain_id(raw)  # a run is filed as the app called it
            if kind not in KINDS or not raw:
                raise ValueError
        except Unclear:
            return error(400, UNREAD, "invalid_request")
        except (ValueError, RecursionError):
            return error(400, f"Send a kind ({', '.join(KINDS)}) and an id.", "invalid_request")
        code = raw[:128] if kind == "run" else coder.code(kind, app.tenant, raw)
        found = await run_in_threadpool(lineage.who_learned_from, app.tenant, app.name, kind, code)
        return JSONResponse({"models": found})


BEGIN = (
    'Send {"name", "task", "base", "dataset", "files", "plan"} and either "records", a list of request ids, or '
    '"made_up": true.'
)
CHANGES = {"ready": ("ticket", "weights", "serves_as"), "end": ("why",), "files-gone": ()}


def _word(said: Any, field: str, longest: int = 500) -> str:
    value = said.get(field) if isinstance(said, dict) else None
    if not isinstance(value, str) or not value.strip() or len(value) > longest:
        raise ValueError(field)
    value.encode()  # half an emoji is no text, and says so with a ValueError
    return value


def _plan(app: App, said: Any) -> tuple[Plan, list[str] | None]:
    if not isinstance(said, dict):
        raise ValueError("an object")
    records = said.get("records")
    if (said.get("made_up") is True) == isinstance(records, list):
        raise ValueError("one of the two")
    if records is not None and not all(isinstance(r, str) for r in records):
        raise ValueError("records")
    "".join(records or ()).encode()
    name, task, base, dataset, files = (_word(said, f) for f in ("name", "task", "base", "dataset", "files"))
    if "/" in name:
        raise ValueError("name")
    return Plan(app.tenant, app.name, task, name, base, dataset, files, _word(said, "plan")), records


def _not_now(e: NotNow) -> Response:
    text = str(e)
    return error(409, f"{text[0].upper()}{text[1:]}.", "not_now")


def _time(at: float | None) -> str | None:
    return None if at is None else when(at)


def _shown(m: dict[str, Any], s: dict[str, Any] | None) -> dict[str, Any]:
    times = ("oldest", "newest", "began", "ready", "ended", "files_gone", "replace_by")
    begun = next((e["at"] for e in s["history"] if e["why"] == "approved"), None) if s else None
    serving = {"stage": s["stage"], "share": s["share"], "card": s["card"], "approved": _time(begun)} if s else None
    return m | {k: _time(m[k]) for k in times} | {"serving": serving}


def _report(r: dict[str, Any], app: str) -> dict[str, Any]:
    mine = [m for m in r["models"] if m["app"] == app]
    times = ("replace_by", "ended", "files_gone")
    return {
        "kind": r["kind"],
        "at": when(r["at"]),
        "removed": r["removed"],
        "models": [{k: _time(v) if k in times else v for k, v in m.items() if k != "app"} for m in mine],
        "models_of_other_apps": len(r["models"]) - len(mine),
        "done": _time(r["done"]),
    }
