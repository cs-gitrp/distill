"""Everything of one app since a moment, deleted at once: for an app that leaves, or whose text was kept for a while
under a wrong setting (ADR-0022).

It takes the approver's key. An app's own key deletes one user, conversation, document or run at a time, and lies on
every machine of the app: neither a mistake there nor a thief may wipe three months.
"""

from __future__ import annotations

import json
from datetime import datetime
from functools import partial

from distill_core.events import EVERYTHING
from distill_core.store import TraceStore
from distill_gateway.app import SMALL, error, read_within
from distill_gateway.config import App, Settings, key_digest
from fastapi import FastAPI, Request, Response
from fastapi.concurrency import run_in_threadpool

SEND = (
    'Send {"tenant", "app", "since"}. `since` is a time with its zone, such as "2026-12-28T10:00:00+05:30", or null '
    "for everything there is."
)


def add_leaving(api: FastAPI, settings: Settings, approver_key: str | None, store: TraceStore | None) -> None:
    approvers = Settings({key_digest(approver_key): App("", "", "", "")}, b"") if approver_key else None

    @api.post("/v1/forget/everything", response_model=None)
    async def everything(request: Request) -> Response:
        """Every call the app has made since then, its outcomes, and the models that learned from them. It may go on
        meanwhile: calls that come in after this are recorded as before."""
        if approvers is None:
            return error(503, "No approver is set up on this server.", "no_approver")
        if approvers.app_for(request.headers.get("authorization")) is None:
            return error(401, "Only the approver's key can delete everything of an app.", "invalid_approver_key")
        if store is None:
            return error(503, "This gateway has no store to delete from.", "store_unavailable")
        try:
            asked = json.loads(await read_within(request, SMALL) or b"")
            tenant, app, since = _read(asked)
        except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
            return error(400, SEND, "invalid_request")
        if since > store.now():
            return error(400, "That moment is still to come. " + SEND, "invalid_request")
        named = any((a.tenant, a.name) == (tenant, app) for a in settings.apps.values())
        if not named and not await run_in_threadpool(store.knows, tenant, app):
            return error(404, "There is no such app, and nothing is kept of one.", "unknown_app")
        done: Response = await api.state.gone(tenant, EVERYTHING, app, partial(store.delete_since, tenant, app, since))
        return done


def _read(asked: dict[str, object]) -> tuple[str, str, float]:
    if set(asked) != {"tenant", "app", "since"}:  # one that was left out by mistake must not mean "all"
        raise ValueError
    tenant, app, since = asked["tenant"], asked["app"], asked["since"]
    if not isinstance(tenant, str) or not isinstance(app, str):
        raise TypeError
    if since is None:
        return tenant, app, 0.0
    at = datetime.fromisoformat(str(since))
    if at.tzinfo is None:  # ten o'clock where?
        raise ValueError
    return tenant, app, at.timestamp()
