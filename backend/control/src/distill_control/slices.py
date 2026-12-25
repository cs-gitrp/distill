"""Which tasks have a small model, who may let it answer, and how to stop it (S4, S6, S7).

DISTILL_SLICES is a JSON list, keys named by variable as in DISTILL_APPS:

    [{"tenant": "documind", "app": "web", "task": "rewrite", "fields": ["question"], "card": "results/x.json",
      "student": {"name": "rewrite@1", "base_url": "http://...", "model": "...", "key_env": "STUDENT_KEY"}}]

A slice starts in shadow and stays there without a card. Leaving it takes the approver's key and the hash of a card
whose answer is `promote`. An app's own key can look and can roll back, nothing more.

Every move is written down before the next request is judged. After a restart a rollout goes on where it was; one that
was rolled back stays that way, and one whose record is missing, unreadable or about another student or card is back in
shadow, where it answers nobody.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from distill_evals.card import NotReady, approvable
from distill_gateway.app import error
from distill_gateway.config import App, Settings, key_digest, need
from distill_gateway.students import Student
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from distill_control.alerts import Webhook
from distill_control.rollout import Event, Rollout, Stage
from distill_control.routing import Key, Route, Routes, json_with

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Slice:
    tenant: str
    app: str
    task: str
    student: Student = field(repr=False)
    fields: tuple[str, ...]  # what the app reads from an answer
    card: str | None = None  # hash of its evidence card, when that can be approved

    @property
    def key(self) -> Key:
        return self.tenant, self.app, self.task

    @property
    def name(self) -> str:
        return "/".join(self.key)


def from_env(env: Mapping[str, str], root: Path = Path()) -> list[Slice]:
    found = [_slice(row, env, root) for row in json.loads(env.get("DISTILL_SLICES", "").strip() or "[]")]
    if len({s.key for s in found}) != len(found):
        raise ValueError("DISTILL_SLICES names one task twice")
    return found


def _slice(row: Mapping[str, Any], env: Mapping[str, str], root: Path) -> Slice:
    s = row["student"]
    student = Student(
        name=s["name"],
        base_url=s["base_url"].rstrip("/"),
        model=s["model"],
        key=need(env, s["key_env"]) if "key_env" in s else "none",
        timeout_s=float(s.get("timeout_s", 5.0)),
    )
    if not row["fields"]:
        raise ValueError("a slice needs the fields its app reads, or no answer could be checked")
    out = Slice(row["tenant"], row["app"], row["task"], student, tuple(row["fields"]))
    if not row.get("card"):
        return out
    try:
        card = json.loads((root / row["card"]).read_text(encoding="utf-8"))
        if card.get("slice") != f"{out.tenant}/{out.task}":
            raise NotReady(f"it is about {card.get('slice')}")
        return Slice(*out.key, student, out.fields, approvable(card))
    except NotReady as e:  # it can still run in shadow
        log.warning("%s: its card can't be approved: %s", out.name, e)
        return out


class Diary:
    """Every move of every rollout, one JSON line each. Without a path it only lives as long as the server."""

    def __init__(self, path: Path | None) -> None:
        self._path = path

    def add(self, s: Slice, e: Event) -> None:
        if not self._path:
            return
        row = {"slice": s.name, "student": s.student.name, "card": s.card, "at": e.at, "stage": e.stage}
        with self._path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row | {"share": e.share, "why": e.why}, ensure_ascii=False) + "\n")

    def moves(self, s: Slice) -> list[Event]:
        """The moves of this student with this card. None when any line can't be read: it may be the rollback."""
        if not self._path or not self._path.exists():
            return []
        try:
            rows = [json.loads(line) for line in self._path.read_text(encoding="utf-8").splitlines()]
            mine = [r for r in rows if r["slice"] == s.name]
            if not mine or (mine[-1]["student"], mine[-1]["card"]) != (s.student.name, s.card):
                return []
            same = [r for r in mine if (r["student"], r["card"]) == (s.student.name, s.card)]
            return [Event(r["at"], Stage(r["stage"]), r["share"], r["why"]) for r in same]
        except (OSError, ValueError, KeyError, TypeError) as e:
            log.error("%s: its record can't be read (%s), so it is back in shadow", s.name, type(e).__name__)
            return []


def routes_for(slices: list[Slice], diary: Diary, webhook: str | None = None) -> Routes:
    routes = {}
    for s in slices:
        rollout = Rollout(s.name, s.student.name, s.card)
        try:
            rollout.resume(diary.moves(s), time.time())
        except ValueError as e:
            log.error("%s: its record doesn't fit (%s), so it is back in shadow", s.name, e)
        rollout.tell = _teller(s, diary, Webhook(webhook, s.name) if webhook else None)
        routes[s.key] = Route(rollout, s.student, json_with(**dict.fromkeys(s.fields, str)))
    return Routes(routes)


def _teller(s: Slice, diary: Diary, webhook: Webhook | None) -> Callable[[Event], None]:
    def tell(e: Event) -> None:
        try:
            diary.add(s, e)
        except OSError as x:  # the move itself stands, and people still hear of it
            log.error("%s: a move to %s could not be written down (%s)", s.name, e.stage, type(x).__name__)
        if webhook:
            webhook(e)

    return tell


def add_controls(api: FastAPI, settings: Settings, routes: Routes, approver_key: str | None) -> None:
    approvers = Settings({key_digest(approver_key): App("", "", "", "")}, b"") if approver_key else None

    @api.get("/v1/slices", response_model=None)
    async def look(request: Request) -> Response:
        app = settings.app_for(request.headers.get("authorization"))
        if app is None:
            return error(401, "Unknown Distill key.", "invalid_api_key")
        return JSONResponse({"slices": routes.look(app.tenant, app.name)})

    @api.post("/v1/slices/rollback", response_model=None)
    async def roll_back(request: Request) -> Response:
        """Back to the original model: one task, or every task of the app when none is named."""
        app = settings.app_for(request.headers.get("authorization"))
        if app is None:
            return error(401, "Unknown Distill key.", "invalid_api_key")
        raw = await request.body()
        asked = _object(raw)
        if asked is None:
            return error(400, "Send a JSON object, or nothing to roll back every task.", "invalid_request")
        task = asked.get("task")
        keys = [k for k in routes.keys() if k[:2] == (app.tenant, app.name) and task in (None, k[2])]
        if task is not None and not keys:
            return error(404, "This app has no small model for that task.", "unknown_task")
        for key in keys:
            routes.roll_back(key, time.time(), "asked for by hand")
        return JSONResponse({"slices": routes.look(app.tenant, app.name)})

    @api.post("/v1/slices/start", response_model=None)
    async def start(request: Request) -> Response:
        """Lets the small model answer its first share of requests. For the approver only, and for one exact card."""
        if approvers is None:
            return error(503, "No approver is set up on this server.", "no_approver")
        if approvers.app_for(request.headers.get("authorization")) is None:
            return error(401, "Only the approver's key can start a rollout.", "invalid_approver_key")
        asked = _object(await request.body()) or {}
        key = (str(asked.get("tenant")), str(asked.get("app")), str(asked.get("task")))
        if key not in routes.keys():
            return error(404, "There is no small model for that task.", "unknown_task")
        try:
            routes.start(key, time.time(), str(asked.get("card")))
        except PermissionError:
            return error(409, "That is not this task's evidence card, or it has none to approve.", "card_mismatch")
        except ValueError as e:
            return error(409, f"{str(e).capitalize()}.", "wrong_stage")
        return JSONResponse({"slices": routes.look(*key[:2])})


def _object(raw: bytes) -> dict[str, Any] | None:
    if not raw.strip():
        return {}
    try:
        asked = json.loads(raw)
    except ValueError:
        return None
    return asked if isinstance(asked, dict) else None
