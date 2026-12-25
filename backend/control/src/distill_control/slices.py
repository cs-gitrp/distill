"""Which tasks have a small model, who may let it answer, and how to stop it (S4, S6, S7).

DISTILL_SLICES is a JSON list, keys named by variable as in DISTILL_APPS:

    [{"tenant": "documind", "app": "web", "task": "rewrite", "opening": "Rewrite the user's latest message as one",
      "reads": {"question": {"text": [3, 400]}, "asks_for_opinion": "yes_or_no"}, "card": "results/cards/x.json",
      "student": {"model": "rewrite-0123456789ab", "base_url": "http://...", "key_env": "STUDENT_KEY"}}]

A slice starts in shadow and stays there without a card. The card must be about this very model (its name holds the
start of the weights' hash), these requests and this way of reading a reply; it also brings the whole prompt it covers,
the must-pass cases and what counts as slow. Leaving shadow takes the approver's key and the hash of a card whose answer
is `promote`. An app's own key can look and can roll back, nothing more.

Every move is written down before the next request is judged, and a start that can't be written down doesn't happen.
After a restart a rollout goes on where it was; one that was ever rolled back with this card stays that way, and one
whose record is missing or damaged is back in shadow, where it answers nobody.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from distill_core.replies import check_reads
from distill_evals.card import NotReady, approvable, fingerprint
from distill_gateway.app import error
from distill_gateway.config import App, Settings, key_digest, need
from distill_gateway.students import Student
from distill_learning.must_pass import cases, has_to_pass
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from distill_control.alerts import Webhook
from distill_control.rollout import Event, Limits, Rollout, Stage
from distill_control.routing import Key, Route, Routes

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Slice:
    tenant: str
    app: str
    task: str
    opening: str  # how the first message of its requests begins
    reads: Mapping[str, Any]  # what the app takes from an answer (distill_core.replies)
    student: Student = field(repr=False)
    card: str | None = None  # hash of its evidence card, when that can be approved
    slow_s: float | None = None
    cases: tuple[dict[str, Any], ...] = field(default=(), repr=False)  # must-pass, asked of the live model
    ending: str = ""  # how it ends, from the card

    @property
    def key(self) -> Key:
        return self.tenant, self.app, self.task

    @property
    def name(self) -> str:
        return "/".join(self.key)


def from_env(env: Mapping[str, str], root: Path | None = None) -> list[Slice]:
    """`root` is the folder the cards' paths count from: DISTILL_ROOT, or else where the server was started."""
    root = root or Path(env.get("DISTILL_ROOT", "").strip() or ".")
    found = [_slice(row, env, root) for row in json.loads(env.get("DISTILL_SLICES", "").strip() or "[]")]
    if len({s.key for s in found}) != len(found):
        raise ValueError("DISTILL_SLICES names one task twice")
    return found


def _slice(row: Mapping[str, Any], env: Mapping[str, str], root: Path) -> Slice:
    s = row["student"]
    student = Student(
        name=s["model"],
        base_url=s["base_url"].rstrip("/"),
        model=s["model"],
        key=need(env, s["key_env"]) if "key_env" in s else "none",
        timeout_s=float(s.get("timeout_s", 5.0)),
    )
    if not str(row["opening"]).strip():
        raise ValueError("a slice needs the words its requests begin with, or it would take every request of the task")
    out = Slice(row["tenant"], row["app"], row["task"], row["opening"], check_reads(row["reads"]), student)
    if not row.get("card"):
        return out
    path = root / row["card"]
    try:
        return _with_card(out, json.loads(path.read_text(encoding="utf-8")), root)
    except NotReady as e:  # it can still run in shadow
        log.warning("%s: its card can't be approved: %s", out.name, e)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        log.error("%s: its card %s can't be read (%s), so it stays in shadow", out.name, path, type(e).__name__)
    return out


def _with_card(s: Slice, card: Mapping[str, Any], root: Path) -> Slice:
    print_, serves = approvable(card), card["serves"]
    here = {"tenant": s.tenant, "app": s.app, "task": s.task, "reads": dict(s.reads)}
    for what, mine in (here | {"model": s.student.model}).items():
        if serves[what] != mine:
            raise NotReady(f"it is about another {what}: {serves[what]!r}")
    if not serves["opening"].startswith(s.opening):
        raise NotReady(f"it is about another opening: {serves['opening'][:80]!r}")
    if card["evidence"].get(serves["cases"]) != fingerprint(root / serves["cases"]):
        raise NotReady("the must-pass cases here are not those of its exam: new cases go in a file of their own")
    if s.student.timeout_s <= serves["slow_s"]:
        raise NotReady(f"the time limit of {s.student.timeout_s} s cuts off what counts as slow ({serves['slow_s']} s)")
    asked = tuple(c for c in cases(root / serves["cases"]) if has_to_pass(c))
    if not asked:
        raise NotReady("it brings no must-pass cases")
    exact = {"opening": serves["opening"], "ending": serves["ending"]}
    student = replace(s.student, add=serves["asks"])
    return replace(s, student=student, card=print_, slow_s=float(serves["slow_s"]), cases=asked, **exact)


class Diary:
    """Every move of every rollout, one JSON line each, on the disk before it counts as written. Without a path it only
    lives as long as the server."""

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._owed: list[str] = []
        self._lock = threading.Lock()

    def add(self, s: Slice, e: Event) -> None:
        """Raises OSError when it can't be written now; `catch_up` tries again."""
        if not self._path:
            return
        row = {"slice": s.name, "student": s.student.model, "card": s.card, "at": e.at, "stage": e.stage}
        with self._lock:
            self._owed.append(json.dumps(row | {"share": e.share, "why": e.why}, ensure_ascii=False))
        self.catch_up()

    def catch_up(self) -> None:
        """Writes what is owed, oldest first. With nothing owed it only checks that writing would work."""
        if not self._path:
            return
        with self._lock, self._path.open("ab+") as f:
            if f.tell():
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":  # the server stopped in the middle of a line
                    f.write(b"\n")
            f.write("".join(line + "\n" for line in self._owed).encode())
            f.flush()
            os.fsync(f.fileno())
            self._owed.clear()

    def moves(self, s: Slice) -> list[Event]:
        """The moves of this model with this card since the last line that can't be read: that one may have been a
        rollback, so what came before it no longer counts, except a rollback itself."""
        if not self._path or not self._path.exists():
            return []
        try:
            lines = self._path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as e:
            log.error("%s: its record can't be read (%s), so it is back in shadow", s.name, type(e).__name__)
            return []
        out: list[Event] = []
        for n, line in enumerate(lines, start=1):
            try:
                r = json.loads(line)
                same = (r["slice"], r["student"], r["card"]) == (s.name, s.student.model, s.card)
                move = Event(float(r["at"]), Stage(r["stage"]), float(r["share"]), str(r["why"]))
            except (ValueError, KeyError, TypeError):
                log.error("%s: line %d of the record can't be read, so what came before it is dropped", s.name, n)
                out = []
                continue
            if same:
                out.append(move)
                if move.stage is Stage.ROLLED_BACK:
                    return out
        return out


def routes_for(slices: list[Slice], diary: Diary, webhook: str | None = None) -> Routes:
    routes = {}
    for s in slices:
        limits = Limits(slow_s=s.slow_s) if s.slow_s else Limits()
        rollout = Rollout(s.name, s.student.model, s.card, limits, has_cases=bool(s.cases))
        try:
            rollout.resume(diary.moves(s) if s.card else [], time.time())
        except ValueError as e:
            log.error("%s: its record doesn't fit (%s), so it is back in shadow", s.name, e)
        hook = Webhook(webhook, s.name) if webhook else None
        rollout.tell = _teller(s, diary, hook)
        alert = hook.say if hook else None
        routes[s.key] = Route(rollout, s.student, s.opening, s.reads, list(s.cases), s.ending, alert)
    return Routes(routes)


def _teller(s: Slice, diary: Diary, webhook: Webhook | None) -> Callable[[Event], None]:
    def tell(e: Event) -> None:
        try:
            diary.add(s, e)
        except OSError as x:  # the move itself stands, people still hear of it, and the patrol writes it later
            log.error("%s: a move to %s could not be written down yet (%s)", s.name, e.stage, type(x).__name__)
        if webhook:
            webhook(e)

    return tell


def add_controls(
    api: FastAPI, settings: Settings, routes: Routes, approver_key: str | None, diary: Diary | None = None
) -> None:
    approvers = Settings({key_digest(approver_key): App("", "", "", "")}, b"") if approver_key else None

    @api.get("/v1/slices", response_model=None)
    async def look(request: Request) -> Response:
        app = settings.app_for(request.headers.get("authorization"))
        if app is None:
            return error(401, "Unknown Distill key.", "invalid_api_key")
        return JSONResponse({"slices": routes.look(app.tenant, app.name)})

    @api.post("/v1/slices/rollback", response_model=None)
    async def roll_back(request: Request) -> Response:
        """Back to the original model: `{"task": "..."}` for one, `{"all": true}` for every task of the app. Anything
        else is refused: a typing mistake must not stop the wrong thing, nor look as if it had stopped something."""
        app = settings.app_for(request.headers.get("authorization"))
        if app is None:
            return error(401, "Unknown Distill key.", "invalid_api_key")
        asked = _object(await request.body())
        task = asked.get("task") if asked else None
        if asked != {"all": True} and not (isinstance(task, str) and asked == {"task": task}):
            return error(400, 'Send {"task": "..."} for one task, or {"all": true} for all of them.', "invalid_request")
        keys = [k for k in routes.keys() if k[:2] == (app.tenant, app.name) and task in (None, k[2])]
        if task is not None and not keys:
            return error(404, "This app has no small model for that task.", "unknown_task")
        back = [k[2] for k in keys if routes.roll_back(k, time.time(), "asked for by hand")]
        return JSONResponse({"rolled_back": back, "slices": routes.look(app.tenant, app.name)})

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
            if diary:
                diary.catch_up()
        except OSError:  # a start nobody can find after a crash is worse than none
            return error(503, "The rollout's record can't be written, so it was not started.", "record_unavailable")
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
