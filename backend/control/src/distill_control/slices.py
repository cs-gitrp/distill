"""Which tasks have a small model, who may let it answer, and how to stop it (S4, S6, S7).

DISTILL_SLICES is a JSON list, keys named by variable as in DISTILL_APPS:

    [{"tenant": "documind", "app": "web", "task": "rewrite", "opening": "Rewrite the user's latest message as one",
      "reads": {"question": {"text": [3, 400]}, "asks_for_opinion": "yes_or_no"}, "card": "results/cards/x.json",
      "student": {"model": "rewrite-0123456789ab", "base_url": "http://...", "key_env": "STUDENT_KEY"}}]

With `"learnt": ["2026-11-01", "2026-11-29"]`, the time its model learnt from and was examined on (UTC, without the last
day), the server also looks whether its calls still look like those (distill_control.drift).

A slice starts in shadow and stays there without a card that says yes. With one that says no it is asked as in its exam
all the same, or its copies would be compared for nothing. The card must be about this very model (its name holds the
start of the weights' hash), these requests and this way of reading a reply; it also brings the whole prompt it covers,
the must-pass cases and what counts as slow. Leaving shadow takes the approver's key and the hash of a card whose answer
is `promote`. An app's own key can look and can roll back, nothing more.

Every move is written down before the next request is judged, and a start that can't be written down doesn't happen. A
rollback happens either way, and waits a moment at most for a disk that hangs; until it is on the disk, `/v1/slices`
names it under `not_written_yet`.
After a restart a rollout goes on where it was; one that was ever rolled back with this card stays that way, and one
whose record is missing or damaged is back in shadow, where it answers nobody.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from distill_core import clock
from distill_core.alike import Usual
from distill_core.events import Kind
from distill_core.frames import Frame, Swap
from distill_core.replies import check_reads
from distill_core.shapes import Shape
from distill_evals.card import MADE_UP, NotReady, approvable, digest, fingerprint, named_after
from distill_gateway.app import SMALL, error, read_within
from distill_gateway.config import App, Settings, key_digest, need
from distill_gateway.students import Student
from distill_learning.must_pass import cases, has_to_pass
from fastapi import FastAPI, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from distill_control.alerts import Webhook
from distill_control.rollout import Event, Limits, Rollout, Stage, WrongCard
from distill_control.routing import Key, Route, Routes
from distill_control.watched import Notes

log = logging.getLogger(__name__)
WAIT_S = 0.2  # for the disk, while every request waits too. A healthy one needs a few milliseconds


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
    from_people: bool = False  # what its small model learned from, from the card
    weights: str = ""  # which ones it is about, from the card
    tools: tuple[Mapping[str, Any], ...] | None = None  # the ones of its exam, from the card
    learnt: tuple[float, float] | None = None  # the time its model learnt from
    # how alike its answers and the original's were in the exam, from the card. Without it nobody looks twice
    usual: Mapping[str, Usual] = field(default_factory=dict, repr=False)

    @property
    def key(self) -> Key:
        return self.tenant, self.app, self.task

    @property
    def name(self) -> str:
        return "/".join(self.key)


def from_env(
    env: Mapping[str, str], root: Path | None = None, owner_says: Mapping[Key, Sequence[Kind]] | None = None
) -> list[Slice]:
    """`root` is the folder the cards' paths count from: DISTILL_ROOT, or else where the server was started.
    `owner_says` is what tasks touch that nobody can put right afterwards (`App.touches`)."""
    root = root or Path(env.get("DISTILL_ROOT", "").strip() or ".")
    found = [
        _slice(row, env, root, owner_says or {}) for row in json.loads(env.get("DISTILL_SLICES", "").strip() or "[]")
    ]
    if len({s.key for s in found}) != len(found):
        raise ValueError("DISTILL_SLICES names one task twice")
    return found


def _slice(
    row: Mapping[str, Any], env: Mapping[str, str], root: Path, owner_says: Mapping[Key, Sequence[Kind]]
) -> Slice:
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
    learnt = _time(row["learnt"]) if "learnt" in row else None
    out = Slice(
        row["tenant"], row["app"], row["task"], row["opening"], check_reads(row["reads"]), student, learnt=learnt
    )
    if not row.get("card"):
        return out
    path = root / row["card"]
    try:
        card = json.loads(path.read_text(encoding="utf-8"))
        out = _as_examined(out, card)
        return _with_card(out, card, root, owner_says.get(out.key, ()))
    except NotReady as e:  # it can still run in shadow
        log.warning("%s: its card can't be approved: %s", out.name, e)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        log.error("%s: its card %s can't be read (%s), so it stays in shadow", out.name, path, type(e).__name__)
    return out


def _time(span: Sequence[str]) -> tuple[float, float]:
    start, end = (datetime.fromisoformat(t) for t in span)
    since, until = (t.replace(tzinfo=t.tzinfo or UTC).timestamp() for t in (start, end))
    if since >= until:
        raise ValueError("the time a model learnt from has to begin before it ends")
    return since, until


def _as_examined(s: Slice, card: Mapping[str, Any]) -> Slice:
    """The model asked and heard the way it was in its exam, whatever came of that."""
    if card["hash"] != digest(card):
        raise NotReady("the card was changed after it was made")
    serves = card["serves"]
    here = {"tenant": s.tenant, "app": s.app, "task": s.task, "reads": dict(s.reads)}
    for what, mine in (here | {"model": s.student.model}).items():
        if serves[what] != mine:
            raise NotReady(f"it is about another {what}: {serves[what]!r}")
    if not named_after(s.student.model, str(card["model"]["weights"])):
        raise NotReady("its model isn't named after the weights of its exam")
    if not serves["opening"].startswith(s.opening):
        raise NotReady(f"it is about another opening: {serves['opening'][:80]!r}")
    exact = Frame(serves["opening"], serves["ending"])
    words = Swap(exact, Frame(**serves["words"])) if serves.get("words") else None
    shape = Shape.load(serves["shape"]) if serves.get("shape") else None
    if shape and not all(name in dict(shape.fields) for name in s.reads):
        raise NotReady("its short replies leave out something the app reads")
    return replace(s, student=replace(s.student, add=serves["asks"], words=words, shape=shape))


def _with_card(s: Slice, card: Mapping[str, Any], root: Path, owner_says: Sequence[Kind]) -> Slice:
    print_, serves = approvable(card), card["serves"]
    if missed := [k for k in owner_says if k not in card["rule"].get("touches", ())]:
        raise NotReady(f"its owner says that it touches {' and '.join(missed)}, and its exam didn't look at that")
    if card["evidence"].get(serves["cases"]) != fingerprint(root / serves["cases"]):
        raise NotReady("the must-pass cases here are not those of its exam: new cases go in a file of their own")
    if s.student.timeout_s <= serves["slow_s"]:
        raise NotReady(f"the time limit of {s.student.timeout_s} s cuts off what counts as slow ({serves['slow_s']} s)")
    asked = tuple(c for c in cases(root / serves["cases"]) if has_to_pass(c))
    if not asked:
        raise NotReady("it brings no must-pass cases")
    if s.student.words:
        for case in asked:
            s.student.words.put(case["prompt"])  # raises when the cases aren't in the words that it replaces
    exact = {"opening": serves["opening"], "ending": serves["ending"]}
    people = set(card["learned_from"]) != {MADE_UP}
    out = replace(s, card=print_, slow_s=float(serves["slow_s"]), cases=asked, from_people=people, **exact)
    usual = {name: Usual.load(counted) for name, counted in (serves.get("usual") or {}).items()}
    if usual and usual.keys() != s.reads.keys():
        raise NotReady("its card says how alike the answers were in other fields than the app reads")
    return replace(out, weights=str(card["model"]["weights"]), tools=tuple(serves.get("tools", ())), usual=usual)


class Diary:
    """Every move of every rollout, one JSON line each, on the disk before it counts as written. Without a path it only
    lives as long as the server."""

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._owed: list[tuple[str, str]] = []  # slice, line
        self._lock = threading.Lock()  # the list
        self._writing = threading.Lock()  # the file: held for as long as the disk takes

    def add(self, s: Slice, e: Event) -> None:
        """A disk that is full or hangs can't stop this move: `catch_up` writes it later."""
        if not self._path:
            return
        with self._lock:
            self._owed.append((s.name, _line(s, e)))

        def write() -> None:
            try:
                self.catch_up()
            except OSError as x:
                log.error("%s: a move to %s could not be written down yet (%s)", s.name, e.stage, type(x).__name__)

        writer = threading.Thread(target=write, name="diary", daemon=True)
        writer.start()
        writer.join(WAIT_S)

    def add_or_fail(self, s: Slice, e: Event) -> None:
        """Waits for the disk as long as it takes. Raises OSError when it can't be written, and then it never is."""
        if self._path:
            with self._writing:
                self._write(self._path, _line(s, e))

    def catch_up(self) -> None:
        """Writes what is owed, oldest first."""
        with self._writing:
            if self._path and self.owes():
                self._write(self._path)

    def owes(self) -> set[str]:
        """Slices with a move that isn't on the disk yet: a restart now would undo it."""
        with self._lock:
            return {name for name, _ in self._owed}

    def _write(self, path: Path, last: str | None = None) -> None:
        with self._lock:
            lines = [line for _, line in self._owed]
        text = "".join(line + "\n" for line in lines + ([last] if last else [])).encode()
        with path.open("ab+", buffering=0) as f:  # unbuffered, so nothing is written after this has failed
            size = f.seek(0, os.SEEK_END)
            if size:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":  # the server stopped in the middle of a line
                    text = b"\n" + text
            try:
                if f.write(text) != len(text):
                    raise OSError("only a part could be written")
                os.fsync(f.fileno())
            except OSError:
                with contextlib.suppress(OSError):  # this works on a full disk too
                    f.truncate(size)
                raise
        with self._lock:
            del self._owed[: len(lines)]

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


def _line(s: Slice, e: Event) -> str:
    row = {"slice": s.name, "student": s.student.model, "card": s.card, "at": e.at, "stage": e.stage}
    return json.dumps(row | {"share": e.share, "why": e.why})


def routes_for(slices: list[Slice], diary: Diary, webhook: str | None = None, notes: Notes | None = None) -> Routes:
    routes, notes = {}, notes or Notes(None)
    for s in slices:
        limits = Limits(slow_s=s.slow_s) if s.slow_s else Limits()
        rollout = Rollout(s.name, s.student.model, s.card, limits, has_cases=bool(s.cases), second=s.usual)
        try:
            rollout.resume(diary.moves(s) if s.card else [], clock.now())
        except ValueError as e:
            log.error("%s: its record doesn't fit (%s), so it is back in shadow", s.name, e)
        _remember(s, rollout, notes)
        hook = Webhook(webhook, s.name) if webhook else None
        rollout.tell = _teller(s, rollout, diary, hook)
        alert = hook.say if hook else None
        cases = list(s.cases)
        whose = s.from_people, s.weights, s.tools
        routes[s.key] = Route(rollout, s.student, s.opening, s.reads, cases, s.ending, alert, *whose)
    return Routes(routes)


def _remember(s: Slice, rollout: Rollout, notes: Notes) -> None:
    """Goes on with the counts of its copies and its second looks, and keeps them from now on."""
    whose = {"student": s.student.model, "card": s.card}
    if (kept := notes.of(s.name, whose)) and rollout.stage is not Stage.ROLLED_BACK:
        try:
            rollout.watched.load(kept, live=rollout.stage is not Stage.SHADOW)
        except (ValueError, KeyError, TypeError, IndexError) as e:
            log.error("%s: the counts of its second looks don't fit (%s), so they begin anew", s.name, type(e).__name__)
    rollout.keep = lambda counts, wait: notes.keep(s.name, whose | counts, wait)


def _teller(s: Slice, rollout: Rollout, diary: Diary, webhook: Webhook | None) -> Callable[[Event], None]:
    def tell(e: Event) -> None:
        if rollout.stage is Stage.SHADOW:  # a start is told before it is made
            diary.add_or_fail(s, e)
        else:
            diary.add(s, e)
        if webhook:
            webhook(e)

    return tell


def add_controls(
    api: FastAPI,
    settings: Settings,
    routes: Routes,
    approver_key: str | None,
    diary: Diary | None = None,
    refuses: Callable[[Key], str | None] | None = None,
) -> None:
    """`refuses` says why a task's small model may not start, whatever its card says."""
    approvers = Settings({key_digest(approver_key): App("", "", "", "")}, b"") if approver_key else None

    def seen(tenant: str, app: str) -> dict[str, Any]:
        rows, owed = routes.look(tenant, app), diary.owes() if diary else set()
        return {"slices": rows, "not_written_yet": [r["task"] for r in rows if f"{tenant}/{app}/{r['task']}" in owed]}

    @api.get("/v1/slices", response_model=None)
    async def look(request: Request) -> Response:
        app = settings.app_for(request.headers.get("authorization"))
        if app is None:
            return error(401, "Unknown Distill key.", "invalid_api_key")
        return JSONResponse(seen(app.tenant, app.name))

    @api.post("/v1/slices/rollback", response_model=None)
    async def roll_back(request: Request) -> Response:
        """Back to the original model: `{"task": "..."}` for one, `{"all": true}` for every task of the app. Anything
        else is refused: a typing mistake must not stop the wrong thing, nor look as if it had stopped something."""
        app = settings.app_for(request.headers.get("authorization"))
        if app is None:
            return error(401, "Unknown Distill key.", "invalid_api_key")
        asked = _object(await read_within(request, SMALL))
        task = asked.get("task") if asked else None
        if asked != {"all": True} and not (isinstance(task, str) and asked == {"task": task}):
            return error(400, 'Send {"task": "..."} for one task, or {"all": true} for all of them.', "invalid_request")
        keys = [k for k in routes.keys() if k[:2] == (app.tenant, app.name) and task in (None, k[2])]
        if task is not None and not keys:
            return error(404, "This app has no small model for that task.", "unknown_task")
        back = [k[2] for k in keys if routes.roll_back(k, clock.now(), "asked for by hand")]
        return JSONResponse({"rolled_back": back} | seen(app.tenant, app.name))

    @api.post("/v1/slices/start", response_model=None)
    async def start(request: Request) -> Response:
        """Lets the small model answer its first share of requests. For the approver only, and for one exact card."""
        if approvers is None:
            return error(503, "No approver is set up on this server.", "no_approver")
        if approvers.app_for(request.headers.get("authorization")) is None:
            return error(401, "Only the approver's key can start a rollout.", "invalid_approver_key")
        asked = _object(await read_within(request, SMALL)) or {}
        key = (str(asked.get("tenant")), str(asked.get("app")), str(asked.get("task")))
        if key not in routes.keys():
            return error(404, "There is no small model for that task.", "unknown_task")
        if why := await run_in_threadpool(refuses, key) if refuses else None:
            return error(409, f"It can't start: {why}.", "may_not_answer")
        try:
            await asyncio.to_thread(routes.start, key, clock.now(), str(asked.get("card")))
        except OSError:  # a start nobody can find after a crash is worse than none
            return error(503, "The rollout's record can't be written, so it was not started.", "record_unavailable")
        except WrongCard:
            return error(409, "That is not this task's evidence card, or it has none to approve.", "card_mismatch")
        except ValueError as e:
            return error(409, f"{str(e).capitalize()}.", "wrong_stage")
        if why := await run_in_threadpool(refuses, key) if refuses else None:  # it came true while this was written
            routes.roll_back(key, clock.now(), why)
        return JSONResponse(seen(*key[:2]))


def _object(raw: bytes | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not raw.strip():
        return {}
    try:
        asked = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    return asked if isinstance(asked, dict) else None
