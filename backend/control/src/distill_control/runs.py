"""Reading what was recorded, one run at a time, and hearing from the app how a run went.

- An app's own key can't read anything back. That key sits in the app's server and in its settings, and whoever got hold
  of it would have every recorded conversation. Reading needs a key of its own, held by the people who look at runs.
- What comes out has tags where personal details were ("<PERSON_1>"), never the stand-ins made for training, which look
  like real details.
- A run is what is left of it: calls that were deleted or are past their keeping time aren't here, nor mentioned.
- What can't be known is null, and says why: a call without token counts makes the run's total unknown, not smaller.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from distill_core.store import LATER, TraceStore
from distill_core.tools import offered
from distill_evals.board import board
from distill_gateway.app import SMALL, error, read_within
from distill_gateway.config import App, Settings, key_digest, need
from fastapi import FastAPI, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

PAGE, MOST = 50, 200
LATEST_S = 3600.0  # the longest line of texts that the server lets wait is scrubbed in half of that
SETTINGS = ("temperature", "max_tokens", "max_completion_tokens", "reasoning_effort", "response_format", "tool_choice")


@dataclass(frozen=True, slots=True)
class Prices:
    models: Mapping[str, tuple[float, float]] = field(default_factory=dict)  # dollars for a million tokens, in and out
    machine_usd_per_hour: float | None = None  # what a small model would run on


def readers_from(env: Mapping[str, str], settings: Settings, name: str = "DISTILL_READERS") -> Settings:
    """[{"tenant": "...", "app": "...", "key_env": "..."}]. A key is named, never written there."""
    apps = {}
    for row in json.loads(env.get(name, "").strip() or "[]"):
        key = need(env, row["key_env"])
        if settings.app_for(f"Bearer {key}"):
            raise ValueError(f"an app holds a key of {name}: whoever got hold of the app's key could do that as well")
        if not any((a.tenant, a.name) == (row["tenant"], row["app"]) for a in settings.apps.values()):
            raise ValueError(f"{name} names an app that isn't there: {row['tenant']}/{row['app']}")
        if key_digest(key) in apps:
            raise ValueError(f"{name} has one key twice: each app needs a key of its own")
        apps[key_digest(key)] = App(row["tenant"], row["app"], "", "")
    return Settings(apps, settings.code_key)


def prices_from(listed: Mapping[str, Any]) -> Prices:
    machine = next((m["usd_per_hour"] for m in listed["machines"] if m["used_for"] == "student"), None)
    return Prices({p["model"]: (p["in"], p["out"]) for p in listed["models"]}, machine)


def add_runs(
    api: FastAPI, settings: Settings, readers: Settings, store: TraceStore | None, prices: Prices | None = None
) -> None:
    prices = prices or Prices()

    def reader(request: Request) -> App | Response:
        if not readers.apps:
            return error(503, "No reading key is set up on this server.", "no_reader")
        if app := readers.app_for(request.headers.get("authorization")):
            return app if store else error(503, "This server has no store to read from.", "store_unavailable")
        if settings.app_for(request.headers.get("authorization")):
            return error(403, "An app's own key can't read records. Use the reading key.", "not_a_reader")
        return error(401, "Unknown reading key.", "invalid_reader_key")

    @api.get("/v1/runs", response_model=None)
    async def runs(request: Request, task: str | None = None, before: str | None = None, limit: int = PAGE) -> Response:
        app = reader(request)
        if isinstance(app, Response) or store is None:
            return app  # type: ignore[return-value]
        try:
            start = _cursor(before) if before else None
        except ValueError:
            return error(400, "`before` is the `next` of an earlier page.", "invalid_request")
        most = min(max(limit, 1), MOST)
        found = await run_in_threadpool(store.runs, app.tenant, app.name, task=task, before=start, most=most + 1)
        page = found[:most]
        last = page[-1] if len(found) > most else None
        return JSONResponse(
            {
                "runs": [_summary(r) for r in page],
                "next": f"{last['began']!r}~{last['id']}" if last else None,
                "kept_for_days": store.kept_for_days,
                "keeps_text": store.keeps_text,
            }
        )

    @api.get("/v1/board", response_model=None)
    async def jobs(request: Request) -> Response:
        """What a small model could take over, and what stands in the way of each job."""
        app = reader(request)
        if isinstance(app, Response) or store is None:
            return app  # type: ignore[return-value]
        says = settings.touches(app.tenant, app.name)
        calls = await run_in_threadpool(store.calls, app.tenant, app.name)
        texts = await run_in_threadpool(store.examples, app.tenant, app.name)
        return JSONResponse(
            await run_in_threadpool(board, calls, prices.models, prices.machine_usd_per_hour, texts, says)
        )

    @api.get("/v1/runs/{run_id:path}", response_model=None)
    async def run(request: Request, run_id: str) -> Response:
        app = reader(request)
        if isinstance(app, Response) or store is None:
            return app  # type: ignore[return-value]
        rows = await run_in_threadpool(store.run, app.tenant, app.name, run_id)
        if not rows:
            return error(404, "No such run. It may have been deleted, or be past its keeping time.", "unknown_run")
        outcome = await run_in_threadpool(store.outcome, app.tenant, app.name, run_id)
        return JSONResponse(told(run_id, rows, prices, store.now()) | {"outcome": _read_outcome(outcome)})

    @api.post("/v1/runs/{run_id:path}/outcome", response_model=None)
    async def outcome(request: Request, run_id: str) -> Response:
        """How a run went, from the app itself, with the app's own key. Only yes or no, a number and a short code fit:
        a free text could hold somebody's words, and nothing here would scrub them."""
        app = settings.app_for(request.headers.get("authorization"))
        if app is None:
            return error(401, "Unknown Distill key.", "invalid_api_key")
        if store is None:
            return error(503, "This server has no store.", "store_unavailable")
        try:
            said = _outcome(json.loads(await read_within(request, SMALL) or b""))
        except (ValueError, RecursionError):
            return error(400, OUTCOME, "invalid_request")
        run_id = run_id[:128]  # as the gateway files it
        if not await run_in_threadpool(store.note_outcome, app.tenant, app.name, run_id, said):
            return error(410, "That run was deleted, so nothing about it is kept.", "run_deleted")
        return JSONResponse({"noted": sorted(said)})


OUTCOME = (
    'Send one or more of {"success": true, "score": 0.0 to 1.0, "thumbs": "up" or "down", "event": "a_short_code"}.'
)


def _outcome(asked: Any) -> dict[str, str]:
    said = {}
    if not isinstance(asked, dict) or not asked:
        raise ValueError
    for kind, value in asked.items():
        fits = {
            "success": isinstance(value, bool),
            "score": isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value <= 1,
            "thumbs": value in ("up", "down"),
            "event": isinstance(value, str) and value.isascii() and value.isidentifier() and len(value) <= 40,
        }
        if not fits.get(kind):
            raise ValueError
        said[kind] = json.dumps(value)
    return said


def _read_outcome(said: Mapping[str, str]) -> dict[str, Any] | None:
    return {kind: json.loads(value) for kind, value in said.items()} or None


def _cursor(text: str) -> tuple[float, str]:
    began, _, run_id = text.partition("~")
    if not run_id or not math.isfinite(float(began)):
        raise ValueError
    return float(began), run_id


def by(route: str) -> str:
    """Who answered: the original model, a small one, the cache, or the original after a small one's try was no use."""
    who = {
        "student": "small",
        "escalated": "handed back",
        "shadow": "small",
        "import": "original",
        "second": "original",
    }
    return who.get(route.partition(":")[0], route)


def _summary(r: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": r["id"],
        "at": when(r["began"]),
        "took_s": None if r["took_s"] is None else round(r["took_s"], 3),
        "calls": r["calls"],
        "failed": r["failed"],
        "tasks": list(dict.fromkeys(r["tasks"] or ())),
        "by": Counter(by(route) for route in r["routes"]),
        "input_tokens": r["input_tokens"],
        "output_tokens": r["output_tokens"],
        "with_text": r["with_text"],
        "put_together": put_together(r["id"], r["in_a_run"]),
        "outcome": _read_outcome(r["outcome"]),
    }


def put_together(run_id: str, in_a_run: bool) -> str:
    """Whether the app said which calls belong together, or the stitcher worked it out. A call that nothing
    is known of stays alone."""
    if not in_a_run:
        return "one call by itself"
    return "worked out" if run_id.startswith("s_") else "told by the app"


def when(at: float) -> str:
    return datetime.fromtimestamp(at, UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def told(run_id: str, rows: Iterable[Mapping[str, Any]], prices: Prices, now: float) -> dict[str, Any]:
    """One run as a story: its calls in order, each with only what is new in it."""
    rows = list(rows)
    start = min(r["at"] for r in rows)
    calls: dict[str, dict[str, Any]] = {}
    earlier: list[list[str]] = []  # every conversation so far, to say what a call repeats
    for r in rows:
        call = _call(r, start, now, prices, earlier)
        if r["shadow_of"] is None:
            calls[r["id"]] = call | {"copies": []}
        elif r["shadow_of"] in calls:
            del call["request"]  # the same as above
            calls[r["shadow_of"]]["copies"].append(call)
    steps = list(calls.values())
    ends = [r["at"] + r["total_ms"] / 1000 for r in rows if not r["shadow_of"] and r["total_ms"] is not None]
    return {
        "id": run_id,
        "at": when(start),
        "took_s": round(max(ends, default=start) - start, 3) if len(ends) == len(steps) else None,
        "put_together": put_together(run_id, any(r["in_a_run"] for r in rows)),
        "input_tokens": _sum(s["input_tokens"] for s in steps),
        "output_tokens": _sum(s["output_tokens"] for s in steps),
        # a second look at an answer is on the provider's bill too, though it is no step of the run
        "provider_usd": _sum(c["provider_usd"] for s in steps for c in (s, *s["copies"])),
        "calls": steps,
    }


def _sum(numbers: Iterable[Any]) -> Any:
    """Null as soon as one is unknown: a total that leaves something out would look like a smaller one."""
    known = list(numbers)
    return None if None in known else round(sum(known), 10)


def _why_not(r: Mapping[str, Any], now: float) -> str:
    """The text of a call follows its counts, unless the server was stopped or had no room for it any more."""
    why: str = r["no_text"] or "counts only"
    return "not scrubbed in time" if why == LATER and now - r["at"] > LATEST_S else why


def _seconds(ms: float | None) -> float | None:
    return None if ms is None else round(ms / 1000, 3)


def _call(r: Mapping[str, Any], start: float, now: float, prices: Prices, earlier: list[list[str]]) -> dict[str, Any]:
    price, used_in, used_out = prices.models.get(r["model"] or ""), r["input_tokens"], r["output_tokens"]
    second = r["route"].startswith("second:")  # the original, asked the same after a small model had answered
    usd: float | None = 0.0  # a small model costs its machine and the cache nothing: neither is on the provider's bill
    if by(r["route"]) in ("original", "handed back"):
        known = price and used_in is not None and used_out is not None
        usd = round((used_in * price[0] + used_out * price[1]) / 1e6, 10) if price and known else None
    out = {
        "id": r["id"],
        "after_s": round(r["at"] - start, 3),
        "took_s": _seconds(r["total_ms"]),
        "first_word_s": _seconds(r["first_word_ms"]),
        "task": r["task"],
        "asked_of": r["model"],
        "by": by(r["route"]),
        "small_model": None if second else r["route"].partition(":")[2] or None,
        "second_look": second,
        "status": r["status"],
        "completed": r["completed"],
        # whether the app said whose it is. Without that no deletion could find it, so its text isn't kept
        "said": {"user": r["of_user"], "conversation": r["of_conversation"], "documents": r["documents"]},
        "input_tokens": used_in,
        "output_tokens": used_out,
        "provider_usd": usd,
        "no_text": None if r["request"] else _why_not(r, now),
        "request": None,
        "reply": None,
        "tags": [],
    }
    if not r["request"]:
        return out
    request, reply = json.loads(r["request"]), json.loads(r["reply"])
    said = [json.dumps(m, sort_keys=True) for m in request["messages"]]
    answer = reply["choices"][0]
    before = max((_shared(e, said) for e in earlier), default=0)
    if r["shadow_of"] is None:
        earlier.append([*said, json.dumps(answer["message"], sort_keys=True)])
    return (
        out
        | {
            "request": {
                "repeats": before,  # so many messages stand in an earlier call already, and are left out here
                "messages": request["messages"][before:],
                "tools": list(offered(request)),
                "settings": {k: request[k] for k in SETTINGS if k in request},
            },
            "reply": answer["message"] | {"finish_reason": answer["finish_reason"]},
            "tags": sorted({*json.loads(r["request_tags"]), *json.loads(r["reply_tags"])}),
        }
    )


def _shared(a: list[str], b: list[str]) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n
