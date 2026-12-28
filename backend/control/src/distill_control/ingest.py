"""Taking in the calls an app has already made, so that learning doesn't start from nothing.

An imported call goes the way of a live one: the same rules about what may be kept, the same codes instead of names, the
same scrubber and store. So a deletion finds it, and what was deleted stays out however often its file is sent.

- **Live calls go first.** An import works in the recorder's own place, and only while no live call waits to be written.
- **It ends in time.** After `WORK_S` the answer says how much is left. Sending the same lines again goes on from there,
  because a call that is here already is known by its id. Only a 200 means that every line was dealt with.
- **A mistake can be mended.** A call of which only counts were kept, say because its line named no user, gets its text
  when it is sent again and text may be kept now.
- **It can't be used to read.** The answer has counts, line numbers and reasons in our words, never a word of a line.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from datetime import datetime
from typing import Any
from urllib.parse import quote

import duckdb
from distill_core import clock
from distill_core.codes import Coder
from distill_core.events import CaptureEvent, Keep
from distill_core.store import DAY, TraceStore
from distill_gateway.app import UNREAD, error, read_within
from distill_gateway.capture import GIVE_UP, Capture, Unclear, keep_for, links_for, plain_id
from distill_gateway.config import App, Settings
from distill_learning.stitch import GAP_S, Stitcher
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from starlette.requests import ClientDisconnect

from distill_control import otel

log = logging.getLogger(__name__)
ROUTE = "import"
MOST_BYTES = 5_000_000  # of one request
MOST_CALLS = 1_000
LINE_BYTES = 1_000_000  # nothing else in this process moves while one line is read
MOST_SOURCES = 200
LISTED = 50  # refused lines that are told one by one
READ_S = 60.0  # for a request to arrive
WORK_S = 20.0  # before it is answered, finished or not: a connection that is silent for long gets cut
OTLP_WORK_S = 8.0  # exporters of spans give up after 10 s
TURN_S = 0.1  # of calls in a row, before live ones get a chance
REMEMBERED_APPS = 20
NEEDED = {"id", "at", "request", "response"}
FIELDS = NEEDED | {"run", "task", "user", "conversation", "sources", "total_ms", "first_word_ms", "status", "private"}
NOT_FINISHED = "Not all of it was dealt with. Send the same again: nothing is taken in twice."


class Refused(ValueError):
    """Why a line isn't taken. It goes back to the app, so it never quotes the line."""


class TooMany(ValueError):
    pass


def add_ingest(
    api: FastAPI,
    settings: Settings,
    store: TraceStore | None,
    run_for: Callable[[CaptureEvent], str | None],
    now: Callable[[], float] = clock.now,
) -> None:
    capture: Capture = api.state.capture
    coder = Coder(settings.code_key)
    importing: set[tuple[str, str]] = set()

    async def take(request: Request, kind: str, work_s: float) -> Batch | Response:
        app = settings.app_for(request.headers.get("authorization"))
        if app is None:
            return error(401, "Unknown Distill key.", "invalid_api_key")
        if store is None:
            return error(503, "This server has no store.", "store_unavailable")
        if request.headers.get("content-type", "").partition(";")[0].strip().lower() != kind:
            return error(
                415, f"Send it as {kind}. Other formats, such as protobuf, can't be read here.", "not_readable"
            )
        if request.headers.get("content-encoding", "identity").strip().lower() != "identity":
            return error(415, "Send it without compression.", "not_readable")
        where = (app.tenant, app.name)
        if where in importing:
            return _later(
                429, "An import for this app is still running. Send this when it is over.", "import_running", 5
            )
        importing.add(where)  # before anything is read, so that an app never holds more than one request's memory
        try:
            async with asyncio.timeout(READ_S):
                body = await read_within(request, MOST_BYTES)
            if body is None:
                return error(413, f"Send at most {MOST_BYTES:,} bytes at a time.", "request_too_large")
            batch = Batch(app, coder, store, run_for, settings.max_captured_bytes, now())
            await asyncio.to_thread(batch.read_lines if kind.endswith("ndjson") else batch.read_spans, body)
            await _work(capture, batch, time.monotonic() + work_s)
            return batch
        except (TimeoutError, ClientDisconnect):
            return error(408, "It did not arrive in time.", "request_timeout")
        except TooMany:
            return error(413, f"Send at most {MOST_CALLS:,} calls at a time.", "request_too_large")
        except Refused as e:  # the whole of it
            return error(400, str(e), "invalid_request")
        except duckdb.Error as e:
            log.error("import: the store can't be asked (%s)", type(e).__name__)
            return _later(503, "The store did not answer. Send the same again.", "store_unavailable", 5)
        finally:
            importing.discard(where)

    @api.post("/v1/ingest/jsonl", response_model=None)
    async def jsonl(request: Request) -> Response:
        """Finished calls, one on each line, the oldest first. The key is the app's own: it adds and never reads."""
        batch = await take(request, "application/x-ndjson", WORK_S)
        if isinstance(batch, Response):
            return batch
        if not batch.not_yet:
            return JSONResponse(batch.told("line"))
        return _later(503, NOT_FINISHED, "not_finished", 1, batch.told("line") | {"not_yet": batch.not_yet})

    @api.post("/v1/ingest/otlp/v1/traces", response_model=None)
    async def traces(request: Request) -> Response:
        """The same from an app that is traced already: OTLP over HTTP, as JSON."""
        batch = await take(request, "application/json", OTLP_WORK_S)
        if isinstance(batch, Response):
            return batch
        if batch.not_yet:  # what an exporter does with a 503 is what is needed: it sends the same spans again
            return _later(503, NOT_FINISHED, "not_finished", 1)
        said = batch.told("span") | {"skipped": batch.skipped}
        if batch.refused:
            why = "; ".join(sorted({why for _, why in batch.refused}))
            said["partialSuccess"] = {"rejectedSpans": str(len(batch.refused)), "errorMessage": why}
        return JSONResponse(said)


def _later(status: int, message: str, kind: str, after_s: int, said: Mapping[str, Any] | None = None) -> Response:
    body = {"error": {"message": message, "type": kind, "param": None, "code": kind}} | dict(said or {})
    return JSONResponse(body, status, {"Retry-After": str(after_s), "X-Distill-Error": kind})


async def _work(capture: Capture, batch: Batch, until: float) -> None:
    with contextlib.suppress(TimeoutError):  # live calls took all the time there was, or the server is being stopped
        while batch.waiting and batch.failures < GIVE_UP and (left := until - time.monotonic()) > 0:
            await capture.in_between(batch.turn, left)


class Batch:
    """The calls of one request, on their way into the store."""

    def __init__(
        self,
        app: App,
        coder: Coder,
        store: TraceStore,
        run_for: Callable[[CaptureEvent], str | None],
        most_text: int,
        now: float,
    ) -> None:
        self._app, self._coder, self._store, self._run_for = app, coder, store, run_for
        self._most_text, self._now = most_text, now
        self._here: dict[str, str | None] = {}  # with the reason why there is no text
        self.waiting: deque[tuple[int, CaptureEvent]] = deque()
        self.refused: list[tuple[int, str]] = []
        self.kept = self.without_text = self.already_here = self.skipped = 0
        self.not_stored = self.failures = 0  # by the store's fault: all of them, and how many in a row

    @property
    def not_yet(self) -> int:
        return len(self.waiting) + self.not_stored

    def told(self, what: str) -> dict[str, Any]:
        refused = sorted(self.refused)
        return {
            "kept": self.kept,
            "without_text": self.without_text,
            "already_here": self.already_here,
            "refused": [{what: n, "why": why} for n, why in refused[:LISTED]],
            "more_refused": max(0, len(refused) - LISTED),
        }

    # reading

    def read_lines(self, body: bytes) -> None:
        lines = [(n, raw) for n, raw in enumerate(body.split(b"\n"), 1) if raw.strip()]
        if len(lines) > MOST_CALLS:
            raise TooMany
        self._read((n, lambda raw=raw: read_line(raw)) for n, raw in lines)

    def read_spans(self, body: bytes) -> None:
        try:
            found = list(otel.model_calls(_loads(body)))
        except (AttributeError, TypeError) as e:
            raise Refused("This is not an export of spans as OTLP writes it.") from e
        calls = [(n, call) for n, call in enumerate(found, 1) if call is not None]
        self.skipped = len(found) - len(calls)
        if len(calls) > MOST_CALLS:
            raise TooMany
        self._read((n, lambda call=call: _unless_unclear(call)) for n, call in calls)

    def _read(self, lines: Iterable[tuple[int, Callable[[], Mapping[str, Any]]]]) -> None:
        oldest = self._now - self._store.kept_for_days * DAY
        events = []
        for n, line in lines:
            try:
                events.append((n, event(line(), self._app, self._coder, self._most_text, oldest, self._now)))
            except Refused as e:
                self.refused.append((n, str(e)))
        self.waiting.extend(sorted(events, key=lambda x: x[1].at))  # the stitcher follows a run from its beginning
        self._here = self._store.found(self._app.tenant, [e.request_id for _, e in events])

    # storing, in the recorder's place

    def turn(self) -> None:
        end = time.monotonic() + TURN_S
        while self.waiting and self.failures < GIVE_UP and time.monotonic() < end:
            self._store_one(*self.waiting.popleft())

    def _store_one(self, n: int, e: CaptureEvent) -> None:
        try:
            # one that is here already is looked at too: the later calls of its run are found by it
            run = e.run_id or self._run_for(e)
            mends = e.keep is Keep.CONTENT and self._store.keeps_text and self._here.get(e.request_id) == "counts only"
            if e.request_id in self._here and not mends:
                self.already_here += 1
                return
            self._store.write([replace(e, run_id=run)])
            found = self._store.found(e.tenant, [e.request_id])
        except Exception as why:
            self.not_stored += 1
            self.failures += 1
            log.warning("import: a call could not be stored (%s)", type(why).__name__)  # the message could quote it
            return
        self.failures = 0
        if e.request_id not in found:
            self.refused.append((n, "its user, conversation, run or one of its documents was deleted"))
            return
        self._here |= found
        if found[e.request_id] is None:
            self.kept += 1
        else:
            self.without_text += 1


# what a line may say


def _loads(raw: bytes) -> Any:
    """JSON without its loose ends. A name that comes twice could say "private" once and "not private" after it."""

    def once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out = dict(pairs)
        if len(out) != len(pairs):
            raise Refused("the same name twice in one object")
        return out

    def never(constant: str) -> None:
        raise Refused("NaN or Infinity, which JSON does not have")

    try:
        return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=once, parse_constant=never)
    except Refused:
        raise
    except UnicodeDecodeError as e:
        raise Refused("not UTF-8") from e
    except RecursionError as e:
        raise Refused("nested too deep") from e
    except ValueError as e:
        raise Refused("not JSON") from e


def read_line(raw: bytes) -> dict[str, Any]:
    if len(raw) > LINE_BYTES:
        raise Refused(f"longer than {LINE_BYTES:,} bytes")
    line = _loads(raw)
    if not isinstance(line, dict):
        raise Refused("not an object")
    if line.get("private") is not True:  # one that is private is refused as that, whatever else is wrong
        if not line.keys() >= NEEDED:
            raise Refused("without one of: " + ", ".join(sorted(NEEDED)))
        if not line.keys() <= FIELDS:  # a mistyped "private" must not pass for a line that says nothing about it
            raise Refused("with a name that is none of: " + ", ".join(sorted(FIELDS)))
        request, response = line["request"], line["response"]
        if not isinstance(request, dict) or not isinstance(request.get("messages"), list) or not request["messages"]:
            raise Refused("the request is not a chat request: it has no messages")
        failed = line.get("status") not in (None, 200)
        if not isinstance(response, dict) or not (failed or isinstance(response.get("choices"), list)):
            raise Refused("the response is not a chat completion: it has no choices")
    return line


def _unless_unclear(call: dict[str, Any] | otel.Unclear) -> dict[str, Any]:
    if isinstance(call, otel.Unclear):
        raise Refused(str(call))
    return call


def event(line: Mapping[str, Any], app: App, coder: Coder, most_text: int, oldest: float, now: float) -> CaptureEvent:
    """The line as the gateway would have recorded the call. Without `messages` it has no text to keep."""
    if (private := line.get("private")) is not None and private is not False:
        raise Refused("private" if private is True else "`private` must be true or false")
    name, at = _said(line, "id"), _time(line.get("at"))
    if name is None:
        raise Refused("`id` is empty")
    if at > now:
        raise Refused("from the future (a number counts seconds since 1970)")
    if at < oldest:
        raise Refused("older than the keeping time")
    headers = as_headers(line)
    keep = keep_for(app, headers)
    if keep is Keep.OFF:
        raise Refused("this app is set up to keep nothing")
    request, response = line["request"], line["response"]
    asked, answered = _written(request), _written(response)
    text = keep is Keep.CONTENT and "messages" in request and max(len(asked), len(answered)) <= most_text
    run, task, model = _said(line, "run"), _said(line, "task"), request.get("model")
    if run and "\n" in run:  # nobody could open it: a run is read by its id in an address
        raise Refused("`run` holds a line break")
    return CaptureEvent(
        request_id=coder.code("import", app.tenant, f"{app.name}\x1f{name}"),
        tenant=app.tenant,
        app=app.name,
        at=at,
        endpoint="chat/completions",
        model=_said(request, "model") if isinstance(model, str) else None,
        route=ROUTE,
        status=_status(line.get("status")),
        streamed=request.get("stream") is True,
        completed=line.get("completed", True),
        total_ms=_ms(line, "total_ms"),
        upstream_ms=None,
        overhead_ms=0.0,
        first_byte_ms=None,
        first_word_ms=_ms(line, "first_word_ms"),
        keep=Keep.CONTENT if text else Keep.METADATA,
        run_id=run[:128] if run else None,  # as the gateway files them
        task=task[:128] if task else None,
        links=links_for(app, headers, coder),
        request_body=asked if text else None,
        response_body=answered if text else None,
        usage_tail=_usage(response),
    )


def as_headers(line: Mapping[str, Any]) -> dict[str, str]:
    """What the app would have said in the headers of a live call, so that one set of rules and codes holds for both.
    The ids are read the way `/v1/forget` reads them, or it would look for another code."""
    said = {"x-distill-capture": "content"}
    for name in ("user", "conversation"):
        if raw := _said(line, name):
            said[f"x-distill-{name}"] = _id(raw)
    sources = line.get("sources")
    if sources in ("none", ["none"], []):  # said out loud: no document was used
        said["x-distill-sources"] = "none"
    elif isinstance(sources, list) and len(sources) <= MOST_SOURCES:
        # one without an id stays in the list, as in a live call: no deletion could find it, so no text is kept
        said["x-distill-sources"] = ",".join(_id(_said({"sources": s}, "sources") or "") for s in sources)
    elif sources is not None:
        raise Refused(f'`sources` must be a list of at most {MOST_SOURCES} ids, or "none"')
    return said


def _id(raw: str) -> str:
    try:
        return quote(plain_id(raw), safe="")
    except Unclear as e:
        raise Refused(UNREAD) from e


def _said(line: Mapping[str, Any], name: str) -> str | None:
    value = line.get(name)
    if value is None or value == "":
        return None
    if isinstance(value, bool) or not isinstance(value, str | int):
        raise Refused(f"`{name}` must be a text")
    text = str(value)
    try:
        text.encode()
    except UnicodeEncodeError as e:  # half an emoji
        raise Refused(f"`{name}` has a character that can't be stored") from e
    return text


def _time(value: Any) -> float:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(min(value, 1e12))
    try:
        at = datetime.fromisoformat(value)
    except (TypeError, ValueError) as e:
        raise Refused("`at` is not a time") from e
    if at.tzinfo is None:  # a guess could be hours off, and a deletion covers what came before it
        raise Refused("`at` does not say its time zone (2026-12-20T10:00:00Z)")
    return at.timestamp()


def _ms(line: Mapping[str, Any], name: str) -> float | None:
    value = line.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= DAY * 1000:
        raise Refused(f"`{name}` must be a number of milliseconds, at most a day")
    return float(value)


def _status(value: Any) -> int:
    if value is None:
        return 200
    if isinstance(value, bool) or not isinstance(value, int) or not 100 <= value <= 599:
        raise Refused("`status` must be an HTTP status")
    return value


def _written(node: Any) -> bytes:
    try:
        return json.dumps(node, ensure_ascii=False, allow_nan=False).encode()
    except UnicodeEncodeError:  # half an emoji: the scrubber knows what to do with it
        return json.dumps(node).encode()
    except ValueError as e:
        raise Refused("a number that is too large") from e
    except RecursionError as e:
        raise Refused("nested too deep") from e


def _usage(response: Mapping[str, Any]) -> bytes:
    usage = response.get("usage")
    known = usage if isinstance(usage, dict) else {}
    counts = {k: known.get(k) for k in ("prompt_tokens", "completion_tokens")}
    return json.dumps({k: n for k, n in counts.items() if type(n) is int and 0 <= n < 2**31}).encode()


class Stitchers:
    """Live calls and the history of each app have a stitcher of their own. It forgets a run by the time of the calls
    after it, so a call from last month and one from today would end each other's runs."""

    def __init__(self, key: bytes) -> None:
        self._key = key
        self._live = Stitcher(key)
        self._old: OrderedDict[tuple[str, str], tuple[Stitcher, float]] = OrderedDict()

    def run_for(self, e: CaptureEvent) -> str | None:
        if e.route != ROUTE:
            return self._live.run_for(e)
        stitcher, newest = self._old.pop((e.tenant, e.app), (None, e.at))
        if stitcher is None or e.at < newest - GAP_S:  # another file, or the same one from its beginning
            stitcher, newest = Stitcher(self._key), e.at
        self._old[e.tenant, e.app] = stitcher, max(newest, e.at)
        while len(self._old) > REMEMBERED_APPS:
            self._old.popitem(last=False)
        return stitcher.run_for(e)
