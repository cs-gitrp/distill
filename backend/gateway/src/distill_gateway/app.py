"""The gateway: an OpenAI-compatible pass-through that records what went by.

Request and reply bodies are forwarded as the bytes they arrived as, so what the caller sees is what the upstream sent.
Distill's own steps (routing, capture) are wrapped: if one fails, the request still goes to the model the caller named.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, asynccontextmanager
from functools import partial
from typing import Any

import httpx
from distill_core import clock
from distill_core.codes import Coder
from distill_core.events import CaptureEvent, Keep, Links
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.requests import ClientDisconnect
from starlette.types import Receive, Scope, Send

from .answers import as_json, as_stream, counts
from .cache import LONGEST_ANSWER, Cache, Question
from .capture import LONGEST_ID, Capture, Sink, Unclear, keep_for, links_for, plain_id, run_of, short, told
from .config import Settings
from .connections import Connections, Load, Room
from .students import (
    ORIGINAL,
    Answer,
    Ask,
    Plan,
    Result,
    Router,
    Shadows,
    Student,
    ask_student,
    compare,
    note,
    the_original,
)

log = logging.getLogger(__name__)

ENDPOINTS = ("chat/completions", "responses", "embeddings")
# what the caller needs from the upstream's reply; everything else is about the hop, not the answer
REPLY_HEADERS = ("content-type", "content-encoding", "retry-after", "x-request-id", "x-should-retry")
REPLY_PREFIXES = ("x-ratelimit-", "openai-")
USAGE_TAIL = 8_192
SMALL = 10_000  # bytes: more than any order to the gateway itself needs
WITH_ID = SMALL + 12 * LONGEST_ID  # one that names somebody or something
MODEL = re.compile(rb'"model"\s*:\s*"([^"\\]{1,200})"')
FULL = 503, "Too many of this app's calls are still open. Send it again.", "too_many_open"
LEFT = 499  # what nginx writes when the caller hung up before there was an answer
# the first word of a streamed answer or tool call. Keep-alive lines, an empty first chunk and thinking come before it
WORD = re.compile(rb'"(?:content|arguments)"\s*:\s*"[^"]')

# a client library leaves as soon as it has read this, often before the provider has closed the stream
WHOLE = re.compile(rb"(?:^|[\r\n])data: ?\[DONE\]\s*$")

Held = AsyncExitStack[bool | None]  # what a call holds until its answer is out
Forget = Callable[[str, str, str], int]  # tenant, kind, code -> how many records went
FORGETTABLE = ("user", "conversation", "source", "run")
UNREAD = f"The id is longer than {LONGEST_ID:,} letters, or has percent codes that are not UTF-8. Send it as it is."


def error(status: int, message: str, kind: str) -> JSONResponse:
    body = {"error": {"message": message, "type": kind, "param": None, "code": kind}}
    return JSONResponse(body, status, headers={"X-Distill-Error": kind})


def always_original(ask: Ask) -> Plan:
    return ORIGINAL


class Passing(StreamingResponse):
    """However it ends, also when the caller had gone before the first byte, the relay is closed and what the call held
    is given back."""

    def __init__(self, relay: AsyncGenerator[bytes], status: int, headers: dict[str, str], held: Held):
        super().__init__(relay, status, headers)
        self._relay, self._held = relay, held

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async with self._held:
            try:
                await super().__call__(scope, receive, send)
            finally:
                await self._relay.aclose()


async def unless_gone[T](request: Request, answer: Awaitable[T]) -> T | None:
    """None when the caller hung up first. Nobody will read the answer then, so the provider needn't go on with it, and
    the call doesn't keep its place until it would have come."""
    patience = asyncio.timeout(None)

    async def watch() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass
        patience.reschedule(0)  # now

    try:
        async with patience:
            watching = asyncio.create_task(watch())
            try:
                return await answer
            finally:
                watching.cancel()
    except TimeoutError:
        if patience.expired():
            return None
        raise


def create_app(
    settings: Settings,
    sink: Sink | None = None,
    client: httpx.AsyncClient | None = None,
    router: Router = always_original,
    forget: Forget | None = None,
    on_stop: Callable[[], None] | None = None,
) -> FastAPI:
    capture = Capture(sink, settings.buffer_events, settings.max_capture_memory)
    coder = Coder(settings.code_key)
    cache = Cache(coder, settings.max_captured_bytes)
    shadows, room = Shadows(), Room(settings)
    # Deletions queue in a thread of their own. In the shared ones many of them would keep every app from a new
    # connection to its provider, and the store takes one at a time anyway.
    deleting = ThreadPoolExecutor(1, "forget")

    @asynccontextmanager
    async def lifespan(api: FastAPI) -> AsyncIterator[None]:
        api.state.connections = Connections(settings, client)
        await capture.start()
        tidying = asyncio.create_task(cache.keep_tidy())
        yield
        tidying.cancel()
        await shadows.stop()
        await capture.stop()  # what is still waiting is written first
        await asyncio.to_thread(deleting.shutdown)
        if on_stop:
            await asyncio.to_thread(on_stop)
        await api.state.connections.close()

    # Without redirects: behind a proxy one would send a key and the text of a call back over plain http.
    quiet: dict[str, Any] = dict.fromkeys(("docs_url", "redoc_url", "openapi_url"))
    api = FastAPI(title="Distill gateway", lifespan=lifespan, redirect_slashes=False, **quiet)
    api.state.capture, api.state.cache = capture, cache

    @api.get("/v1/health")
    async def health() -> dict[str, Any]:
        about = {"ok": True, "store": forget is not None, "capture": capture.stats(), "cache": cache.stats()}
        return about | {"shadows_skipped": shadows.skipped, "too_many_open": room.refused}

    @api.post("/v1/forget", response_model=None)
    async def forget_records(request: Request) -> Response:
        """Delete everything kept about a user, conversation, source or run, and refuse it from now on.

        Says 200 only once it has happened: on anything else the caller must ask again.
        """
        app = settings.app_for(request.headers.get("authorization"))
        if app is None:
            return error(401, "Unknown Distill key.", "invalid_api_key")
        asked = _object(await read_within(request, WITH_ID) or b"")
        kind, raw = asked.get("kind"), asked.get("id")
        try:
            # a run is filed by the very letters of its header
            name = (short(raw) if kind == "run" else plain_id(raw)) if isinstance(raw, str) else ""
        except Unclear:
            return error(400, UNREAD, "invalid_request")
        if kind not in FORGETTABLE or not name:
            return error(400, f"Send a kind ({', '.join(FORGETTABLE)}) and an id.", "invalid_request")
        code = name if kind == "run" else coder.code(kind, app.tenant, name)
        return await gone(app.tenant, kind, code, partial(forget, app.tenant, kind, code) if forget else None)

    async def gone(tenant: str, kind: str, code: str, delete: Callable[[], int] | None) -> Response:
        """One deletion, from the cache and from the store."""
        try:
            cache.forget(tenant, kind, code)  # first, as it must happen even when there is no store
            if delete is None:
                return error(503, "This gateway has no store to delete from.", "store_unavailable")
            removed = await asyncio.get_running_loop().run_in_executor(deleting, delete)
            cache.forget(tenant, kind, code)  # and what arrived while the store was busy: it refuses that too
        except Exception as e:
            log.error("gateway: a deletion failed (%s)", type(e).__name__)
            return error(503, "The deletion did not go through. Send it again.", "store_unavailable")
        return JSONResponse({"removed": removed})

    api.state.gone = gone

    async def forward(request: Request, endpoint: str) -> Response:
        async with AsyncExitStack() as held:  # a reply that is still being sent takes it over
            return await passed_on(request, endpoint, held)

    async def passed_on(request: Request, endpoint: str, held: Held) -> Response:
        started, now = time.perf_counter(), clock.now()
        app = settings.app_for(request.headers.get("authorization"))
        if app is None:
            return error(401, "Unknown Distill key.", "invalid_api_key")
        load = Load(room, app)
        held.callback(load.put_down)
        try:
            body = await read_within(request, settings.max_body_bytes, load)
        except TooMuch:
            return error(*FULL)
        except ClientDisconnect:  # in the middle of its own request
            return Response(status_code=LEFT)
        if body is None:
            return error(413, "The request is too large.", "request_too_large")

        parsed = _object(body) if len(body) <= settings.max_read_bytes else _model_in(body)
        named = parsed.get("model")
        model = named if isinstance(named, str) else None
        request_id = uuid.uuid4().hex
        try:
            said = told(request.headers.items())
            keep, links = keep_for(app, said), links_for(app, said, coder)
        except Exception as e:  # nothing is kept, and the caller's own model answers
            log.warning("gateway: preparing capture failed (%s)", type(e).__name__)
            said, keep, links = {"x-distill-route": "original"}, Keep.OFF, Links()
        task, run_id = short(said.get("x-distill-task")), run_of(said)
        content = keep is Keep.CONTENT

        def event(sent: bytes, reply: bytes | None, **how: Any) -> CaptureEvent:
            """What capture hears of a call. `reply` is None when it was too long to be held on to."""
            most = settings.max_captured_stream_bytes if how["streamed"] else settings.max_captured_bytes
            fits = reply is not None and len(sent) <= settings.max_captured_bytes and len(reply) <= most
            common: dict[str, Any] = {
                "request_id": request_id,
                "tenant": app.tenant,
                "app": app.name,
                "at": now,
                "endpoint": endpoint,
                "model": model,
                "host": app.host,
                "keep": keep if fits or not content else Keep.METADATA,
                "run_id": run_id,
                "task": task,
                "links": links,
                "request_body": sent if content and fits else None,
                "response_body": reply if content and fits else None,
            }
            return CaptureEvent(**(common | how))

        asked: Question | None = None
        if endpoint == "chat/completions":
            try:
                asked = cache.ask(app, task, said, keep, links, body, now)
                if asked and (found := cache.find(asked)):
                    given = as_stream(found, asked.counted) if asked.streamed else as_json(found)
                    took = (time.perf_counter() - started) * 1000
                    capture.put(
                        event(
                            body,
                            given,
                            route="cache",
                            status=200,
                            streamed=asked.streamed,
                            completed=True,
                            total_ms=took,
                            upstream_ms=None,
                            overhead_ms=took,
                            first_byte_ms=took,
                            usage_tail=json.dumps({"usage": counts(found)}).encode(),  # saved, not used
                        )
                    )
                    kind = "text/event-stream" if asked.streamed else "application/json"
                    return Response(given, 200, {"Content-Type": kind, "X-Distill-Route": "cache"})
            except Exception as e:  # fail open: a model answers
                log.warning("gateway: the cache failed (%s)", type(e).__name__)
                asked = None

        plan, route = ORIGINAL, "original"
        if endpoint == "chat/completions" and said.get("x-distill-route") != "original":
            try:
                plan = router(Ask(app, task, links.conversation or request_id, parsed))
            except Exception as e:  # fail open: the caller's own model answers
                log.warning("gateway: routing failed (%s)", type(e).__name__)
                asked = None  # nobody knows now what the app can read

        if not plan.student and not plan.shadow:
            parsed = {}  # nobody needs it any more, and a call can stay open for minutes
        connections: Connections = request.app.state.connections
        http = connections.of(app)
        headers = [(b"Authorization", f"Bearer {app.upstream_key}".encode()), (b"Accept-Encoding", b"identity")]
        for name in ("content-type", "accept"):
            if value := request.headers.get(name):
                headers.append((name.encode(), value.encode("latin-1")))  # as it came, whatever letters are in it

        def tried(a: Answer, route: str, shadow_of: str | None = None) -> CaptureEvent:
            took_ms = a.result.seconds * 1000
            return event(
                a.request,
                a.reply,
                # a copy counts from the request it is a copy of (`at`): a deletion after that request covers both
                request_id=uuid.uuid4().hex if shadow_of else request_id,
                route=route,
                status=a.status,
                streamed=False,
                completed=a.result.used,
                total_ms=took_ms,
                upstream_ms=took_ms,
                overhead_ms=0.0,
                first_byte_ms=None,
                usage_tail=a.reply[-USAGE_TAIL:],
                shadow_of=shadow_of,
            )

        async def look_again(given: Answer) -> None:
            other = await ask_student(http, the_original(app, model), plan, parsed, shadow=True)
            capture.put(tried(other, "second:original", request_id))
            compare(plan, given, other.reply if other.result.used else b"")

        failed: Result | None = None  # of a student whose answer was thrown away
        # a streamed answer can't be checked before it is shown, so only the original streams
        if plan.student and not parsed.get("stream"):
            route = f"escalated:{plan.student.name}"
            try:
                answer = await ask_student(connections.of(plan.student), plan.student, plan, parsed)
                if answer.result.used:
                    note(plan, answer.result)
                    by = f"student:{plan.student.name}"
                    capture.put(tried(answer, by))
                    if plan.second:
                        shadows.run(look_again(answer))
                    return Response(answer.reply, 200, {"Content-Type": "application/json", "X-Distill-Route": by})
                failed = answer.result
            except Exception as e:  # fail open, whatever is wrong with this step
                log.error("gateway: asking a student failed (%s)", type(e).__name__)
                failed = Result(plan.student.name, clock.now(), 0.0, readable=False, error=True, shadow=False)

        def judge(status: int, reply_end: bytes) -> None:
            if failed and not failed.excused(status, reply_end):
                note(plan, failed)

        async def copy_to(shadow: Student, given: bytes) -> None:
            answer = await ask_student(connections.of(shadow), shadow, plan, parsed, shadow=True)
            note(plan, answer.result)
            capture.put(tried(answer, f"shadow:{shadow.name}", request_id))
            compare(plan, answer, given)

        if not room.enter(app):  # not the student's fault either, so it isn't judged
            return error(*FULL)
        held.callback(room.leave, app)
        sending = time.perf_counter()
        overhead_ms = (sending - started) * 1000

        def unanswered(status: int) -> None:
            """No byte of an answer came. That a provider was away has to be seen somewhere too."""
            took = (time.perf_counter() - started) * 1000
            how: dict[str, Any] = {"route": route, "status": status, "streamed": False, "completed": False}
            how |= {"total_ms": took, "upstream_ms": took - overhead_ms, "overhead_ms": overhead_ms}
            capture.put(event(body, None, **how, first_byte_ms=None, usage_tail=b""))

        try:
            outgoing = http.build_request(request.method, f"{app.base_url}/{endpoint}", content=body, headers=headers)
            upstream = await unless_gone(request, http.send(outgoing, stream=True))
        except httpx.TimeoutException:
            judge(504, b"")
            unanswered(504)
            return error(504, "The model provider did not answer in time.", "upstream_timeout")
        except httpx.HTTPError:
            judge(502, b"")
            unanswered(502)
            return error(502, "The model provider could not be reached.", "upstream_unreachable")
        if upstream is None:
            unanswered(LEFT)
            return Response(status_code=LEFT)
        held.push_async_callback(upstream.aclose)
        upstream_ms = (time.perf_counter() - sending) * 1000
        streamed = "text/event-stream" in upstream.headers.get("content-type", "")

        async def relay() -> AsyncGenerator[bytes]:
            first: float | None = None
            word: float | None = None
            seen = b""
            whole: bytearray | None = bytearray() if content or asked else None
            most = settings.max_captured_stream_bytes if streamed else settings.max_captured_bytes
            most = max(most if content else 0, LONGEST_ANSWER if asked else 0)
            tail = b""
            completed = False
            try:
                async for chunk in upstream.aiter_raw():
                    if first is None:
                        first = (time.perf_counter() - started) * 1000
                    if streamed and word is None:
                        seen = seen[-32:] + chunk  # a word may be cut in two by the network
                        if WORD.search(seen):
                            word = (time.perf_counter() - started) * 1000
                    if keep is not Keep.OFF or failed:
                        tail = (tail + chunk)[-USAGE_TAIL:]
                        if whole is not None:
                            if len(whole) + len(chunk) <= most and capture.lift(len(chunk)):
                                whole += chunk
                            else:
                                capture.put_down(len(whole))
                                whole = None
                    yield chunk
                completed = True
            finally:
                completed = completed or (streamed and WHOLE.search(tail) is not None)
                judge(upstream.status_code, tail)
                reply = None if whole is None else bytes(whole)
                if reply:
                    capture.put_down(len(reply))
                capture.put(
                    event(
                        body,
                        reply,
                        route=route,
                        status=upstream.status_code,
                        streamed=streamed,
                        completed=completed,
                        total_ms=(time.perf_counter() - started) * 1000,
                        upstream_ms=upstream_ms,
                        overhead_ms=overhead_ms,
                        first_byte_ms=first,
                        first_word_ms=word,
                        usage_tail=tail,
                    )
                )
                if asked and reply and len(reply) <= LONGEST_ANSWER and completed and upstream.status_code == 200:
                    try:
                        cache.keep(asked, reply, streamed, plan.readable)
                    except Exception as e:  # the caller has the answer already
                        log.warning("gateway: the cache could not keep an answer (%s)", type(e).__name__)
                # a pair is only worth making when both halves may be kept
                if plan.shadow and content and completed and upstream.status_code == 200:
                    # a small model never answers in a stream, so a streamed answer says nothing about what it will do
                    given = reply if reply and not streamed and len(reply) <= LONGEST_ANSWER else b""
                    shadows.run(copy_to(plan.shadow, given))

        back = {k: v for k, v in upstream.headers.items() if _passes(k.lower(), v)}
        back["X-Distill-Route"] = route
        return Passing(relay(), upstream.status_code, back, held.pop_all())

    for path in ENDPOINTS:
        api.add_api_route(f"/v1/{path}", _handler(forward, path), methods=["POST"], response_model=None)
    api.add_api_route("/v1/models", _handler(forward, "models"), methods=["GET"], response_model=None)
    return api


def _handler(forward: Callable[[Request, str], Any], path: str) -> Callable[[Request], Any]:
    async def handle(request: Request) -> Response:
        reply: Response = await forward(request, path)
        return reply

    return handle


def _object(body: bytes) -> dict[str, Any]:
    """The request as an object, or empty when it isn't one: refusing it is the provider's job."""
    try:
        parsed = json.loads(body.decode())  # not the bytes: Python would also take UTF-16, which no provider does
    except (ValueError, RecursionError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _model_in(body: bytes) -> dict[str, Any]:
    """The model's name from a body that is too long to be read. Libraries write it at one of the two ends, and inside
    a text it would have backslashes before its quotes."""
    found = MODEL.search(body[:USAGE_TAIL]) or MODEL.search(body[-USAGE_TAIL:])
    return {"model": found[1].decode(errors="replace")} if found else {}


class TooMuch(Exception):
    """The app's open calls already hold all the memory it may have."""


async def read_within(request: Request, most: int, load: Load | None = None) -> bytes | None:
    """The body, or None as soon as it is larger than that."""
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > most:
            return None
        if load and not load.fits(len(body)):
            raise TooMuch
    return bytes(body)


def _passes(header: str, value: str) -> bool:
    """Whether the caller gets this header. One that can't be sent on is left out: the answer matters more."""
    with contextlib.suppress(UnicodeError):
        value.encode("latin-1")
        return header in REPLY_HEADERS or header.startswith(REPLY_PREFIXES)
    return False
