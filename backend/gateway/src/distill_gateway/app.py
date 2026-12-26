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
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any

import httpx
from distill_core import clock
from distill_core.codes import Coder
from distill_core.events import CaptureEvent, Keep, Links
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from .answers import as_json, as_stream, counts
from .cache import LONGEST_ANSWER, Cache, Question
from .capture import Capture, Sink, Unclear, keep_for, links_for, plain_id, told
from .config import Settings
from .students import ORIGINAL, Answer, Ask, Plan, Result, Router, Shadows, Student, ask_student, note

log = logging.getLogger(__name__)

ENDPOINTS = ("chat/completions", "responses", "embeddings")
# what the caller needs from the upstream's reply; everything else is about the hop, not the answer
REPLY_HEADERS = ("content-type", "content-encoding", "retry-after", "x-request-id", "x-should-retry")
REPLY_PREFIXES = ("x-ratelimit-", "openai-")
USAGE_TAIL = 8_192
SMALL = 10_000  # bytes: more than any order to the gateway itself needs
# the first word of a streamed answer or tool call. Keep-alive lines, an empty first chunk and thinking come before it
WORD = re.compile(rb'"(?:content|arguments)"\s*:\s*"[^"]')

# a client library leaves as soon as it has read this, often before the provider has closed the stream
WHOLE = re.compile(rb"(?:^|[\r\n])data: ?\[DONE\]\s*$")

Forget = Callable[[str, str, str], int]  # tenant, kind, code -> how many records went
FORGETTABLE = ("user", "conversation", "source")


def error(status: int, message: str, kind: str) -> JSONResponse:
    body = {"error": {"message": message, "type": kind, "param": None, "code": kind}}
    return JSONResponse(body, status, headers={"X-Distill-Error": kind})


def always_original(ask: Ask) -> Plan:
    return ORIGINAL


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
    shadows = Shadows()
    # Deletions queue in a thread of their own. In the shared ones many of them would keep every app from a new
    # connection to its provider, and the store takes one at a time anyway.
    deleting = ThreadPoolExecutor(1, "forget")

    @asynccontextmanager
    async def lifespan(api: FastAPI) -> AsyncIterator[None]:
        timeout = httpx.Timeout(settings.read_timeout_s, connect=settings.connect_timeout_s)
        limits = httpx.Limits(max_connections=1_000, max_keepalive_connections=100)
        api.state.client = client or httpx.AsyncClient(timeout=timeout, limits=limits)
        await capture.start()
        tidying = asyncio.create_task(cache.keep_tidy())
        yield
        tidying.cancel()
        await shadows.stop()
        await capture.stop()  # what is still waiting is written first
        await asyncio.to_thread(deleting.shutdown)
        if on_stop:
            await asyncio.to_thread(on_stop)
        if client is None:
            await api.state.client.aclose()

    api = FastAPI(title="Distill gateway", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    api.state.capture, api.state.cache = capture, cache

    @api.get("/v1/health")
    async def health() -> dict[str, Any]:
        about = {"ok": True, "store": forget is not None, "capture": capture.stats(), "cache": cache.stats()}
        return about | {"shadows_skipped": shadows.skipped}

    @api.post("/v1/forget", response_model=None)
    async def forget_records(request: Request) -> Response:
        """Delete everything kept about a user, conversation or source, and refuse it from now on.

        Says 200 only once it has happened: on anything else the caller must ask again.
        """
        app = settings.app_for(request.headers.get("authorization"))
        if app is None:
            return error(401, "Unknown Distill key.", "invalid_api_key")
        asked = _object(await read_within(request, SMALL) or b"")
        kind, raw = asked.get("kind"), asked.get("id")
        try:
            name = plain_id(raw) if isinstance(raw, str) else ""
        except Unclear:
            return error(400, "The id has percent codes that are not UTF-8. Send it as it is.", "invalid_request")
        if kind not in FORGETTABLE or not name:
            return error(400, f"Send a kind ({', '.join(FORGETTABLE)}) and an id.", "invalid_request")
        try:
            code = coder.code(kind, app.tenant, name)
            cache.forget(app.tenant, kind, code)  # first, as it must happen even when there is no store
            if forget is None:
                return error(503, "This gateway has no store to delete from.", "store_unavailable")
            removed = await asyncio.get_running_loop().run_in_executor(deleting, forget, app.tenant, kind, code)
            cache.forget(app.tenant, kind, code)  # and what arrived while the store was busy: it refuses that too
        except Exception as e:
            log.error("gateway: a deletion failed (%s)", type(e).__name__)
            return error(503, "The deletion did not go through. Send it again.", "store_unavailable")
        return JSONResponse({"removed": removed})

    async def forward(request: Request, endpoint: str) -> Response:
        started, now = time.perf_counter(), clock.now()
        app = settings.app_for(request.headers.get("authorization"))
        if app is None:
            return error(401, "Unknown Distill key.", "invalid_api_key")
        body = await read_within(request, settings.max_body_bytes)
        if body is None:
            return error(413, "The request is too large.", "request_too_large")

        parsed = _object(body)
        named = parsed.get("model")
        model = named if isinstance(named, str) else None
        request_id = uuid.uuid4().hex
        try:
            said = told(request.headers.items())
            keep, links = keep_for(app, said), links_for(app, said, coder)
        except Exception as e:  # nothing is kept, and the caller's own model answers
            log.warning("gateway: preparing capture failed (%s)", type(e).__name__)
            said, keep, links = {"x-distill-route": "original"}, Keep.OFF, Links()
        task, run_id = _short(said.get("x-distill-task")), _short(said.get("x-distill-run"))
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

        http: httpx.AsyncClient = request.app.state.client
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

        failed: Result | None = None  # of a student whose answer was thrown away
        # a streamed answer can't be checked before it is shown, so only the original streams
        if plan.student and not parsed.get("stream"):
            route = f"escalated:{plan.student.name}"
            try:
                answer = await ask_student(http, plan.student, plan, parsed)
                if answer.result.used:
                    note(plan, answer.result)
                    by = f"student:{plan.student.name}"
                    capture.put(tried(answer, by))
                    return Response(answer.reply, 200, {"Content-Type": "application/json", "X-Distill-Route": by})
                failed = answer.result
            except Exception as e:  # fail open, whatever is wrong with this step
                log.error("gateway: asking a student failed (%s)", type(e).__name__)
                failed = Result(plan.student.name, clock.now(), 0.0, readable=False, error=True, shadow=False)

        def judge(status: int, reply_end: bytes) -> None:
            if failed and not failed.excused(status, reply_end):
                note(plan, failed)

        async def copy_to(shadow: Student) -> None:
            answer = await ask_student(http, shadow, plan, parsed, shadow=True)
            note(plan, answer.result)
            capture.put(tried(answer, f"shadow:{shadow.name}", request_id))

        sending = time.perf_counter()
        overhead_ms = (sending - started) * 1000
        try:
            outgoing = http.build_request(request.method, f"{app.base_url}/{endpoint}", content=body, headers=headers)
            upstream = await http.send(outgoing, stream=True)
        except httpx.TimeoutException:
            judge(504, b"")
            return error(504, "The model provider did not answer in time.", "upstream_timeout")
        except httpx.HTTPError:
            judge(502, b"")
            return error(502, "The model provider could not be reached.", "upstream_unreachable")
        upstream_ms = (time.perf_counter() - sending) * 1000
        streamed = "text/event-stream" in upstream.headers.get("content-type", "")

        async def relay() -> AsyncIterator[bytes]:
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
                await upstream.aclose()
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
                    shadows.run(copy_to(plan.shadow))

        back = {k: v for k, v in upstream.headers.items() if _passes(k.lower(), v)}
        back["X-Distill-Route"] = route
        return StreamingResponse(relay(), upstream.status_code, back)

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


async def read_within(request: Request, most: int) -> bytes | None:
    """The body, or None as soon as it is larger than that."""
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > most:
            return None
    return bytes(body)


def _passes(header: str, value: str) -> bool:
    """Whether the caller gets this header. One that can't be sent on is left out: the answer matters more."""
    with contextlib.suppress(UnicodeError):
        value.encode("latin-1")
        return header in REPLY_HEADERS or header.startswith(REPLY_PREFIXES)
    return False


def _short(value: str | None) -> str | None:
    return value[:128] if value else None
