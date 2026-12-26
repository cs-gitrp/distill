"""The real Distill server with made-up records, and a real MCP client that asks about them."""

import json
import re
import socket
import threading
import time
from contextlib import asynccontextmanager, contextmanager

import httpx
import httpx2
import uvicorn
from distill_control.rollout import Rollout
from distill_control.routing import Route, Routes
from distill_control.runs import Prices
from distill_control.server import build as control
from distill_core import clock
from distill_core.events import CaptureEvent, Keep, Links
from distill_core.store import TraceStore
from distill_gateway.config import App, Settings, key_digest
from distill_gateway.students import Student
from distill_learning.scrub import Scrubber
from distill_mcp.api import Distill
from distill_mcp.server import Keys, build
from mcp.client.streamable_http import streamable_http_client

from mcp import Client

URL = "http://distill"
CARD, BOSS = "sha256:the-card", "boss-key"
WEB, TWO = Keys("rk_web", "dk_web"), Keys("rk_two", "dk_two")
APPS = Settings({key_digest(f"dk_{a}"): App("documind", a, "", "k", Keep.CONTENT) for a in ("web", "two")}, b"k" * 32)
READERS = Settings({key_digest(f"rk_{a}"): App("documind", a, "", "") for a in ("web", "two")}, b"")
TOOLS = ("check_health", "list_slices", "get_board", "list_runs", "get_run", "rollback")
MARKED = re.compile(r"----- recorded (\w{8}) -----\n(.*)\n----- end of recorded \1 -----", re.DOTALL)


def call(n, run="run1", said=None, reply="ok", **changes):
    messages = said or [{"role": "user", "content": f"question {n}"}]
    answer = {"choices": [{"message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}]}
    values = {
        "request_id": f"r{n}-{run}", "tenant": "documind", "app": "web", "at": clock.now() - 100 + n,
        "endpoint": "chat/completions", "model": "big", "route": "original", "status": 200, "streamed": False,
        "completed": True, "total_ms": 500.0, "upstream_ms": 400.0, "overhead_ms": 0.1, "first_byte_ms": 1.0,
        "keep": Keep.CONTENT, "run_id": run, "task": "rewrite", "links": Links("u1", "c1", ("d1",)),
        "request_body": json.dumps({"model": "big", "messages": messages}).encode(),
        "response_body": json.dumps(answer).encode(),
        "usage_tail": b'"usage":{"prompt_tokens":1000,"completion_tokens":100}',
    }  # fmt: skip
    return CaptureEvent(**(values | changes))


def no_names(text):
    """In place of the name finder, a large model. Everything else about the scrubber is real."""
    return []


def small_model(app="web", task="rewrite", card=CARD, name="rewrite-abc"):
    rollout = Rollout(f"documind/{app}/{task}", name, card)
    return {("documind", app, task): Route(rollout, Student(name, "http://s/v1", name, "none"), "Rewrite", {})}


def distill_server(folder, *events, routes=None, **more):
    """`build` of the control package: what runs in production, over a store that is already filled."""
    if events:
        store = TraceStore(folder / "t.duckdb", Scrubber(no_names, APPS.code_key))
        store.write(list(events))
        store.close()
    db = str(folder / "t.duckdb")
    prices = Prices({"big": (1.0, 2.0)}, 0.4)
    settings = {"names": no_names, "approver_key": BOSS, "readers": READERS, "prices": prices} | more
    return control(APPS, db, routes=Routes(routes or {}), **settings)


class Wire(httpx.ASGITransport):
    """Straight into the server, noting what was asked of it."""

    def __init__(self, app):
        super().__init__(app)
        self.asked = []

    async def handle_async_request(self, request):
        self.asked.append((request.method, request.url.raw_path.decode(), request.headers.get("authorization")))
        return await super().handle_async_request(request)


@asynccontextmanager
async def chat(app, keys=WEB, url=URL, a_minute=10_000, **more):
    """A real client, in this process. `app` is the Distill server, or a transport that plays one."""
    wire = app if isinstance(app, httpx.AsyncBaseTransport) else Wire(app)
    async with Client(build(Distill(url, wire, **more), keys, a_minute)) as client:
        client.wire = wire
        yield client


@asynccontextmanager
async def over_http(url, headers, **how):
    async with httpx2.AsyncClient(headers=headers) as http:
        async with Client(streamable_http_client(url, http_client=http), **how) as client:
            yield client


@contextmanager
def serve(app):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(5)


async def ask(client, tool, **arguments):
    """What the tool says, whether it worked or not."""
    result = await client.call_tool(tool, arguments)
    (part,) = result.content
    assert result.structured_content is None  # a client may show that to the model instead of the text
    return bool(result.is_error), part.text


def recorded(text):
    """The words before the fence, and what is inside."""
    ((_, inside),) = MARKED.findall(text)
    return text.partition("----- recorded")[0], json.loads(inside)
