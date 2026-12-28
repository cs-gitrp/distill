import asyncio
import json
import socket
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest
import uvicorn
from distill_core.events import Keep
from distill_gateway.app import create_app
from distill_gateway.config import App, Settings, key_digest
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

RECORDED = Path(__file__).resolve().parents[3] / "evals" / "conformance" / "recorded.jsonl"
KEY = "dk_test"
UPSTREAM_KEY = "upstream-secret"


@contextmanager
def serve(app):
    """Run an app on a real socket: conformance is about bytes on the wire."""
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


@pytest.fixture(scope="session")
def recorded():
    return [json.loads(line) for line in RECORDED.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="session")
def upstream():
    """Answers with the provider's own bytes, in the chunks they came in.

    The test names the recording first (`app.state.playing`): some requests, such as broken JSON, are the same for
    every provider while the replies differ.
    """
    app = FastAPI()
    app.state.seen = []

    @app.post("/v1/{path:path}")
    async def reply(request: Request):
        body = await request.body()
        app.state.seen.append((body, dict(request.headers)))
        r = app.state.playing["reply"]

        async def chunks():
            raw, at = r["body"].encode(), 0
            for size in r["chunks"]:
                yield raw[at : at + size]
                at += size
                await asyncio.sleep(0)

        return StreamingResponse(chunks(), r["status"], r["headers"])

    with serve(app) as url:
        app.state.url = f"{url}/v1"
        yield app


class MemorySink:
    def __init__(self):
        self.events = []

    def write(self, events):
        self.events += events  # with their text, so nothing is left for `add_text`


@pytest.fixture
def make_gateway(upstream):
    def make(sink=None, base_url=None, keep=Keep.CONTENT, explicit=True, router=None, forget=None, **settings):
        app = App("documind", "web", base_url or upstream.state.url, UPSTREAM_KEY, keep, explicit)
        s = Settings(apps={key_digest(KEY): app}, code_key=b"k" * 32, **settings)
        return create_app(s, sink, forget=forget, **({"router": router} if router else {}))

    return make
