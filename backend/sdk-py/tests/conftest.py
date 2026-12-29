"""Real servers on this machine, and what the SDK says when something goes wrong."""

import contextlib
import itertools
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import httpx2
import pytest
import uvicorn
from distill_control.server import build
from distill_core.events import Keep
from distill_core.store import LATER
from distill_gateway.config import App, Settings, key_digest
from distill_sdk import client
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse


@pytest.fixture(autouse=True)
def alone(monkeypatch):
    """That a call belongs to no run is said once in a program. Here it has been said, as most tests are about something
    else."""
    monkeypatch.setattr(client, "_alone", itertools.count(1))


class Server:
    """Remembers what it was asked. `answers` gives the status, the headers and the body of each answer, or None to hang
    up without one."""

    def __init__(self, answers=lambda path, n: (200, {}, b"{}")):
        self.asked, self.answers, self.at_once, self.most_at_once = [], answers, 0, 0
        me, lock = self, threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                with lock:
                    me.asked.append((self.path, dict(self.headers), body))
                    n, me.at_once = len(me.asked), me.at_once + 1
                    me.most_at_once = max(me.most_at_once, me.at_once)
                answer = me.answers(self.path, n)
                with lock:
                    me.at_once -= 1
                if answer is None:
                    self.close_connection = True
                    return
                status, headers, reply = answer
                self.send_response(status)
                for name, value in {"Content-Length": len(reply), **headers}.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(reply)

            do_GET = do_POST

            def log_message(self, *_):
                pass

        ThreadingHTTPServer.request_queue_size = 64
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        self.http.handle_error = lambda *_: None  # somebody hung up
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, args=[0.01], daemon=True).start()

    def until(self, n):
        end = time.monotonic() + 5
        while len(self.asked) < n and time.monotonic() < end:
            time.sleep(0.002)
        return self.asked

    def stop(self):
        self.http.shutdown()
        self.http.server_close()


@pytest.fixture
def serve():
    servers = []

    def start(*answers):
        servers.append(Server(*answers))
        return servers[-1]

    yield start
    for s in servers:
        s.stop()


@pytest.fixture
def server(serve):
    return serve()


@pytest.fixture
def by_hand():
    """A server that does what it likes with the connection, once a request is there."""
    open_ones = []

    def start(then):
        listening = socket.create_server(("127.0.0.1", 0))
        open_ones.append(listening)

        def one(connection):
            with contextlib.suppress(OSError), connection:
                data = b""
                while b"\r\n\r\n" not in data:
                    data += connection.recv(65_536)
                then(connection)

        def listen():
            with contextlib.suppress(OSError):
                while True:
                    threading.Thread(target=one, args=[listening.accept()[0]], daemon=True).start()

        threading.Thread(target=listen, daemon=True).start()
        return f"http://127.0.0.1:{listening.getsockname()[1]}"

    yield start
    for s in open_ones:
        s.close()


@pytest.fixture
def warned(caplog):
    return lambda: [r.getMessage() for r in caplog.records if r.name == "distill_sdk"]


@pytest.fixture
def seen():
    return []


@pytest.fixture(params=[httpx, httpx2])
def lib(request):
    return request.param


@pytest.fixture
def world(seen, lib):
    """Everything on the network: whatever is asked gets an answer."""

    def answer(request):
        seen.append(request)
        return lib.Response(200, json=ANSWER)

    return lib.MockTransport(answer)


ANSWER = {
    "id": "x", "object": "chat.completion", "created": 1, "model": "big",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
}  # fmt: skip


@pytest.fixture
def gateway(tmp_path):
    """The real server with its store, which keeps text, and a made-up model behind it that says what it was told."""
    model, started = FastAPI(), []

    @model.post("/v1/chat/completions")
    async def answer(request: Request):
        said = await request.json()
        text, choice = f"You said: {said['messages'][-1]['content']}", ANSWER["choices"][0]
        if not said.get("stream"):
            return ANSWER | {"choices": [choice | {"message": {"role": "assistant", "content": text}}]}
        deltas = [({"content": f"{word} "}, None) for word in text.split()] + [({}, "stop")]
        chunks = [
            ANSWER | {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": d, "finish_reason": why}]}
            for d, why in deltas
        ]
        lines = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks]
        return StreamingResponse(iter([*lines, "data: [DONE]\n\n"]), media_type="text/event-stream")

    def start(app):
        server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
        started.append((server, threading.Thread(target=server.run, daemon=True)))
        started[-1][1].start()
        while not server.started:
            time.sleep(0.01)
        return f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"

    def ask(path):
        r = httpx.get(f"{url}/v1/runs{path}", headers={"Authorization": "Bearer rk"})
        return r.json() if r.status_code == 200 else {"calls": []}

    def calls(run, n):
        """What is recorded of a run, once so many calls of it are there: how many documents each names, and whether
        its text was kept. Sorted, because quick calls begin in the same tick of the clock."""
        end = time.monotonic() + 10
        while time.monotonic() < end:
            found = ask(f"/{run}")["calls"]
            if len(found) == n and all(c["no_text"] != LATER for c in found):  # the text follows the counts
                break
            time.sleep(0.05)
        return sorted((c["said"]["documents"], c["request"] is not None) for c in found)

    provider = f"{start(model)}/v1"
    apps = Settings({key_digest("dk"): App("t", "a", provider, "up", Keep.CONTENT)}, b"k" * 32)
    readers = Settings({key_digest("rk"): App("t", "a", "", "")}, b"")
    url = start(build(apps, str(tmp_path / "t.duckdb"), lambda text: [], readers=readers))
    yield SimpleNamespace(url=url, provider=provider, calls=calls, runs=lambda: ask("")["runs"])
    for server, thread in reversed(started):
        server.should_exit = True
        thread.join(10)
