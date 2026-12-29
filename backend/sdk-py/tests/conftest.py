"""Real servers on this machine, and what the SDK says when something goes wrong."""

import contextlib
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import httpx2
import pytest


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
