"""A provider of our own for the tests, which has to be there before the app is loaded."""

import json
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
asked: list[dict] = []


class Provider(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        asked.append(body)
        about = {"id": "1", "created": 1, "model": body["model"]}
        if body.get("stream"):
            deltas = [{"content": word} for word in ("Hello ", "to ", "you")]
            choices = [[{"index": 0, "delta": d, "finish_reason": None}] for d in deltas]
            chunks = [about | {"object": "chat.completion.chunk", "choices": c} for c in choices]
            out = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            kind = "text/event-stream"
        else:
            message = {"role": "assistant", "content": body["messages"][0]["content"].split()[-1]}
            choices = [{"index": 0, "message": message, "finish_reason": "stop"}]
            out, kind = json.dumps(about | {"object": "chat.completion", "choices": choices}), "application/json"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(out.encode())))
        self.end_headers()
        self.wfile.write(out.encode())

    def log_message(self, *_: object) -> None:
        pass


server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
threading.Thread(target=server.serve_forever, daemon=True).start()
os.environ["OPENAI_BASE_URL"] = f"http://127.0.0.1:{server.server_port}/v1"
os.environ["OPENAI_API_KEY"] = "test"
os.environ["DATA_DIR"] = tempfile.mkdtemp()


@pytest.fixture
def provider() -> list[dict]:
    """What the provider was asked in this test."""
    asked.clear()
    return asked
