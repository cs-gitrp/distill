"""No answer, no training."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from distill_learning.ask_first import TRIES, AskFirst, NotAllowed

ROWS = {"train": [{"request_id": "r1", "x": 1}, {"request_id": "r2"}], "dev": [{"request_id": "r3"}]}
YES = {"ticket": "t", "leave_out": ["r2"], "learns_from": 2, "people": 2}


def asking(*answers):
    """An `AskFirst` whose server gives these answers in turn, the last one again and again, and what it was sent."""
    sent = []

    def send(url, headers, body):
        sent.append((url, headers["Authorization"], json.loads(body)))
        answer = answers[min(len(sent), len(answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        status, said = answer
        return status, said if isinstance(said, bytes) else json.dumps(said).encode()

    return AskFirst("https://d.example/", "tk", send, pause_s=0), sent


def test_only_the_rows_that_may_be_used_come_back():
    ask, sent = asking((200, YES))
    rows, ticket = ask.begin(ROWS, name="n", task="rewrite")
    assert rows == {"train": [{"request_id": "r1", "x": 1}], "dev": [{"request_id": "r3"}]} and ticket == "t"
    said = {"name": "n", "task": "rewrite", "records": ["r1", "r2", "r3"]}
    assert sent == [("https://d.example/v1/registry", "Bearer tk", said)]


NO = {"error": {"message": "None of these records may be used any more."}}


@pytest.mark.parametrize(
    ("answer", "tries"),
    [
        ((409, NO), 1),
        ((401, {"error": {"message": "x"}}), 1),
        ((503, {"error": {"message": "This server has no store."}}), TRIES),
        ((502, b"<html>"), TRIES),
        ((200, b"[]"), TRIES),
        (ConnectionResetError(), TRIES),
        (TimeoutError(), TRIES),
        ((200, {"ticket": "t"}), 1),
        ((200, YES | {"leave_out": None}), 1),
        ((200, YES | {"leave_out": ["r9"]}), 1),
        ((200, YES | {"learns_from": 3}), 1),
    ],
)
def test_anything_but_a_clear_yes_means_no(answer, tries):
    ask, sent = asking(answer)
    with pytest.raises(NotAllowed):
        ask.begin(ROWS)
    assert len(sent) == tries


def test_a_name_stays_one_piece_of_the_address():
    ask, sent = asking((200, YES))
    ask.ready("a/../b?c#d", "t", "sha256:w", "m")
    assert sent[0][0] == "https://d.example/v1/registry/a%2F..%2Fb%3Fc%23d/ready"


def test_a_server_that_is_back_is_asked_again():
    ask, sent = asking(ConnectionResetError(), (503, NO), (200, YES))
    assert ask.begin(ROWS)[1] == "t" and len(sent) == 3


@pytest.mark.parametrize("url", ["http://d.example", "http://127.0.0.1.d.example", "file:///etc/passwd", "d.example"])
def test_ids_dont_travel_in_the_open(url):
    with pytest.raises(NotAllowed, match="https"):
        AskFirst(url, "k").begin(ROWS)


def test_over_a_real_connection():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            said = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            yes = self.path == "/v1/registry/n/ready" and said["ticket"] == "t"
            self.send_response(200 if yes else 409)
            self.end_headers()
            self.wfile.write(json.dumps({"model": "n"} if yes else NO).encode())

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    ask = AskFirst(f"http://127.0.0.1:{server.server_port}", "k", pause_s=0)
    ask.ready("n", "t", "sha256:w", "rewrite-1")
    with pytest.raises(NotAllowed, match="None of these"):
        ask.ready("n", "other", "sha256:w", "rewrite-1")
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_the_key_goes_to_no_other_address(status):
    """Not even when the server says so: it would travel in the open, and a stranger's answer would count as a yes."""
    asked = []

    class Server(BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"ticket": "x", "leave_out": [], "learns_from": 3}).encode())

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(status)
            self.send_header("Location", f"http://localhost:{self.server.server_port}/elsewhere")
            self.end_headers()

        def log_message(self, *_):
            pass

    s = HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        with pytest.raises(NotAllowed):
            AskFirst(f"http://127.0.0.1:{s.server_port}", "tk", pause_s=0).begin(ROWS)
    finally:
        s.shutdown()
        s.server_close()
    assert asked == []
