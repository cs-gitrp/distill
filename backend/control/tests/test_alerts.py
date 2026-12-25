import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from distill_control.alerts import Webhook, words
from distill_control.rollout import Event, Rollout, Seen, Stage


@pytest.fixture
def hook():
    got, answers = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            self.send_response(answers.pop(0) if answers else 200)
            self.end_headers()

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/secret", got, answers
    server.shutdown()


def test_a_rollback_is_told_with_its_reason(hook):
    url, got, _ = hook
    sent = []
    alert = Webhook(url, "documind/rewrite")
    r = Rollout("documind/rewrite", "s", approval="card", tell=lambda e: sent.append(alert(e)))
    r.start(0.0, "card")
    r.saw(Seen(at=1.0, must_pass_broken=True))
    for t in sent:
        t.join(5)
    assert r.stage is Stage.ROLLED_BACK
    assert ()
    assert any("Rolled back documind/rewrite: a must-pass case was broken" in g["text"] for g in got)


def test_it_tries_again_and_never_raises_or_logs_the_address(hook, caplog):
    url, got, answers = hook
    answers += [500, 500]
    event = Event(0.0, Stage.CANARY, 0.05, "step held")
    Webhook(url, "x", pause_s=0.01)(event).join(5)
    assert len(got) == 3 and not caplog.records
    Webhook("http://127.0.0.1:9/secret", "x", pause_s=0.01)(event).join(20)
    assert "could not be sent" in caplog.text and "secret" not in caplog.text


def test_words():
    assert words("a/b", Event(0, Stage.CANARY, 0.05, "approved")) == (
        "a/b: the small model now answers 5% of the calls (approved)."
    )
    assert "live" in words("a/b", Event(0, Stage.PRODUCTION, 1.0, "step held"))
