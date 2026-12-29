"""What the job sends again to time a small model has to be the first tries, whole and in order."""

import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

JOB = (Path(__file__).resolve().parents[2] / "learning" / "kaggle" / "tau2_play.py").read_text(encoding="utf-8")
CELLS = dict(re.findall(r"^# %% file: /tmp/w/(\w+)\.py\n(.*?)(?=^# %%|\Z)", JOB, re.M | re.S))


@pytest.fixture
def server():
    heard, lock, now = [], threading.Lock(), [0, 0]

    class Answer(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            with lock:
                heard.append(body["said"])
                now[0] += 1
                now[1] = max(now)
            threading.Event().wait(0.02)
            with lock:
                now[0] -= 1
            self.send_response(500 if body["said"] == "b1" else 200)
            self.send_header("content-length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    s = ThreadingHTTPServer(("127.0.0.1", 0), Answer)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}", heard, now
    s.shutdown()


def replayed(tmp_path, url, calls, marks, at_once=2):
    for name, rows in (("calls", calls), ("marks", marks)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "replay.py").write_text(CELLS["replay"], encoding="utf-8")
    ask = {n: str(tmp_path / f"{n}.jsonl") for n in ("calls", "marks")}
    ask |= {"url": url, "at_once": at_once, "out": str(tmp_path / "out.json")}
    ran = subprocess.run(
        [sys.executable, str(tmp_path / "replay.py"), json.dumps(ask)], capture_output=True, text=True, check=False
    )
    return ran, tmp_path / "out.json"


def call(run, at, said):
    return {"run_id": run, "at": at, "request_body": json.dumps({"said": said})}


def test_the_first_try_of_every_task_is_sent_again_in_its_order(tmp_path, server):
    url, heard, now = server
    calls = [call("a", 2, "a2"), call("b", 1, "b1"), call("a", 1, "a1"), call("again", 1, "x"), call("b", 5, "b2")]
    marks = [{"run_id": "a", "trial": 0}, {"run_id": "b", "trial": 0}, {"run_id": "again", "trial": 1}]
    ran, out = replayed(tmp_path, url, calls, marks)
    assert ran.returncode == 0, ran.stderr
    assert sorted(heard) == ["a1", "a2", "b1", "b2"] and now[1] == 2
    assert heard.index("a1") < heard.index("a2") and heard.index("b1") < heard.index("b2")
    found = json.loads(out.read_text())
    assert (found["conversations"], found["turns"], found["at_once"]) == (2, 4, 2)
    assert found["seconds"] >= found["turn_p95_s"] >= found["turn_p50_s"] > 0


def test_without_a_server_there_is_no_time(tmp_path):
    ran, out = replayed(tmp_path, "http://127.0.0.1:9", [call("a", 1, "a1")], [{"run_id": "a", "trial": 0}])
    assert ran.returncode and not out.exists()
