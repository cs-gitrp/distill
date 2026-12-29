import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

ROOT = Path(__file__).resolve().parents[1]


class Provider(BaseHTTPRequestHandler):
    """Reads the numbers in the text, and is busy the first time that it hears of a hurried customer."""

    asked: ClassVar[list[dict]] = []
    busy = True

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.asked.append(body)
        system, text = (m["content"] for m in body["messages"])
        said = "It has a line too few."
        if system.startswith("Which"):
            said = "Office."
        elif "unreadable" in text:
            said = "no idea"
        elif system.startswith("Take"):
            *lines, total = [float(w) for w in text.split() if w.replace(".", "").isdigit()]
            data = {"seller": text.split()[0], "date": "2026-05-03", "total": total}
            data["lines"] = [{"what": "thing", "amount": a} for a in lines]
            said = f"```json\n{json.dumps(data)}\n```"
        status = 200
        if "hurry" in text and Provider.busy:
            status, Provider.busy = 503, False
        out = json.dumps({"choices": [{"message": {"role": "assistant", "content": said}}]}).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *_: object) -> None:
        pass


@pytest.fixture
def job(tmp_path):
    """Runs the job over some texts, and gives back how it ended and what it wrote."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Provider.asked = []

    def run(*texts: str) -> tuple[int, list[dict]]:
        for n, text in enumerate(texts):
            invoice = {"id": f"INV-{n}", "customer": f"C-{n}", "text": text}
            (tmp_path / f"{n}.json").write_text(json.dumps(invoice), encoding="utf-8")
        env = os.environ | {"LLM_URL": f"http://127.0.0.1:{server.server_port}/v1", "LLM_KEY": "test"}
        out = tmp_path / "out" / "results.json"
        out.parent.mkdir()
        command = [sys.executable, "-m", "invoices", str(tmp_path), "--out", str(out)]
        ended = subprocess.run(command, cwd=ROOT, env=env)  # noqa: S603
        return ended.returncode, json.loads(out.read_text(encoding="utf-8"))

    yield run
    server.shutdown()


def test_what_adds_up_is_ok(job):
    code, (first,) = job("Lumen 100 20.5 120.5")
    assert (code, first["status"], first["category"], first["total"]) == (0, "ok", "office", 120.5)
    assert len(Provider.asked) == 2


def test_what_does_not_add_up_is_for_review(job):
    code, results = job("Lumen 100 20 120", "Papier 30 10 50")
    assert (code, [r["status"] for r in results]) == (0, ["ok", "review"])
    assert results[1]["problem"] == "It has a line too few."
    assert len(Provider.asked) == 5


def test_one_that_cannot_be_read_does_not_stop_the_others(job):
    code, results = job("unreadable", "Lumen 1 2 3", "Lumen in a hurry 1 2 3")
    assert (code, [r["status"] for r in results]) == (1, ["failed", "ok", "ok"])
    assert results[0]["error"] == "read: no total or no lines were found"
