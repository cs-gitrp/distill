"""The guide for coding agents: its links lead somewhere, its Python is Python, and its two scripts work together."""

import ast
import importlib.util
import json
import re
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from distill_sdk import Distill
from fastapi import FastAPI

SKILL = Path(__file__).resolve().parents[3] / "skills" / "connect-distill"
PAGES = [SKILL / "SKILL.md", *sorted((SKILL / "references").glob("*.md"))]


def load(name):
    spec = importlib.util.spec_from_file_location(name, SKILL / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_an_agent_can_find_it():
    head = SKILL.joinpath("SKILL.md").read_text(encoding="utf-8").split("---\n")[1]
    about = dict(line.split(": ", 1) for line in head.splitlines())
    assert about["name"] == SKILL.name and 50 < len(about["description"]) <= 1024


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_its_links_and_code_hold(page):
    text = page.read_text(encoding="utf-8")
    for link in re.findall(r"\]\((?!https?:)([^)#]+)", text):
        assert (page.parent / link).exists(), link
    for block in re.findall(r"```python\n(.*?)```", text, re.S):
        ast.parse(block)


def test_its_python_page_names_only_what_the_sdk_has():
    distill = Distill("https://x.org", "dk")
    there = {"distill": distill, "run": distill.run("t")}
    named = set(re.findall(r"\b(?<!/)(distill|run)\.(\w+)", (SKILL / "references" / "python.md").read_text("utf-8")))
    assert ("run", "add_sources") in named and ("distill", "aforget") in named
    assert not {f"{who}.{name}" for who, name in named if not hasattr(there[who], name)}


@pytest.fixture
def running(tmp_path):
    """The local server and a stand-in for the provider, each at a port of its own."""
    provider = FastAPI()

    @provider.post("/v1/chat/completions")
    async def answer():
        return {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}

    started = []

    def start(app):
        server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        while not server.started:
            time.sleep(0.01)
        started.append((server, thread))
        return f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"

    api, settings = load("local_server").made(f"{start(provider)}/v1", "k", tmp_path, 0)
    yield settings | {"DISTILL_URL": start(api)}
    for server, thread in started:
        server.should_exit = True
        thread.join(10)


def ask(settings, **headers):
    auth = {"Authorization": f"Bearer {settings['DISTILL_API_KEY']}"}
    said = {"model": "big", "messages": [{"role": "user", "content": "Hello"}]}
    named = {f"X-Distill-{name}": value for name, value in headers.items()}
    httpx.post(f"{settings['DISTILL_URL']}/v1/chat/completions", headers=auth | named, json=said).raise_for_status()


@pytest.fixture
def check(running, monkeypatch, capsys):
    script = load("check")

    def run(*args, **changed):
        for name, value in (running | changed).items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr("sys.argv", ["check.py", *args])
        return script.main(), capsys.readouterr().out

    return run


def test_the_check_shows_what_the_app_said_and_what_it_forgot(running, check):
    assert check()[0] == 0
    failed, out = check("--runs", "5")
    assert failed and "No run is recorded" in out
    ask(running, Run="a", Task="support", User="u-77", Conversation="c-88", Sources="d1,d2", Capture="content")
    ask(running)
    ask(running, Run="b", Task="secret", Capture="off")
    deadline = time.monotonic() + 10
    while "support" not in out or "NO TASK" not in out:
        assert time.monotonic() < deadline, out
        failed, out = check("--runs", "5")
    assert not failed and "says its user and conversation and 2 documents" in out
    assert "came without a run" in out and "secret" not in out and "u-77" not in out


@pytest.mark.parametrize(
    ("changed", "said"),
    [
        ({"DISTILL_URL": ""}, "Set DISTILL_URL first."),
        ({"DISTILL_URL": "distill.example.com"}, "can't be reached"),
        ({"DISTILL_URL": "http://127.0.0.1:9"}, "can't be reached"),
        ({"DISTILL_API_KEY": "wrong"}, "Unknown Distill key."),
        ({"DISTILL_READING_KEY": "wrong"}, "Unknown reading key."),
    ],
)
def test_the_check_says_what_is_wrong(check, changed, said):
    failed, out = check("--runs", "1", **changed)
    assert failed == 1 and f"{said}" in out.splitlines()[-1]


def test_another_server_is_not_taken_for_distill(check, tmp_path):
    other = FastAPI()
    other.get("/v1/health")(lambda: json.loads('{"ok": true}'))
    server = uvicorn.Server(uvicorn.Config(other, port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    failed, out = check(DISTILL_URL=f"http://127.0.0.1:{port}")
    server.should_exit = True
    thread.join(10)
    assert failed and "isn't a Distill server" in out
