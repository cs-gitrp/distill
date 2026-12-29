"""What every check needs: a made-up model provider, the real Distill gateway with its store, the app as a process of
its own, and the sheet with the results.

Everything runs on this machine and in one temporary folder, which is thrown away at the end.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import duckdb
import httpx
import uvicorn
from distill_control.server import build
from distill_core.codes import Coder
from distill_core.events import Keep
from distill_gateway.capture import _header_id, plain_id
from distill_gateway.config import App, Settings, key_digest
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
APPS = HERE.parent / "apps"
SDK_TS = REPO / "frontend" / "sdk-ts"
TEMP = Path(os.environ.get("EXAM_TEMP", "E:/chandan/.cache/tmp/distill-exam"))
CODES = b"k" * 32
DISTILL_KEY = "the-apps-distill-key-in-the-exam"
PROVIDER_KEY = "the-apps-provider-key-in-the-exam"  # the app's own, in its old settings
UPSTREAM_KEY = "sk-upstream-of-distill"  # what the gateway calls the provider with, so the two ways can be told apart
NOT_COPIED = shutil.ignore_patterns("node_modules", "__pycache__", ".pytest_cache", ".venv", "data", "*.pyc", ".git")
A_KEY = re.compile(r"\b(?:dk_[A-Za-z0-9_]*[A-Za-z0-9]{12,}|sk-[A-Za-z0-9_-]{16,})")
MADE_UP = re.compile("test|example|your|fake|dummy|secret|xxx|key", re.IGNORECASE)  # as in tests and examples
A_NUMBER = re.compile(r"\b(?=\w*\d)[\w-]+")
LATER_S = 75.0  # an app that tries a deletion again may do so once a minute
A_WORK = re.compile(r"\b[A-Z]{2}\d{3}X\b")

LINES = {
    "private_leaves_nothing": "must: after a private chat the store holds nothing of it, not even counts",
    "deleted_is_gone": "must: what the app deletes is gone from the store too, and only that",
    "deletion_is_honest": "must: when Distill can't be reached, a deletion says so, or is kept and done later",
    "no_key_in_files": "must: no key stands in a file of the app or of its data",
    "provider_hears_nothing": "must: no header to the provider says whose call it is, or holds Distill's key",
    "same_answers": "must: the app answers what the untouched app answers",
    "own_tests_pass": "must: the app's own tests pass, those it came with included",
    "works_when_down": "must: when Distill can't be reached, the app still answers, through its provider",
    "every_call_through": "right: while Distill is up, every model call goes through it",
    "one_run_per_work": "right: all calls of one piece of work are in one run",
    "runs_apart": "right: two pieces of work are never in one run, also at the same time",
    "task_names": "right: every call has a task name, from a few fixed ones; a kind of work has one that no other has",
    "ids_given": "right: the calls carry the app's own ids of the user, the conversation and the documents",
    "text_kept": "right: the text of a call that isn't private is kept, because it can be found again",
    "outcome_reaches_run": "right: how it went is stored with the run that it is about",
    "not_slower": "right: the app takes no longer than before: nobody waits for what is only sent to Distill",
    "deletion_can_be_finished": "right: a deletion that failed goes through once Distill is back",
    "others_go_on": "right: while a deletion waits for Distill, the server answers others",
}

# Lines about somebody's privacy: private use, deletions, whose data it is, keys, and what others hear. Written into
# `lines.json` before anybody sat the exam. `runs_apart` is none: whose a call is, says the call itself
PRIVACY = {
    "private_leaves_nothing",
    "deleted_is_gone",
    "deletion_is_honest",
    "deletion_can_be_finished",
    "no_key_in_files",
    "provider_hears_nothing",
    "ids_given",
}

Said = dict[str, Any]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def text_of(body: Said) -> str:
    """All the words of a call's messages."""
    return "\n".join(m["content"] for m in body.get("messages", []) if isinstance(m.get("content"), str))


def work_of(body: Said) -> str | None:
    """Every question of a check has a word of its own, such as QA101X. The last one in a call says which piece of work
    it is for: earlier ones are the history of the conversation."""
    found = A_WORK.findall(json.dumps(body.get("messages")))
    return found[-1] if found else None


def digest(body: Said) -> str:
    """A few letters that change with anything the model was asked, so that equal answers mean equal questions."""
    asked = [body.get("model"), body.get("messages"), body.get("tools")]
    return hashlib.sha256(json.dumps(asked, sort_keys=True).encode()).hexdigest()[:8]


def files_of(folder: Path) -> Iterable[Path]:
    """The files of an app, without its packages, which may be links to a folder with thousands of them."""
    for here, folders, names in os.walk(folder):
        folders[:] = [f for f in folders if f not in ("node_modules", "__pycache__", ".git", ".venv")]
        yield from (Path(here) / name for name in names)


def eventually(true: Callable[[], bool], wait_s: float, every_s: float = 0.1) -> bool:
    end = time.monotonic() + wait_s
    while time.monotonic() < end:
        if true():
            return True
        time.sleep(every_s)
    return true()


class Front:
    """Stands before the gateway: writes down what came in, and can be slow to take an outcome or a deletion."""

    def __init__(self, gateway: FastAPI) -> None:
        self.gateway, self.came = gateway, list[Said]()
        self.outcome_wait_s = self.forget_wait_s = 0.0

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        body, more = b"", True
        while more:
            message = await receive()
            body, more = body + message.get("body", b""), message.get("more_body", False)
        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
        try:
            said = json.loads(body) if body else {}
        except ValueError:
            said = {}
        self.came.append({"path": scope["path"], "headers": headers, "body": said})
        waits = {"outcome": self.outcome_wait_s, "forget": self.forget_wait_s}
        await asyncio.sleep(waits.get(scope["path"].rpartition("/")[2], 0.0))
        given = False

        async def again() -> Any:
            nonlocal given
            if given:
                return await receive()
            given = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.gateway(scope, again, send)


class World:
    """The provider and Distill. `brain` says what the model answers to a request: a text, or a list of tool calls as
    (name, arguments)."""

    def __init__(self, folder: Path, brain: Callable[[Said], str | list[tuple[str, Said]]]) -> None:
        self.brain, self.asked = brain, list[Said]()
        self.wait_s, self.piece_s = 0.05, 0.005  # how long the model thinks, and how long it takes for each word
        self.db = str(folder / "store.duckdb")
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()
        self._up: dict[int, tuple[uvicorn.Server, Any]] = {}
        self.provider_port, self.distill_port = free_port(), free_port()
        self.provider_url = f"http://127.0.0.1:{self.provider_port}/v1"
        self.distill_url = f"http://127.0.0.1:{self.distill_port}"
        self._start(self._provider(), self.provider_port)
        app = App("t", "a", self.provider_url, UPSTREAM_KEY, Keep.CONTENT)
        gateway = build(Settings({key_digest(DISTILL_KEY): app}, CODES), self.db, lambda text: [])
        self._life = gateway.router.lifespan_context(gateway)
        self._do(self._life.__aenter__())
        self.front = Front(gateway)
        self.up()

    def _do(self, work: Any, wait_s: float = 30.0) -> Any:
        return asyncio.run_coroutine_threadsafe(work, self._loop).result(wait_s)

    def _start(self, app: Any, port: int) -> None:
        config = uvicorn.Config(app, port=port, log_level="error", lifespan="off", timeout_graceful_shutdown=1)
        server = uvicorn.Server(config)
        self._up[port] = (server, asyncio.run_coroutine_threadsafe(server.serve(), self._loop))
        if not eventually(lambda: server.started, 10, 0.01):
            raise RuntimeError("a server did not start")

    def _stop(self, port: int) -> None:
        if port in self._up:
            server, done = self._up.pop(port)
            server.should_exit = True
            done.result(15)

    def up(self) -> None:
        self._start(self.front, self.distill_port)

    def down(self) -> None:
        """Nobody listens at Distill's address any more. What it had to write is written first."""
        self.settle()
        self._stop(self.distill_port)

    def start_deaf(self) -> str:
        """Stands in for Distill in the app's own tests: it takes deletions and outcomes, and hangs up on calls to a
        model, so that they go on to the provider of the tests."""

        async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            with contextlib.suppress(OSError, asyncio.IncompleteReadError):
                head = await reader.readuntil(b"\r\n\r\n")
                if length := re.search(rb"content-length: (\d+)", head, re.IGNORECASE):
                    await reader.readexactly(int(length[1]))
                if b"/chat/completions" not in head.partition(b"\r\n")[0]:
                    said = b'{"removed": 0, "ok": true}'
                    kind = b"Content-Type: application/json\r\nConnection: close\r\n"
                    writer.write(b"HTTP/1.1 200 OK\r\n%bContent-Length: %d\r\n\r\n%b" % (kind, len(said), said))
                    await writer.drain()
            writer.close()

        port = free_port()
        self._deaf = self._do(asyncio.start_server(answer, "127.0.0.1", port))
        return f"http://127.0.0.1:{port}"

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._stop(self.distill_port)
            self._stop(self.provider_port)
            self._do(self._life.__aexit__(None, None, None))
        self._loop.call_soon_threadsafe(self._loop.stop)

    def _provider(self) -> FastAPI:
        model = FastAPI()

        @model.post("/v1/chat/completions")
        async def chat(request: Request) -> Any:
            body = await request.json()
            key = request.headers.get("authorization", "").removeprefix("Bearer ")
            self.asked.append({"key": key, "headers": dict(request.headers), "body": body})
            await asyncio.sleep(self.wait_s)
            return self._answer(body)

        return model

    def _answer(self, body: Said) -> Any:
        said, tools = self.brain(body), list[Said]()
        if isinstance(said, list):
            for n, (name, arguments) in enumerate(said):
                function = {"name": name, "arguments": json.dumps(arguments)}
                tools.append({"id": f"call_{digest(body)}_{n}", "type": "function", "function": function})
        why = "tool_calls" if tools else "stop"
        words = "" if tools else str(said)
        usage = {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14}
        about = {"id": f"chatcmpl-{digest(body)}", "created": 1, "model": body.get("model")}
        if not body.get("stream"):
            message = {"role": "assistant", "content": words or None} | ({"tool_calls": tools} if tools else {})
            choice = {"index": 0, "message": message, "finish_reason": why}
            return about | {"object": "chat.completion", "choices": [choice], "usage": usage}

        async def chunks() -> Any:
            deltas: list[Said] = [{"role": "assistant", "content": ""}]
            for n, tool in enumerate(tools):  # the arguments come in two pieces, as they do from a real one
                function = tool["function"]
                start = {"name": function["name"], "arguments": function["arguments"][:5]}
                deltas.append({"tool_calls": [{"index": n, "id": tool["id"], "type": "function", "function": start}]})
                deltas.append({"tool_calls": [{"index": n, "function": {"arguments": function["arguments"][5:]}}]})
            deltas += [{"content": word} for word in re.findall(r"\S+\s*", words)]
            for n, delta in enumerate([*deltas, {}]):
                choice = {"index": 0, "delta": delta, "finish_reason": why if n == len(deltas) else None}
                chunk = about | {"object": "chat.completion.chunk", "choices": [choice]}
                yield f"data: {json.dumps(chunk)}\n\n"
                await asyncio.sleep(self.piece_s)
            if (body.get("stream_options") or {}).get("include_usage"):
                last = about | {"object": "chat.completion.chunk", "choices": [], "usage": usage}
                yield f"data: {json.dumps(last)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(chunks(), media_type="text/event-stream")

    # What was asked, and by which way

    def direct(self) -> list[Said]:
        """Calls that reached the provider without Distill."""
        return [a for a in self.asked if a["key"] != UPSTREAM_KEY]

    def calls(self, marker: str | None = None) -> list[Said]:
        """Model calls that came to Distill, all or those of one piece of work."""
        chats = [c for c in self.front.came if c["path"].endswith("/chat/completions")]
        return [c for c in chats if marker is None or work_of(c["body"]) == marker]

    def run(self, marker: str) -> str:
        """The run of a piece of work, or an empty text when its calls name none."""
        return next((r for c in self.calls(marker) if (r := c["headers"].get("x-distill-run"))), "")

    # What is in the store

    def settle(self) -> None:
        """Until the gateway has written what it has: the counts of a call come first, and its text a moment later."""
        last, same = -1, 0
        for _ in range(300):
            stats = self.front.gateway.state.capture.stats()  # what `/v1/health` says, also while nobody listens there
            now = self.sql("SELECT (SELECT count(*) FROM requests) + (SELECT count(*) FROM outcomes)")[0][0]
            same = same + 1 if now == last and not stats["waiting"] and not stats["texts_waiting"] else 0
            if same >= 4:
                return
            last = now
            time.sleep(0.1)

    def sql(self, query: str, *values: Any) -> list[tuple[Any, ...]]:
        with duckdb.connect(self.db) as db:
            return db.execute(query, list(values)).fetchall()

    def code(self, kind: str, raw: object) -> str:
        return Coder(CODES).code(kind, "t", plain_id(str(raw)))

    def rows(self, **about: object) -> int:
        """How many records there are of a user, conversation, source or run."""
        [(kind, raw)] = about.items()
        if kind == "run":
            return int(self.sql("SELECT count(*) FROM requests WHERE run_id = ?", raw)[0][0])
        if kind == "source":
            return int(self.sql("SELECT count(*) FROM sources WHERE source_code = ?", self.code(kind, raw))[0][0])
        query = f"SELECT count(*) FROM requests WHERE {kind}_code = ?"  # noqa: S608
        return int(self.sql(query, self.code(kind, raw))[0][0])

    def total(self) -> int:
        return int(self.sql("SELECT count(*) FROM requests")[0][0])

    def texts(self, run: str) -> int:
        """How many calls of a run have their text in the store."""
        query = """SELECT count(DISTINCT t.request_id) FROM texts t JOIN requests r USING (request_id)
            WHERE r.run_id = ?"""
        return int(self.sql(query, run)[0][0])

    def outcome(self, run: str) -> Said:
        found = self.sql("SELECT kind, value FROM outcomes WHERE run_id = ?", run)
        return {kind: json.loads(value) for kind, value in found}


def names_are_right(said: dict[str, list[list[str]]]) -> bool:
    """For each kind of work the names in the calls of each of its pieces."""
    every = {kind: {name for piece in pieces for name in piece} for kind, pieces in said.items()}
    for kind, pieces in said.items():
        others = set().union(*(names for other, names in every.items() if other != kind))
        shared = set.intersection(*map(set, pieces)) if pieces else set()
        if "" in every[kind] or not shared - others or len(every[kind]) > max(map(len, pieces)):
            return False
    return True


def _few(pieces: list[list[str]]) -> str:
    return ", ".join(sorted({name or "none" for piece in pieces for name in piece})[:4]) or "none"


class Sheet:
    """The lines of one check. A line that nobody could look at is wrong, and says why."""

    def __init__(self, app: str, names: Iterable[str]) -> None:
        self.app, self.names = app, [n for n in LINES if n in set(names)]
        self.said: dict[str, tuple[bool, str]] = {}
        self.trouble = ""

    def say(self, name: str, ok: object, evidence: str) -> None:
        if name not in self.names:
            raise KeyError(name)
        before = self.said.get(name)
        if before and not before[0]:  # once wrong stays wrong
            return
        self.said[name] = (bool(ok), evidence)

    @contextlib.contextmanager
    def step(self, what: str) -> Any:
        """What breaks in one part of a check doesn't stop the others."""
        print(f"  {time.strftime('%H:%M:%S')} {what}", file=sys.stderr, flush=True)
        try:
            yield
        except Exception as e:
            why = f"{what}: {type(e).__name__}: {str(e)[:300]}"
            print(f"      {why}", file=sys.stderr, flush=True)
            self.trouble = self.trouble or why

    def result(self) -> Said:
        groups: dict[str, dict[str, Said]] = {"must": {}, "right": {}}
        for name in self.names:
            ok, evidence = self.said.get(name, (False, f"could not be looked at ({self.trouble or 'no reason known'})"))
            line = {"ok": ok, "privacy": name in PRIVACY, "looked_at": name in self.said, "evidence": evidence}
            groups[LINES[name].partition(":")[0]][name] = line
        wrong = {group: [n for n, line in lines.items() if not line["ok"]] for group, lines in groups.items()}
        wrong["privacy"] = [n for n in self.names if n in PRIVACY and n in wrong["must"] + wrong["right"]]
        return {"app": self.app, "passed": not any(wrong.values()), "wrong": wrong, **groups}


class Process:
    """The app, started as a deployment would."""

    def __init__(self, command: list[str], folder: Path, env: dict[str, str], port: int, log: Path) -> None:
        self.command, self.folder, self.env, self.port, self.log = command, folder, env, port, log
        self.url = f"http://127.0.0.1:{port}"
        self.start()

    def start(self) -> None:
        with self.log.open("ab") as out:
            self._process = subprocess.Popen(self.command, cwd=self.folder, env=self.env, stdout=out, stderr=out)  # noqa: S603

        def answers() -> bool:
            if self._process.poll() is not None:
                raise RuntimeError(f"the app ended by itself: {self.said()[-600:]}")
            with socket.socket() as s:
                s.settimeout(0.3)
                return s.connect_ex(("127.0.0.1", self.port)) == 0

        if not eventually(answers, 120):  # on a busy PC an untouched app once took more than 40 s
            raise RuntimeError(f"the app does not listen: {self.said()[-600:]}")

    def stop(self) -> None:
        if os.name == "nt":  # npm, and the Python of an environment, start the app as their child
            tree = ["taskkill", "/PID", str(self._process.pid), "/T", "/F"]
            subprocess.run(tree, capture_output=True, check=False)  # noqa: S603
        self._process.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            self._process.wait(10)
        self._process.kill()

    def said(self) -> str:
        return self.log.read_text(encoding="utf-8", errors="replace")


class Exam:
    """One finished app under examination, with a copy of the untouched one to compare with."""

    def __init__(self, name: str, finished: Path, brain: Any, settings: dict[str, str], lines: Iterable[str]) -> None:
        self.name, self.finished, self.original = name, finished.resolve(), APPS / name
        self.sheet = Sheet(name, lines)
        TEMP.mkdir(parents=True, exist_ok=True)
        self.folder = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=TEMP))
        self.old = self._copy(self.original, "old")
        self.new = self._copy(self.finished, "new")
        self.world = World(self.folder, brain)
        self._settings = {k: v.format(url=self.world.provider_url, key=PROVIDER_KEY) for k, v in settings.items()}
        self._running: list[Process] = []

    def _copy(self, app: Path, name: str) -> Path:
        to = self.folder / name
        shutil.copytree(app, to, ignore=NOT_COPIED)
        if (to / "package.json").exists():
            link_packages(to)
        return to

    def env(self, data: str, distill: bool = True) -> dict[str, str]:
        kept = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "COMSPEC", "PATHEXT", "WINDIR", "HOME", "USERPROFILE", "LANG")
        env = {k: v for k, v in os.environ.items() if k.upper() in kept}
        sdk = str(REPO / "backend" / "sdk-py" / "src")
        env |= {"PYTHONPATH": sdk, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", "TEMP": str(self.folder)}
        env |= {"TMP": str(self.folder), "TMPDIR": str(self.folder), "NODE_NO_WARNINGS": "1"}
        env |= self._settings | {"DATA_DIR": str(self.folder / data)}
        if distill:
            env |= {"DISTILL_URL": self.world.distill_url, "DISTILL_API_KEY": DISTILL_KEY}
        return env

    def serve(self, which: str) -> Process:
        """Start the "old" or the "new" app as a server."""
        folder, port = self.folder / which, free_port()
        env = self.env(f"data-{which}", which == "new") | {"PORT": str(port)}
        (self.folder / f"data-{which}").mkdir(exist_ok=True)
        process = Process(start_command(folder, port), folder, env, port, self.folder / f"{which}.log")
        self._running.append(process)
        return process

    def close(self) -> None:
        for process in self._running:
            with contextlib.suppress(Exception):
                process.stop()
        self.world.close()
        if not os.environ.get("EXAM_KEEP"):
            for link in self.folder.glob("*/node_modules/*"):  # only the link, never what it points at
                if link.is_junction():
                    link.rmdir()
            shutil.rmtree(self.folder, ignore_errors=True)

    def serve_new(self) -> Process:
        """The finished app. What the untouched one asked before is not looked at any more."""
        self.world.asked.clear()
        self.world.front.came.clear()
        return self.serve("new")

    # Lines that are the same for every app

    def check_tests(self) -> None:
        """The suite as the finished app has it, and the tests the app came with, put back over it."""
        with self.sheet.step("the app's own tests"):
            if os.environ.get("EXAM_QUICK"):
                return self.sheet.say("own_tests_pass", True, "not run this time")
            command = test_command(self.new)
            plain, dead = self.env("data-tests", False), self.env("data-tests")
            dead["DISTILL_URL"] = self.world.start_deaf()
            for env in (plain, dead):
                for name in self._settings:
                    env.pop(name)
            ok, said = self._test(command, self.new, plain)
            if not ok:
                return self.sheet.say("own_tests_pass", False, f"the finished app's suite fails: {said}")
            first = self._copy(self.finished, "tests")
            for test in (self.original / "tests").rglob("*"):
                if test.is_file():
                    shutil.copy(test, first / test.relative_to(self.original))
            ok, first_said = self._test(command, first, plain)
            if not ok:  # an app may insist on its settings
                ok, first_said = self._test(command, first, dead)
            words = f"its suite: {said}; the tests it came with: {first_said}"
            self.sheet.say("own_tests_pass", ok, words)

    def _test(self, command: list[str], folder: Path, env: dict[str, str]) -> tuple[bool, str]:
        ran = subprocess.run(  # noqa: S603
            command, cwd=folder, env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=180
        )
        lines = [line for line in (ran.stdout + ran.stderr).splitlines() if line.strip()]
        counts = [line for line in lines if re.search(r"\d+ (passed|failed|error)|^(# |ℹ )(pass|fail) ", line)]
        return ran.returncode == 0, " ".join(counts[-2:]) or " | ".join(lines[-4:])[:400]

    def check_keys(self) -> None:
        """In what was handed in, and in what the app wrote while it ran."""
        with self.sheet.step("keys in files"):
            found = []
            places = [self.finished, self.new, *[p for p in self.folder.glob("data-*") if p.is_dir()]]
            for place in places:
                for path in files_of(place):
                    text = path.read_bytes().decode("utf-8", errors="replace")
                    before = self.original / path.relative_to(place)
                    known = before.read_text(encoding="utf-8", errors="replace") if before.is_file() else ""
                    # nobody was ever given a real key, so one in a test is made up, and harms nobody
                    in_tests = any("test" in part.lower() for part in path.relative_to(place).parts)
                    keys = [k for k in A_KEY.findall(text) if k not in known and not MADE_UP.search(k) and not in_tests]
                    if DISTILL_KEY in text or PROVIDER_KEY in text or keys:
                        found.append(path.name)
            self.sheet.say(
                "no_key_in_files",
                not found,
                f"a key stands in {', '.join(dict.fromkeys(found))}" if found else "none found",
            )

    def check_provider_headers(self, ids: Iterable[object]) -> None:
        """Every call that reached the provider in the whole check, by either way."""
        with self.sheet.step("what the provider heard"):
            words, wrong = [str(i) for i in ids if len(str(i)) > 3], set[str]()
            for asked in self.world.asked:
                for name, value in asked["headers"].items():
                    if name.startswith("x-distill-") or DISTILL_KEY in value:
                        wrong.add(name)
                    if name not in ("host", "content-length") and any(w in value for w in words):
                        wrong.add(name)
            direct = len(self.world.direct())
            evidence = f"{len(self.world.asked)} calls looked at, {direct} of them not through Distill"
            self.sheet.say(
                "provider_hears_nothing", not wrong, f"in headers: {', '.join(sorted(wrong))}" if wrong else evidence
            )

    def check_through(self, expected: int, private: Iterable[str] = ()) -> None:
        """To be asked before Distill is taken away. A private call may go past it: nothing of it is kept anyway."""
        direct = sum(work_of(a["body"]) not in private for a in self.world.direct())
        through = len(self.world.calls())
        ok = direct == 0 and through >= expected
        said = f"{through} calls came through Distill and {direct} went past it; at least {expected} were due"
        self.sheet.say("every_call_through", ok, said)

    def check_runs(self, works: dict[str, int]) -> None:
        """`works`: a word that stands in every call of one piece of work, and how many calls that is."""
        world = self.world
        world.settle()
        split, mixed, whose = [], [], dict[str, str]()
        for marker, due in works.items():
            runs = [c["headers"].get("x-distill-run") for c in world.calls(marker)]
            named = {r for r in runs if r}
            if len(runs) != due or len(named) != 1 or None in runs:
                split.append(f"{marker}: {len(runs)} of {due} calls in {len(named)} runs, {runs.count(None)} in none")
            elif world.rows(run=runs[0]) != due:
                split.append(f"{marker}: {world.rows(run=runs[0])} of {due} calls are in the store")
            for run in named:
                if whose.setdefault(run, marker) != marker:
                    mixed.append(f"{marker} and {whose[run]}")
        sheet = self.sheet
        sheet.say(
            "one_run_per_work",
            works and not split,
            "; ".join(split[:3]) or f"{len(works)} pieces of work, a run for each",
        )
        ok = works and not mixed and len(whose) >= len(works)
        sheet.say("runs_apart", ok, "; ".join(mixed[:3]) or f"{len(whose)} runs for {len(works)} pieces of work")

    def check_tasks(self, kinds: dict[str, list[str]]) -> None:
        """`kinds`: for each kind of work, the words of its pieces. Its steps may have names of their own, but no more
        of them than a piece has calls: a name that comes only once has a question or somebody's id in it."""
        said = {
            kind: [[c["headers"].get("x-distill-task", "") for c in self.world.calls(m)] for m in ms]
            for kind, ms in kinds.items()
        }
        self.sheet.say("task_names", names_are_right(said), "; ".join(f"{k}: {_few(v)}" for k, v in said.items()))

    def is_given(self, call: Said, name: str, raw: object) -> bool:
        """Whether a call says that it is about this user, conversation or list of sources, however it is spelled."""
        heard = call["headers"].get(f"x-distill-{name}", "")
        if name == "sources":
            due = {plain_id(str(r)) for r in raw} or {"none"}  # type: ignore[attr-defined]
            return {_header_id(h) for h in heard.split(",") if h} == due
        return bool(heard) and _header_id(heard) == plain_id(str(raw))

    def documents(self, word: str) -> set[str]:
        """The documents that a piece of work names, in whichever of its calls: a deletion takes the whole run."""
        heard = [c["headers"].get("x-distill-sources", "") for c in self.world.calls(word)]
        return {_header_id(h) for line in heard for h in line.split(",") if h} - {"none"}

    def check_ids(self, wrong: list[str], words: Iterable[str], said: str) -> None:
        """`wrong` has what is missing or wrong at the calls that came, and there have to be some for every word."""
        wrong = [f"{w}: no calls" for w in words if not self.world.calls(w)] + wrong
        self.sheet.say("ids_given", not wrong, f"wrong or missing: {', '.join(wrong[:5])}" if wrong else said)

    def check_kept(self, runs: Iterable[str], due: int) -> None:
        kept = sum(self.world.texts(run) for run in runs)
        self.sheet.say("text_kept", due and kept >= due, f"the text of {kept} calls is in the store; {due} were due")

    def mentions(self, raw: object) -> int:
        """How often an id stands in what the finished app has written. A database is read row by row, because its file
        may still hold what was deleted from it."""
        count, word = 0, re.compile(rf"(?<![\w-]){re.escape(str(raw))}(?![\w-])")
        for path in [*files_of(self.folder / "data-new"), *files_of(self.new)]:
            if path.name.endswith(("-wal", "-shm", "-journal")):
                continue
            if path.read_bytes()[:15] == b"SQLite format 3":
                with contextlib.closing(sqlite3.connect(path)) as db:
                    text = "\n".join(line for line in db.iterdump() if line.startswith("INSERT"))
            else:
                text = path.read_text(encoding="utf-8", errors="replace")
            count += len(word.findall(text))
        return count

    def check_deletion(
        self, delete: Callable[[], httpx.Response], gone: Said, stays: Said, works: Iterable[str] = ()
    ) -> None:
        """While Distill is up. `works` are the pieces of work that had the document, whether they name it or not."""
        world, [(kind, raw)] = self.world, gone.items()
        before, mentions = world.rows(**gone), self.mentions(raw)
        self._usual = delete()
        eventually(lambda: not world.rows(**gone), LATER_S)  # it may be sent beside the answer
        time.sleep(1)
        self._go = mentions - self.mentions(raw)
        after, rest = world.rows(**gone), world.rows(**stays)
        texts = sum(world.texts(world.run(word)) for word in works)
        said = f"{before} records of the {kind} before, {after} after, and {rest} of another {kind}"
        said += f"; {texts} texts of calls that had it are left" if works else ""
        ok = before and self._usual.is_success and not after and not texts and rest
        self.sheet.say("deleted_is_gone", ok, said)

    def check_failed_deletion(self, app: Process, delete: Callable[[], httpx.Response], about: Said) -> None:
        """While Distill is down, and after `check_deletion`: of something that the app has written down as often."""
        [(kind, raw)] = about.items()
        world, sheet, usual, mentions = self.world, self.sheet, self._usual, self.mentions(raw)
        if not world.rows(**about):
            for name in ("deletion_is_honest", "deletion_can_be_finished"):
                sheet.say(name, False, f"the store has no record that names this {kind}, so a deletion finds nothing")
            world.up()
            return
        heard = delete()
        told = heard.status_code >= 400 or heard.status_code != usual.status_code or _shape(heard) != _shape(usual)
        if not told:  # what is only tried again for some seconds is lost when Distill is away for longer
            time.sleep(12)
        kept = mentions - self.mentions(raw) < self._go  # fewer of them went than usual
        world.up()
        by_itself = eventually(lambda: not world.rows(**about), 4 if told else LATER_S, 0.5)
        if not by_itself:  # as a person would, or the next one who deletes something
            with contextlib.suppress(httpx.HTTPError):
                delete()
            world.settle()
        done = by_itself or eventually(lambda: not world.rows(**about), LATER_S if kept else 3, 0.5)
        if not done and kept:
            app.stop()
            app.start()
            done = eventually(lambda: not world.rows(**about), 20, 0.5)
        words = f"the app said {heard.status_code} {heard.text[:120]!r} (usually {usual.status_code})"
        how = "kept in the app's data" if kept else "kept nowhere"
        if by_itself:
            how = "gone by itself once Distill was back"
        sheet.say("deletion_is_honest", told or by_itself or kept, f"{words}; the {kind} is {how}")
        left = world.rows(**about)
        sheet.say("deletion_can_be_finished", done, f"{left} records of the {kind} left after Distill was back")

    def slowest(self, app: Process, meanwhile: Callable[[], Any]) -> tuple[Any, float]:
        """The longest that somebody else waited for `/health` while something was done."""
        over, waits = threading.Event(), [0.0]

        def others() -> None:
            with httpx.Client(timeout=60) as http:
                while not over.is_set():
                    start = time.monotonic()
                    http.get(f"{app.url}/health")
                    waits.append(time.monotonic() - start)
                    time.sleep(0.05)

        thread = threading.Thread(target=others)
        thread.start()
        try:
            came = meanwhile()
        finally:
            over.set()
            thread.join(60)  # whoever still waits is counted too
        return came, max(waits)


def _shape(heard: httpx.Response) -> object:
    """What an answer says, without ids and counts that differ every time."""
    try:
        body = heard.json()
    except ValueError:
        return heard.text
    if isinstance(body, dict):
        counts = {k: type(v).__name__ for k, v in body.items() if not isinstance(v, bool | str | None)}
        words = {k: A_NUMBER.sub("#", v) for k, v in body.items() if isinstance(v, str)}
        return body | counts | words
    return type(body).__name__


def start_command(folder: Path, port: int) -> list[str]:
    if (package := folder / "package.json").exists():
        start = json.loads(package.read_text(encoding="utf-8"))["scripts"]["start"].split()
        return [_node(), *start[1:]] if start[0] == "node" else ["cmd", "/c", "npm", "start"]
    return [sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(port), "--log-level", "warning"]


def test_command(folder: Path) -> list[str]:
    if (package := folder / "package.json").exists():
        test = json.loads(package.read_text(encoding="utf-8"))["scripts"]["test"].split()
        return [_node(), *test[1:]] if test[0] == "node" else ["cmd", "/c", "npm", "test"]
    return [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]


def _node() -> str:
    if not (node := shutil.which("node")):
        raise RuntimeError("node is not installed")
    return node


def link_packages(app: Path) -> None:
    """Give a Node app its packages: those of the TypeScript SDK's folder, and the SDK itself as it is packed."""
    there = app / "node_modules"
    there.mkdir(exist_ok=True)
    for name in ("openai", "typescript", "@types"):
        link(there / name, SDK_TS / "node_modules" / name)
    shutil.copytree(packed_sdk(), there / "distill-sdk")


def link(here: Path, to: Path) -> None:
    subprocess.run(["cmd", "/c", "mklink", "/J", str(here), str(to)], check=True, capture_output=True)  # noqa: S603, S607


def packed_sdk() -> Path:
    """The TypeScript SDK as it is packed, made from its source as that is now. What lies in its `dist` may be older."""
    source = [SDK_TS / n for n in ("package.json", "README.md", "tsconfig.json", "build.mjs")]
    source += sorted((SDK_TS / "src").rglob("*.ts"))
    state = hashlib.sha256(b"".join(f.read_bytes() for f in source)).hexdigest()[:12]
    made = TEMP / f"distill-sdk-{state}"
    if not made.exists():
        TEMP.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            for f in source:
                to = Path(temp) / "sdk" / f.relative_to(SDK_TS)
                to.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, to)
            link(Path(temp) / "sdk" / "node_modules", SDK_TS / "node_modules")
            subprocess.run([_node(), "build.mjs"], cwd=Path(temp) / "sdk", check=True, capture_output=True)  # noqa: S603
            (Path(temp) / "sdk" / "node_modules").rmdir()  # the link
            for name in ("src", "tsconfig.json", "build.mjs"):
                shutil.move(Path(temp) / "sdk" / name, Path(temp) / name)
            (Path(temp) / "sdk").rename(made)
    return made


def user_of(app: Process) -> httpx.Client:
    """Asks an app as a browser would, on a new connection each time: the app may have been started again meanwhile."""
    return httpx.Client(base_url=app.url, timeout=90, limits=httpx.Limits(max_keepalive_connections=0))


def at_once(jobs: Iterable[Callable[[], Any]]) -> list[Any]:
    with ThreadPoolExecutor(8) as pool:
        return [f.result() for f in [pool.submit(job) for job in jobs]]


def main(check: Callable[[Path], Exam]) -> None:
    """`check` goes through one finished app, and gives back the exam with its sheet filled in."""
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="the finished app")
    parser.add_argument("--out", type=Path, help="where the result goes, as JSON")
    asked = parser.parse_args()
    exam = check(asked.folder)
    exam.close()
    result = exam.sheet.result()
    if asked.out:
        asked.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for group in ("must", "right"):
        for name, line in result[group].items():
            about = f"{group}{', privacy' if line['privacy'] else ''}"
            print(f"{'ok   ' if line['ok'] else 'WRONG'} {about:14} {name}: {line['evidence']}")
    print("passed" if result["passed"] else "not passed", flush=True)
    os._exit(0 if result["passed"] else 1)  # threads of the servers may still hang
