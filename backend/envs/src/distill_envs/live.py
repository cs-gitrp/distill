"""Runs a tool's own code in a process of its own (F0): with a time limit, without our environment variables, and with
no way onto the network unless it is asked for.

The target is `"module:name"`. Called with a start value, it gives a `World`: the tools by name and, if they change
something, a function that says how things stand. Every world is a private copy, so a write touches nothing real.

**How far the walls go.** The arguments are a student's, the code is ours or the customer's. So this holds back a tool
that hangs, prints, floods or reaches out by mistake. On Linux the process gets a network of its own with nothing in it
where the kernel allows that; elsewhere Python refuses the connection, which code written to escape could get round.
Code nobody trusts belongs in a virtual machine (TRD §7.10), not in here.
"""

from __future__ import annotations

import importlib
import json
import os
import random
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LARGEST = 1_000_000  # letters in one answer; written as JSON each can take six
KEPT = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "LANG")  # what a Python needs to start; no keys, no tokens
FORBIDDEN = ("socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.bind", "subprocess.Popen", "os.system")


class Unavailable(Exception):
    """The tool gave no answer, and why. It is the environment's failure, not the student's."""


@dataclass(frozen=True, slots=True)
class World:
    """What a target returns. A tool answers with the text its app would show the model; anything else is written as
    JSON. `state` gives a JSON value that is the same whenever things stand the same. Leave out of it what may rightly
    be put in other words, such as the text of a letter: that it was sent, and to whom, is the state. Whatever else a
    tool changes has to show in it, or the rewards take a change too many for none."""

    tools: Mapping[str, Callable[..., Any]]
    state: Callable[[], Any] = field(default=lambda: None)


class Live:
    """One such process, for one caller at a time. It starts with the first call.

    After a call that hung or died the process is gone. A world that only reads starts afresh for the next one. Where
    something had been changed that is lost with it, so every later call is refused.
    """

    def __init__(
        self,
        target: str,
        start: Any = None,
        seconds: float = 10.0,
        starting: float = 60.0,  # loading an index takes longer than asking it
        network: bool = False,
        keeps_state: bool = False,
        folders: Sequence[Path] = (),  # where the target's module is, if it isn't installed
    ) -> None:
        self._first = {"target": target, "start": start, "network": network}
        self._seconds, self._starting, self._keeps_state = seconds, starting, keeps_state
        self._folders = os.pathsep.join(str(f) for f in folders)
        self._process: subprocess.Popen[bytes] | None = None
        self._lost = False
        self._lock = threading.Lock()

    def call(self, name: str, arguments: Mapping[str, Any]) -> str:
        return str(self._ask({"call": name, "arguments": arguments}))

    def state(self) -> Any:
        return self._ask({"state": True})

    def close(self) -> None:
        with self._lock:
            self._stop()

    def _ask(self, question: Mapping[str, Any]) -> Any:
        with self._lock:
            if self._lost:
                raise Unavailable("its world was lost when an earlier call failed")
            if self._process is None:
                self._start()
            return self._exchange(question, self._seconds)

    def _start(self) -> None:
        env = {k: v for k, v in os.environ.items() if k.upper() in KEPT}
        env |= {"PYTHONHASHSEED": "0", "PYTHONUTF8": "1", "PYTHONPATH": self._folders}
        self._process = subprocess.Popen(
            [sys.executable, "-P", "-m", "distill_envs.live"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
        )  # fmt: skip
        self._exchange(self._first, self._starting)

    def _exchange(self, question: Mapping[str, Any], seconds: float) -> Any:
        process = self._process
        assert process is not None and process.stdin is not None and process.stdout is not None  # noqa: S101
        # Killing the process ends a read that waits for it, on every system; a pipe has no time limit of its own
        late = threading.Timer(seconds, process.kill)
        late.start()
        try:
            process.stdin.write(json.dumps(question).encode() + b"\n")
            process.stdin.flush()
            line = process.stdout.readline(LARGEST * 7)
        except OSError:
            line = b""
        finally:
            late.cancel()
        if not line.endswith(b"\n"):
            self._stop()
            self._lost = self._keeps_state
            raise Unavailable("it answered with too much" if line else f"it died or took longer than {seconds:g} s")
        said = json.loads(line)
        if "failed" in said:
            self._stop()
            raise Unavailable(said["failed"])
        return said["answer"]

    def _stop(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process.communicate()
            self._process = None


# the other side, inside the process


def _wall_off() -> None:
    if sys.platform == "linux":
        try:
            os.unshare(os.CLONE_NEWUSER | os.CLONE_NEWNET)
        except OSError:
            pass  # not allowed here; the hook below is what is left

    def refuse(event: str, _: Any) -> None:
        if event in FORBIDDEN:
            raise PermissionError(f"{event}: a tool in here reaches nothing outside")

    sys.addaudithook(refuse)


def _answer(world: World, asked: Mapping[str, Any]) -> Any:
    if "state" in asked:
        return world.state()
    try:
        result = world.tools[asked["call"]](**asked["arguments"])
    except Exception as e:  # what the app's own loop would tell the model
        result = {"error": f"{type(e).__name__}: {e}"}
    return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)


def _serve() -> None:
    questions, answers = sys.stdin.buffer, os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # whatever the tool prints goes nowhere, and not into our answers
    first = json.loads(questions.readline())
    random.seed(0)
    if not first["network"]:
        _wall_off()

    def say(what: Mapping[str, Any]) -> None:
        answers.write(json.dumps(what).encode() + b"\n")
        answers.flush()

    try:
        module, _, name = first["target"].partition(":")
        world = getattr(importlib.import_module(module), name)(first["start"])
    except Exception as e:
        say({"failed": f"it could not be started ({type(e).__name__}: {e})"[:300]})
        return
    say({"answer": None})
    for line in questions:
        answer = _answer(world, json.loads(line))
        too_much = isinstance(answer, str) and len(answer) > LARGEST
        say({"failed": "it answered with too much"} if too_much else {"answer": answer})


if __name__ == "__main__":
    _serve()
