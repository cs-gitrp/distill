"""Works out which calls belong to one agent run when the app doesn't say (C3).

- **A conversation that continues.** If the messages start with an earlier call's messages and reply, tool results after
  that mean the same run, and a new user message means a new one.
- **Text that travels.** Agents built as a chain of separate prompts, such as DocuMind's, never repeat their messages,
  but each step carries something from the ones before: a piece of a reply, or the question the run was opened with. The
  run that explains most of the prompt wins, and one that hasn't had this step yet goes first.
- **What proves nothing.** A piece many runs share is a template. Words a reply copied from its own prompt (a quoted
  passage) only count when the whole line is there. A second call with the opening prompt starts a new run, or a
  follow-up question would be glued to the run whose answer it quotes.

Text is only looked at in passing. What is remembered, for `gap_s`, is keyed hashes.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from distill_core.events import CaptureEvent

from distill_learning.exchange import Unreadable, read_reply, read_request

GAP_S = 1800.0
SHINGLE = 3  # words
MOST = 0.8  # of a piece's shingles must be in the prompt
MAX_WORDS = 20_000  # per call
COMMON = 3  # a piece opened or answered in this many runs is a template
REMEMBERED_PIECES = 50_000
REMEMBERED_REQUESTS = 10_000
WORD = re.compile(r"[\w\u0900-\u097f]+")

Hashes = frozenset[int]


@dataclass(frozen=True, slots=True)
class Piece:
    """One line of a prompt or reply, or one text inside a JSON reply."""

    line: int
    words: Hashes  # its shingles, without those a reply copied from its own prompt
    size: int


@dataclass(slots=True)
class Call:
    step: int  # which of the agent's prompts this is: the first words of its first and last message
    prompt: Hashes  # every shingle of the prompt
    lines: Hashes  # every line of it
    whole: int  # the exact prompt, to recognise a retry
    history: list[int]  # hash of the conversation up to each message
    tools_after: int  # how many tool results it ends with
    after: int  # hash of the conversation with the reply
    said: list[Piece]
    asked: list[Piece]


@dataclass(slots=True)
class Run:
    id: str
    opened_by: int
    last_at: float
    histories: set[int] = field(default_factory=set)
    prompts: set[int] = field(default_factory=set)
    steps: set[int] = field(default_factory=set)
    pieces: list[Piece] = field(default_factory=list)


class Stitcher:
    def __init__(self, key: bytes, gap_s: float = GAP_S) -> None:
        self._key = hmac.new(key, b"stitch", hashlib.sha256).digest()
        self._gap = gap_s
        self._runs: dict[tuple[str, ...], list[Run]] = {}
        self._shared: OrderedDict[int, set[str]] = OrderedDict()  # line -> runs it was in

    def run_for(self, e: CaptureEvent) -> str | None:
        """The run this call belongs to: the app's own id, an earlier run's, or a new one. None if it can't be read."""
        if e.run_id:
            return e.run_id
        if e.request_body is None or e.response_body is None:
            return None
        try:
            call = self._read(e.request_body, e.response_body)
        except Unreadable:
            return None
        where = (e.tenant, e.app, e.links.user or "", e.links.conversation or "")
        ended = e.at + e.total_ms / 1000
        for place, open_runs in list(self._runs.items()):  # forget what is over, in every group
            self._runs[place] = [r for r in open_runs if e.at - r.last_at <= self._gap]
            if not self._runs[place]:
                del self._runs[place]
        runs = self._runs.setdefault(where, [])
        run = self._match(call, runs)
        if run is None:
            run = Run(id="s_" + e.request_id, opened_by=call.step, last_at=ended)
            runs.append(run)
            self._add(run, call.asked)
        run.last_at = max(run.last_at, ended)
        run.histories.add(call.after)
        run.prompts.add(call.whole)
        run.steps.add(call.step)
        self._add(run, call.said)
        return run.id

    def _match(self, call: Call, runs: list[Run]) -> Run | None:
        newest_first = sorted(runs, key=lambda r: -r.last_at)
        for run in newest_first:
            if call.whole in run.prompts:  # sent again after an error or a poor answer
                return run
        for at in range(len(call.history) - 1, -1, -1):  # the longest shared conversation first
            for run in newest_first:
                if call.history[at] in run.histories:
                    return run if at == len(call.history) - 1 - call.tools_after else None
        best, found = (False, 0), None
        for run in newest_first:
            if run.opened_by != call.step and (score := self._score(call, run)):
                rank = (call.step not in run.steps, score)
                if rank > best:
                    best, found = rank, run
        return found

    def _score(self, call: Call, run: Run) -> int:
        """How much of this prompt came from the run, in shingles."""
        return sum(p.size for p in run.pieces if self._in(p, call) and len(self._shared.get(p.line, ())) < COMMON)

    @staticmethod
    def _in(p: Piece, call: Call) -> bool:
        return p.line in call.lines or (bool(p.words) and len(p.words & call.prompt) >= MOST * len(p.words))

    def _add(self, run: Run, pieces: Iterable[Piece]) -> None:
        for p in pieces:
            run.pieces.append(p)
            runs = self._shared.setdefault(p.line, set())
            if len(runs) < COMMON:
                runs.add(run.id)
            self._shared.move_to_end(p.line)
        while len(self._shared) > REMEMBERED_PIECES:
            self._shared.popitem(last=False)

    # reading a call

    def _hash(self, text: str) -> int:
        return int.from_bytes(hashlib.blake2b(text.encode("utf-8", "replace"), key=self._key, digest_size=8).digest())

    def _shingles(self, text: str) -> Hashes:
        words = [w.lower() for w in WORD.findall(text)[:MAX_WORDS]]
        return frozenset(self._hash(" ".join(words[i : i + SHINGLE])) for i in range(len(words) - SHINGLE + 1))

    def _pieces(self, text: str, own_prompt: Hashes = frozenset()) -> list[Piece]:
        lines = [line for t in _texts(text) for line in t.splitlines()]
        return [
            Piece(self._line(line), s - own_prompt, len(s)) for line in lines if len(s := self._shingles(line)) >= 1
        ]

    def _line(self, line: str) -> int:
        return self._hash(" ".join(WORD.findall(line)).lower())

    def _read(self, request: bytes, reply: bytes) -> Call:
        messages = read_request(request)["messages"]
        answer = read_reply(reply)["choices"][0]["message"]
        texts = [_text(m) for m in messages]
        chain, history = 0, []
        for m in messages:
            chain = self._hash(f"{chain}|{_same(m)}")
            history.append(chain)
        tools_after = 0
        while tools_after < len(messages) and messages[-1 - tools_after]["role"] == "tool":
            tools_after += 1
        empty: Hashes = frozenset()
        prompt = empty.union(*(self._shingles(t) for t in texts))
        said = [_text(answer), *(c["function"]["arguments"] for c in answer.get("tool_calls", []))]
        return Call(
            step=self._hash("|".join(" ".join(WORD.findall(t)[:6]).lower() for t in (texts[0], texts[-1]))),
            prompt=prompt,
            lines=frozenset(self._line(line) for t in texts for line in t.splitlines()),
            whole=chain,
            history=history,
            tools_after=tools_after,
            after=self._hash(f"{chain}|{_same(answer)}"),
            said=[p for t in said for p in self._pieces(t, prompt)],
            asked=[p for t in texts for p in self._pieces(t)],
        )


def _text(message: dict[str, Any]) -> str:
    content = message.get("content") or ""
    return content if isinstance(content, str) else "\n".join(p["text"] for p in content)


def _same(message: dict[str, Any]) -> str:
    """What stays the same when an app sends a reply back: not ids, spacing or the model's reasoning."""
    calls = []
    for c in message.get("tool_calls") or []:
        try:
            arguments = json.loads(c["function"]["arguments"] or "{}")
        except ValueError:
            arguments = c["function"]["arguments"]
        calls.append([c["function"]["name"], arguments])
    return json.dumps([message["role"], _text(message).strip(), calls], sort_keys=True, ensure_ascii=False)


def _texts(text: str) -> list[str]:
    """The texts inside a JSON reply, or the reply itself."""
    bare = re.sub(r"^```\w*\n|\n```$", "", text.strip())
    if bare[:1] in ("{", "["):
        try:
            return list(_leaves(json.loads(bare)))
        except (ValueError, RecursionError):
            pass
    return [text]


def _leaves(node: Any) -> Iterable[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for v in node.values():
            yield from _leaves(v)
    elif isinstance(node, list):
        for v in node:
            yield from _leaves(v)


class Sink(Protocol):
    def write(self, events: list[CaptureEvent]) -> None: ...


class Stitching:
    """Sits in front of the store, so the scrubber already knows the run and names people the same way throughout."""

    def __init__(self, sink: Sink, run_for: Callable[[CaptureEvent], str | None]) -> None:
        self._sink = sink
        self._run_for = run_for
        self._runs: OrderedDict[str, str] = OrderedDict()  # request -> run, to find a shadow copy's run

    def write(self, events: list[CaptureEvent]) -> None:
        self._sink.write([replace(e, run_id=self._run(e)) for e in events])

    def _run(self, e: CaptureEvent) -> str | None:
        if e.shadow_of:  # it belongs where the request it copies is, and is no step of its own
            return e.run_id or self._runs.get(e.shadow_of)
        run = e.run_id or self._run_for(e)
        if run:
            self._runs[e.request_id] = run
            while len(self._runs) > REMEMBERED_REQUESTS:
                self._runs.popitem(last=False)
        return run
