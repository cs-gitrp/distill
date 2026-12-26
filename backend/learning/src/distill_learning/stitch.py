"""Works out which calls belong to one agent run when the app doesn't say (C3).

- **A conversation that continues.** If the messages start with an earlier call's messages and reply, tool results after
  that mean the same run, and a new user message means a new one.
- **Text that travels.** Agents built as a chain of separate prompts, such as DocuMind's, never repeat their messages,
  but each step carries something from the ones before. Two things are proof: a sentence an earlier reply made up, and
  nearly everything variable the run was opened with (the question). Among runs with proof, one that hasn't had this
  step yet goes first.
- **What proves nothing.** The app's own wording (lines that most openings of that step share), a sentence many runs
  got as a reply, and passages of a document: two people asking about one document get the same ones. That is why the
  opening has to come back nearly whole, not in part.
- **Quoted conversations.** An earlier exchange given as background ("user: ... assistant: ...", or older messages) is
  the past. It proves nothing, and a run whose reply is in it is over.

Text is only looked at in passing. What is remembered is keyed hashes: a run's until `gap_s` after its last call, the
wording of the app's prompts and the sentences many runs share up to a fixed number, the longest unused going first.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from distill_core.events import CaptureEvent

from distill_learning.exchange import Unreadable, read_reply, read_request

GAP_S = 1800.0
SHINGLE = 3  # words
MOST = 0.8  # of a piece's shingles must be in the prompt
MAX_WORDS = 20_000  # per call
COMMON = 3  # a sentence this many runs got as a reply says nothing; a step opened this often has a known template
NOVEL = 3  # new shingles a sentence needs to be recognised by its words
LEARN = 30  # openings of a step that are looked at to tell its template
REMEMBERED_PIECES = 50_000
REMEMBERED_STEPS = 1_000  # in a chat app nearly every conversation looks like a step of its own
REMEMBERED_REQUESTS = 10_000
WORD = re.compile(r"[\w\u0900-\u097f]+")
CITATION = re.compile(r"\[\d+\]")
LABEL = re.compile(r"^[\W_]*(?:\w+[ _]){0,2}\w+:\s+")  # "Question: ", "Latest message: "
SPEAKER = re.compile(r"^\W*(user|human|customer|person|assistant|ai|bot|agent)\W*:", re.I)
SENTENCE = re.compile(r"(?<=[.!?\u0964])\s+")

Hashes = frozenset[int]


@dataclass(frozen=True, slots=True)
class Piece:
    """One line of a prompt, or one sentence of a reply."""

    line: int
    words: Hashes  # its shingles, without those a reply copied from its own prompt
    size: int


@dataclass(slots=True)
class Call:
    step: int  # which of the agent's prompts this is: the first words of its first and last message
    prompt: Hashes  # every shingle of the prompt, without quoted conversations
    lines: Hashes  # every line of it, likewise
    past: Hashes  # shingles of the quoted conversations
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
    opening: list[Piece] = field(default_factory=list)
    said: list[Piece] = field(default_factory=list)


@dataclass(slots=True)
class Template:
    """Which lines of an opening prompt are the app's own: those that most openings of the step share."""

    seen: int = 0
    lines: Counter[int] = field(default_factory=Counter)

    @property
    def known(self) -> bool:
        return self.seen >= COMMON

    def learn(self, pieces: Iterable[Piece]) -> None:
        if self.seen < LEARN:
            self.seen += 1
            self.lines.update({p.line for p in pieces})
            if self.seen == LEARN:
                self.lines = Counter({k: n for k, n in self.lines.items() if n >= LEARN / 2})

    def __contains__(self, p: Piece) -> bool:
        return self.known and self.lines[p.line] >= max(2, self.seen / 2)


class Stitcher:
    def __init__(self, key: bytes, gap_s: float = GAP_S) -> None:
        self._key = hmac.new(key, b"stitch", hashlib.sha256).digest()
        self._gap = gap_s
        self._runs: dict[tuple[str, ...], list[Run]] = {}
        self._shared: OrderedDict[int, set[str]] = OrderedDict()  # sentence of a reply -> runs that got it
        self._templates: OrderedDict[int, Template] = OrderedDict()

    def run_for(self, e: CaptureEvent) -> str | None:
        """The run this call belongs to: the app's own id, an earlier run's, or a new one. None if it can't be read."""
        if e.run_id:
            return e.run_id
        if e.request_body is None or e.response_body is None or not e.completed:
            return None
        try:
            call = self._read(e.request_body, e.response_body)
        except (Unreadable, RecursionError):  # the second: arguments nested too deep to write out again
            return None
        where = (e.tenant, e.app, e.links.user or "", e.links.conversation or "")
        ended = e.at + (e.total_ms or 0) / 1000
        for place, open_runs in list(self._runs.items()):  # forget what is over, in every group
            self._runs[place] = [r for r in open_runs if e.at - r.last_at <= self._gap]
            if not self._runs[place]:
                del self._runs[place]
        runs = self._runs.setdefault(where, [])
        run = self._match(call, runs)
        if run is None:
            run = Run(id="s_" + e.request_id, opened_by=call.step, last_at=ended)
            runs.append(run)
            run.opening = call.asked
            self._templates.setdefault(call.step, Template()).learn(call.asked)
            self._templates.move_to_end(call.step)
            while len(self._templates) > REMEMBERED_STEPS:
                self._templates.popitem(last=False)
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
        best, found = (0, False, 0.0), None
        for run in newest_first:
            if run.opened_by == call.step or any(self._quoted(p, call) for p in run.said):
                continue
            proof, score = self._score(call, run)
            rank = (proof, call.step not in run.steps, score)
            if proof and rank > best:
                best, found = rank, run
        return found

    def _score(self, call: Call, run: Run) -> tuple[int, float]:
        """How sure it is that this prompt came out of the run (0 to 2), and how much of the run is in it."""
        said = sum(p.size for p in run.said if self._in(p, call) and len(self._shared.get(p.line, ())) < COMMON)
        template = self._templates.get(run.opened_by) or Template()
        own = [p for p in run.opening if p not in template]
        here = sum(p.size for p in own if self._in(p, call))
        back = here / max(1, sum(p.size for p in own))
        if said or back >= MOST:
            return 2, said + back
        # the first runs of an app: its template isn't known yet, so a line that comes back has to do
        return (1, here) if here >= NOVEL and not template.known else (0, 0.0)

    @staticmethod
    def _in(p: Piece, call: Call) -> bool:
        return p.line in call.lines or (len(p.words) >= NOVEL and len(p.words & call.prompt) >= MOST * len(p.words))

    @staticmethod
    def _quoted(p: Piece, call: Call) -> bool:
        return len(p.words) >= NOVEL and len(p.words & call.past) >= MOST * len(p.words)

    def _add(self, run: Run, said: Iterable[Piece]) -> None:
        for p in said:
            run.said.append(p)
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
        words = [w.lower() for w in WORD.findall(CITATION.sub(" ", text))[:MAX_WORDS]]
        return frozenset(self._hash(" ".join(words[i : i + SHINGLE])) for i in range(len(words) - SHINGLE + 1))

    def _asked(self, text: str) -> list[Piece]:
        found = ((self._line(line), self._shingles(LABEL.sub("", line))) for line in text.splitlines())
        return [Piece(at, s, max(1, len(s))) for at, s in found if at]

    def _said(self, text: str, own_prompt: Hashes) -> list[Piece]:
        sentences = [x for t in _texts(text) for line in t.splitlines() for x in SENTENCE.split(line)]
        return [Piece(self._line(x), s - own_prompt, len(s)) for x in sentences if (s := self._shingles(x))]

    def _line(self, line: str) -> int:
        """The words of a line without its label, so "Question: why?" and "Latest message: why?" are the same."""
        words = WORD.findall(LABEL.sub("", CITATION.sub(" ", line)))
        return self._hash(" ".join(words).lower()) if words else 0

    def _read(self, request: bytes, reply: bytes) -> Call:
        messages = read_request(request)["messages"]
        answer = read_reply(reply)["choices"][0]["message"]
        texts = [_text(m) for m in messages]
        now, past = _present(messages)
        chain, history = 0, []
        for m in messages:
            chain = self._hash(f"{chain}|{_same(m)}")
            history.append(chain)
        tools_after = 0
        while tools_after < len(messages) and messages[-1 - tools_after]["role"] == "tool":
            tools_after += 1
        empty: Hashes = frozenset()
        everything = empty.union(*(self._shingles(t) for t in texts))
        said = [_text(answer), *(c["function"]["arguments"] for c in answer.get("tool_calls", []))]
        return Call(
            step=self._hash("|".join(" ".join(WORD.findall(t)[:6]).lower() for t in (texts[0], texts[-1]))),
            prompt=empty.union(*(self._shingles(t) for t in now)),
            lines=frozenset(self._line(line) for t in now for line in t.splitlines()) - {0},
            past=empty.union(*(self._shingles(t) for t in past)),
            whole=chain,
            history=history,
            tools_after=tools_after,
            after=self._hash(f"{chain}|{_same(answer)}"),
            said=[p for t in said for p in self._said(t, everything)],
            asked=[p for t in now for p in self._asked(t)],
        )


def _text(message: dict[str, Any]) -> str:
    content = message.get("content") or ""
    return content if isinstance(content, str) else "\n".join(p["text"] for p in content)


def _present(messages: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """The texts that ask for something now, and those that only tell what was said before."""
    last = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=len(messages) - 1)
    now, past = [], []
    for i, m in enumerate(messages):
        if i < last and m["role"] in ("user", "assistant") and not m.get("tool_calls"):
            past.append(_text(m))
            continue
        lines = _text(m).splitlines()
        speakers = [n for n, line in enumerate(lines) if SPEAKER.match(line)]
        if len(speakers) < 2:
            now.append("\n".join(lines))
            continue
        # the last thing said may be longer than its first line; after an empty line or a label it is the prompt again
        after = range(speakers[-1] + 1, len(lines))
        end = next((n for n in after if not lines[n].strip() or LABEL.match(lines[n])), len(lines))
        past.append("\n".join(SPEAKER.sub("", line) for line in lines[speakers[0] : end]))
        now.append("\n".join(lines[: speakers[0]] + lines[end:]))
    return now, past


def _same(message: dict[str, Any]) -> str:
    """What stays the same when an app sends a reply back: not ids, spacing or the model's reasoning."""
    calls = []
    for c in message.get("tool_calls") or []:
        try:
            arguments = json.loads(c["function"]["arguments"] or "{}")
        except (ValueError, RecursionError):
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
