"""Works out which calls belong to one agent run when the app doesn't say (C3).

- **A conversation that continues.** If the messages start with an earlier call's messages and reply, tool results after
  that mean the same run, and a new user message means a new one.
- **Text that travels.** Agents built as a chain of separate prompts, such as DocuMind's, never repeat their messages,
  but each step carries something from the ones before. From strong to weak: a sentence an earlier reply made up; the
  whole last reply; nearly everything variable the run was opened with (the question). A sentence that a reply only
  copied from its own prompt says little, since the same document may be in somebody else's prompt: it counts where the
  app itself puts it forward ("Question: ...").
- **The same material, soon after.** "I can't find this in the document" is a sentence many runs get, so the step that
  checks it carries nothing of its own run's. But it quotes the very passages the answer was written from. A step the
  run hasn't had yet, on nearly all the same lines as its last one, belongs to it. So does a second look: the first
  prompt once more, every line of it, with some more to say. Material decides between runs with equal proof.
- **Time.** An agent's next step follows its last reply at once. After two minutes only a whole reply that comes back,
  or the opening, is still proof: a lone sentence turns up in somebody's document sooner or later.
- **What proves nothing.** The app's own wording (lines that most prompts share which begin alike, end alike or have the
  same instructions before them; they aren't looked at, in case a model repeats its instructions and so makes them look
  like something it said), a sentence many runs got as a reply, and passages of a document: two people asking about one
  document get the same ones. That is why the opening has to come back nearly whole, not in part. What the app says in a
  system message is no part of the opening: every customer of a help desk has the same one.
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
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from distill_core.events import CaptureEvent

from distill_learning.exchange import Unreadable, read_reply, read_request

GAP_S = 1800.0
SHINGLE = 3  # words
MOST = 0.8  # of a piece's shingles must be in the prompt
SOON_S = 120.0  # an agent goes on this soon after a reply, also on a machine that has much to do
MATERIAL = 6  # lines that two prompts must have in common, at least, to be about the same material
MAX_WORDS = 20_000  # per call
COMMON = 3  # a sentence this many runs got as a reply says nothing; a step opened this often has a known template
NOVEL = 3  # new shingles a sentence needs to be recognised by its words
LONG = 8  # new shingles, so ten words: what a reply has to have made up to be known by it long after
LEARN = 30  # prompts of a step that are looked at to tell its template
REMEMBERED_PIECES = 50_000
REMEMBERED_TEMPLATES = 2_000  # in a chat app nearly every conversation looks like a step of its own
REMEMBERED_REQUESTS = 10_000
WORD = re.compile(r"[\w\u0900-\u097f]+")
CITATION = re.compile(r"\[\d+\]")
DIGIT = re.compile(r"\d")
# "Question: ", "Latest message: ". It tries no letter twice (`+`): 200 underscores in a row once took eight seconds
LABEL = re.compile(r"^[\W_]*+\w++(?: \w++){0,2}:\s+")
QUOTED = re.compile(r"""^\W{0,3}["'\u201c].*["'\u201d]\W{0,3}$""")
SPEAKER = re.compile(r"^\W*(user|human|customer|person|assistant|ai|bot|agent)\W*:", re.I)
SENTENCE = re.compile(r"(?<=[.!?\u0964])\s+")

Hashes = frozenset[int]


@dataclass(frozen=True, slots=True)
class Piece:
    """One line of a prompt, or one sentence of a reply."""

    line: int
    words: Hashes  # its shingles
    new: Hashes  # those its own prompt doesn't have
    size: int
    bare: int = 0  # a line without its numbers and random marks. 0 when too little is left to know it by

    @property
    def copied(self) -> bool:
        """A sentence that a reply took from its own prompt, for the most part."""
        return 2 * len(self.new) < self.size


@dataclass(slots=True)
class Call:
    step: int  # which of the agent's prompts this is: the first words of its first and last message
    kinds: tuple[int, ...]  # the templates it may have been made from
    prompt: Hashes  # every shingle of the prompt, without quoted conversations and the app's own lines
    lines: Hashes  # every line and sentence of it, likewise
    given: Hashes  # those behind a label ("Question: ..."), or between quotation marks
    past: Hashes  # shingles of the quoted conversations
    whole: int  # the exact prompt, to recognise a retry
    history: list[int]  # hash of the conversation up to each message
    tools_after: int  # how many tool results it ends with
    after: int  # hash of the conversation with the reply
    said: list[Piece]
    asked: list[Piece]
    opening: list[Piece]  # the same without the system message
    labels: Hashes  # "Question", "Latest message": what lines of the prompt begin with


@dataclass(slots=True)
class Run:
    id: str
    opened_by: int
    kinds: tuple[int, ...]
    last_at: float
    histories: set[int] = field(default_factory=set)
    prompts: set[int] = field(default_factory=set)
    steps: set[int] = field(default_factory=set)
    opening: list[Piece] = field(default_factory=list)
    said: list[Piece] = field(default_factory=list)
    last: list[Piece] = field(default_factory=list)  # its last reply
    material: Hashes = frozenset()  # what its last prompt held, without the app's own lines


@dataclass(slots=True)
class Template:
    """Which lines and labels of a prompt are the app's own: those that most prompts of the step share."""

    seen: int = 0
    lines: Counter[int] = field(default_factory=Counter)
    labels: Counter[int] = field(default_factory=Counter)

    @property
    def known(self) -> bool:
        return self.seen >= COMMON

    def learn(self, call: Call) -> None:
        if self.seen < LEARN:
            self.seen += 1
            self.lines.update({p.line for p in call.asked})
            self.labels.update(call.labels)
            if self.seen == LEARN:
                self.lines, self.labels = (
                    Counter({k: n for k, n in c.items() if n >= LEARN / 2}) for c in (self.lines, self.labels)
                )

    def says(self, line: int) -> bool:
        return self._own(self.lines[line])

    def names(self, label: int) -> bool:
        return self._own(self.labels[label])

    def _own(self, seen: int) -> bool:
        return self.known and seen >= max(2, self.seen / 2)


class Wording:
    """What is the app's own in a prompt, by any of the templates it may have been made from."""

    def __init__(self, templates: Iterable[Template | None]) -> None:
        self._known = [t for t in templates if t and t.known]

    @property
    def known(self) -> bool:
        return bool(self._known)

    def says(self, line: int) -> bool:
        return any(t.says(line) for t in self._known)

    def names(self, label: int) -> bool:
        return any(t.names(label) for t in self._known)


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
        wording = self._wording(call.kinds)
        material = frozenset(p.bare for p in call.asked if p.bare and not wording.says(p.line))
        run = self._match(call, runs, material, e.at)
        for kind in call.kinds:
            self._templates.setdefault(kind, Template()).learn(call)
            self._templates.move_to_end(kind)
        while len(self._templates) > REMEMBERED_TEMPLATES:
            self._templates.popitem(last=False)
        if run is None:
            run = Run(id="s_" + e.request_id, opened_by=call.step, kinds=call.kinds, last_at=ended)
            runs.append(run)
            run.opening = call.opening
        run.material = material
        run.last_at = max(run.last_at, ended)
        run.histories.add(call.after)
        run.prompts.add(call.whole)
        run.steps.add(call.step)
        self._add(run, call.said)
        return run.id

    def _wording(self, kinds: Iterable[int]) -> Wording:
        return Wording(map(self._templates.get, kinds))

    def _match(self, call: Call, runs: list[Run], material: Hashes, at_s: float) -> Run | None:
        newest_first = sorted(runs, key=lambda r: -r.last_at)
        for run in newest_first:
            if call.whole in run.prompts:  # sent again after an error or a poor answer
                return run
        for at in range(len(call.history) - 1, -1, -1):  # the longest shared conversation first
            for run in newest_first:
                if call.history[at] in run.histories:
                    return run if at == len(call.history) - 1 - call.tools_after else None
        best, found = (0, False, False, 0.0), None
        for run in newest_first:
            soon, new = 0 <= at_s - run.last_at <= SOON_S, call.step not in run.steps
            if soon and not new and _second_look(material, run.material):
                return run
            if run.opened_by == call.step or any(self._quoted(p, call) for p in run.said):
                continue
            proof, score = self._score(call, run, soon, new)
            if soon and new and _same_material(material, run.material):
                proof, score = max(proof, 2), score + len(material & run.material) / len(material | run.material)
            rank = (proof, soon, new, score)
            if proof and rank > best:
                best, found = rank, run
        return found

    def _score(self, call: Call, run: Run, soon: bool, new: bool) -> tuple[int, float]:
        """How sure it is that this prompt came out of the run (0 to 3), and how much of the run is in it."""
        came = {p.line: p for p in run.said if self._in(p, call) and self._is_its_own(p)}
        made_up = sum(p.size for p in came.values() if not p.copied)
        size = sum(p.size for p in came.values())
        last = [p for p in run.last if self._is_its_own(p)]
        again = last and sum(p.size for p in last if self._in(p, call)) >= MOST * sum(p.size for p in last)
        wording = self._wording(run.kinds)
        own = [p for p in run.opening if not wording.says(p.line)]
        here = sum(p.size for p in own if self._in(p, call))
        back = here / max(1, sum(p.size for p in own))
        if soon and (made_up or (new and (again or back >= MOST))):
            return 3, size
        if again and made_up >= LONG:  # a sentence alone may turn up elsewhere by chance, the more so as time goes by
            return 3, size
        if back >= MOST or (again and soon):
            return 2, back + bool(again)  # as shares: an opening may be a long page that others opened with too
        # somebody else may have copied a sentence of the same document, so it has to be what the app asks about
        if soon and (given := sum(p.size for p in came.values() if p.line in call.given)):
            return 1, given
        # the first runs of an app: its template isn't known yet, so a good part has to do. Not any line of it: when the
        # app opens a run this way only once, one line of its own wording would gather everybody else's calls for good
        return (1, here) if soon and not wording.known and here >= NOVEL and back >= 1 / 3 else (0, 0.0)

    def _is_its_own(self, p: Piece) -> bool:
        return len(self._shared.get(p.line, ())) < COMMON

    @staticmethod
    def _in(p: Piece, call: Call) -> bool:
        """The very same line or sentence, or most of its words, also of those that weren't in its own prompt: the rest
        may be there because the same document is."""
        most = (len(x) >= NOVEL and len(x & call.prompt) >= MOST * len(x) for x in (p.words, p.new))
        return p.line in call.lines or all(most)

    @staticmethod
    def _quoted(p: Piece, call: Call) -> bool:
        return len(p.words) >= NOVEL and len(p.words & call.past) >= MOST * len(p.words)

    def _add(self, run: Run, said: Iterable[Piece]) -> None:
        run.last = [*said]
        for p in run.last:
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
        found = ((self._line(x), self._shingles(LABEL.sub("", x)), self._bare(x)) for x in text.splitlines())
        return [Piece(at, s, s, max(1, len(s)), bare) for at, s, bare in found if at]

    def _said(self, text: str, own_prompt: Hashes) -> list[Piece]:
        found = ((self._line(x), s) for t in _texts(text) for x in _sentences(t) if (s := self._shingles(x)))
        return [Piece(at, s, s - own_prompt, len(s)) for at, s in found]

    def _line(self, line: str) -> int:
        """The words of a line without its label, so "Question: why?" and "Latest message: why?" are the same."""
        words = WORD.findall(LABEL.sub("", CITATION.sub(" ", line)))
        return self._hash(" ".join(words).lower()) if words else 0

    def _bare(self, line: str) -> int:
        words = [w for w in WORD.findall(line) if not DIGIT.search(w)]
        return self._hash("bare " + " ".join(words).lower()) if len(words) > NOVEL else 0

    def _label(self, line: str) -> int:
        found = LABEL.match(line)
        return self._hash(" ".join(WORD.findall(found[0])).lower()) if found else 0

    def _gives(self, line: str, wording: Wording) -> bool:
        if QUOTED.match(line):
            return True
        return (label := self._label(line)) != 0 and (wording.names(label) or not wording.known)

    def _read(self, request: bytes, reply: bytes) -> Call:
        messages = read_request(request)["messages"]
        answer = read_reply(reply)["choices"][0]["message"]
        texts = [_text(m) for m in messages]
        step = self._hash("|".join(_begins(t) for t in (texts[0], texts[-1])))
        kinds = [step, self._hash("ends|" + _ends(texts[-1]))]
        system = [t for m, t in zip(messages, texts, strict=True) if m["role"] in ("system", "developer")]
        if system:
            kinds.append(self._hash("system|" + _begins(system[0])))
        wording = self._wording(kinds)
        now, past = _present(messages, lambda line: wording.names(self._label(line)) if wording.known else None)
        theirs = ["\n".join(x for x in t.splitlines() if not wording.says(self._line(x))) for t in now]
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
        given = [x for t in theirs for line in t.splitlines() if self._gives(line, wording) for x in _sentences(line)]
        asked = [p for t in now for p in self._asked(t)]
        rules = {self._line(line) for t in system for line in t.splitlines()}
        return Call(
            step=step,
            kinds=tuple(kinds),
            prompt=empty.union(*(self._shingles(t) for t in theirs)),
            lines=frozenset(self._line(x) for t in theirs for x in (*t.splitlines(), *_sentences(t))) - {0},
            given=frozenset(map(self._line, given)) - {0},
            past=empty.union(*(self._shingles(t) for t in past)),
            whole=chain,
            history=history,
            tools_after=tools_after,
            after=self._hash(f"{chain}|{_same(answer)}"),
            said=[p for t in said for p in self._said(t, everything)],
            asked=asked,
            opening=[p for p in asked if p.line not in rules] or asked,
            labels=frozenset(self._label(line) for t in now for line in t.splitlines()) - {0},
        )


def _begins(text: str) -> str:
    """The first words of a prompt's first line, without those with a digit: page numbers, dates and the random marks
    that some apps put around what they quote are other ones every time."""
    first = next((line for line in text.splitlines() if WORD.search(line)), "")
    return " ".join([w for w in WORD.findall(first) if not DIGIT.search(w)][:6]).lower()


def _ends(text: str) -> str:
    """Likewise the last words, for an app that begins with the question and tells what to do after it."""
    return _begins("\n".join(reversed(text.splitlines())))


def _sentences(text: str) -> list[str]:
    return [x for line in text.splitlines() for x in SENTENCE.split(line)]


def _text(message: dict[str, Any]) -> str:
    content = message.get("content") or ""
    return content if isinstance(content, str) else "\n".join(p["text"] for p in content)


def _same_material(a: Hashes, b: Hashes) -> bool:
    return len(a & b) >= max(MATERIAL, MOST * min(len(a), len(b)))


def _second_look(now: Hashes, before: Hashes) -> bool:
    """Everything that was there, and more. The same prompt with nothing new is somebody who asks again."""
    return len(before) >= MATERIAL and before <= now and len(now - before) >= 2


def _present(messages: list[dict[str, Any]], apps_own: Callable[[str], bool | None]) -> tuple[list[str], list[str]]:
    """The texts that ask for something now, and those that only tell what was said before. `apps_own`: whether the app
    begins this line itself, as in "Latest message: ...". None as long as its prompt isn't known."""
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
        # the last thing said may be a long answer with empty lines and labels of its own: only the app's label ends it.
        # In a prompt we don't know yet, an empty line or any label has to do
        after = range(speakers[-1] + 1, len(lines))
        end = next((n for n in after if apps_own(lines[n])), None)
        if end is None:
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
    def write(self, events: list[CaptureEvent]) -> Sequence[CaptureEvent] | None: ...
    def add_text(self, event: CaptureEvent) -> None: ...


class Stitching:
    """Sits in front of the store, so the scrubber already knows the run and names people the same way throughout."""

    def __init__(self, sink: Sink, run_for: Callable[[CaptureEvent], str | None]) -> None:
        self._sink = sink
        self._run_for = run_for
        self._runs: OrderedDict[str, str] = OrderedDict()  # request -> run, to find a shadow copy's run

    def write(self, events: list[CaptureEvent]) -> Sequence[CaptureEvent] | None:
        return self._sink.write([replace(e, run_id=self._run(e)) for e in events])

    def add_text(self, event: CaptureEvent) -> None:  # one of those that `write` gave back, so its run is known
        self._sink.add_text(event)

    def _run(self, e: CaptureEvent) -> str | None:
        if e.shadow_of:  # it belongs where the request it copies is, and is no step of its own
            return e.run_id or self._runs.get(e.shadow_of)
        run = e.run_id or self._run_for(e)
        if run:
            self._runs[e.request_id] = run
            while len(self._runs) > REMEMBERED_REQUESTS:
                self._runs.popitem(last=False)
        return run
