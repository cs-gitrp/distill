"""The cheapest answer: one that was given before (L1/S5, rung 0).

Off, unless the app's setup names the task. Then the same request gets the same answer again, without asking a model:

- **The same request** is everything in it but what can't change the answer (`NOT_THE_ANSWER`). What we don't know
  counts. With `reworded`, the last message may be worded differently, by the rules in `distill_gateway.wording`.
- **From the same person**, unless the setup says that a task's answers are the same for everybody. An answer is one
  draw from the model. Shared, one person's bad draw is everybody's, and its speed tells that somebody asked before.
- **Answered by the original model, whole and readable** (`distill_gateway.answers`). A small model's answers are never
  kept, so a rollback leaves none of them behind.
- **In memory only**, of the one process that also owns the store, for a limited time and up to a limited size. A
  restart forgets everything.
- **Never what a deletion could not find again**: the rule for text in the store holds here too. `forget` reaches what
  is kept and also what is still being answered.

Everything happens in the server's event loop, and nothing waits. So there are no locks, and two equal requests at once
both go to the model (ADR-0012).
"""

from __future__ import annotations

import asyncio
import json
import logging
import weakref
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from distill_core import clock
from distill_core.codes import Coder
from distill_core.events import Keep, Links

from .answers import Unfit, counts, read
from .capture import can_be_found
from .config import App, Reuse
from .wording import plain

log = logging.getLogger(__name__)
# how it is sent and who is asking
NOT_THE_ANSWER = {"stream", "stream_options", "user", "safety_identifier", "prompt_cache_key"}
# the provider looks something up, so tomorrow's answer may be another, or files the answer under its own id
MORE_THAN_AN_ANSWER = ("web_search_options", "search_parameters", "plugins", "store")
LONGEST_ANSWER = 250_000  # bytes. A stream sends about 250 for each word or two, so this is some thousand of them
OWN_SIZE = 1_000  # bytes an entry takes besides its answer, about
GONE = 10_000  # deletions that are remembered, the latest ones
TIDY_EVERY_S = 60.0


@dataclass(eq=False, slots=True, weakref_slot=True)
class Question:
    """One request, as the cache sees it. For as long as anybody holds it, a deletion can void it."""

    key: str
    tenant: str
    links: Links
    seconds: float  # how long an answer to it may be kept
    streamed: bool
    counted: bool  # the caller is owed the token counts
    in_json: bool
    void: bool = False


@dataclass(frozen=True, slots=True)
class Entry:
    question: Question
    answer: bytes
    counted: bool
    at: float

    @property
    def size(self) -> int:
        return len(self.answer) + OWN_SIZE


class Cache:
    def __init__(
        self,
        coder: Coder,
        longest: int = 100_000,  # bytes of a request
        most: int = 2_000,
        most_bytes: int = 64_000_000,
        now: Callable[[], float] = clock.now,
    ) -> None:
        self._coder, self._now = coder, now
        self._longest, self._most, self._most_bytes = longest, most, most_bytes
        self._entries: OrderedDict[str, Entry] = OrderedDict()  # the one that wasn't used for longest is first
        self._known: weakref.WeakSet[Question] = weakref.WeakSet()  # those of the entries, and those being answered
        self._gone: OrderedDict[tuple[str, str, str], float] = OrderedDict()  # what was deleted, and when
        self._bytes = self.hits = self.misses = 0

    def ask(
        self, app: App, task: str | None, said: Mapping[str, str], keep: Keep, links: Links, body: bytes, at: float
    ) -> Question | None:
        """None when the cache has nothing to do with this request. `at` is when it came in."""
        terms = app.reuse.get(task or "")
        if terms is None or keep is Keep.OFF or len(body) > self._longest:
            return None
        if app.explicit_content and not can_be_found(said):
            return None  # nobody could delete it
        if links.user is None and not terms.shared:
            return None  # nobody could say whose it is
        if self._was_deleted(app.tenant, links, at):
            return None
        try:
            request = _readable(body)
            key = self._key(app, task, terms, links, request)
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            return None  # the provider will say what is wrong with it, or answer it every time
        streamed = request.get("stream") is True
        options = request.get("stream_options") or {}
        question = Question(
            key=key,
            tenant=app.tenant,
            links=links,
            seconds=terms.seconds,
            streamed=streamed,
            counted=not streamed or options.get("include_usage") is True,
            in_json=(request.get("response_format") or {}).get("type") in ("json_object", "json_schema"),
        )
        if said.get("x-distill-route") == "original":
            # Who asks past the cache didn't like what was in it. Of a shared answer that is not one person's to say:
            # they could ask again until everybody gets the answer they want.
            if not terms.shared:
                self._drop(question.key)
            return None
        self._known.add(question)
        return question

    def _key(self, app: App, task: str | None, terms: Reuse, links: Links, request: dict[str, Any]) -> str:
        asked = {k: request[k] for k in sorted(request) if k not in NOT_THE_ANSWER}
        *before, last = asked["messages"]
        # never where a tool could be called: that does something in the world, and has to follow the very words
        if terms.reworded and last.get("role") == "user" and isinstance(last.get("content"), str):
            form = None if asked.get("tools") or asked.get("functions") else plain(last["content"])
            if form:
                asked["messages"] = [*before, last | {"content": {"plain": form}}]
        # Below the top the order of names stays as it came. In a schema it decides the order of the answer.
        scope = [app.name, task, app.base_url, None if terms.shared else links.user]
        return self._coder.code("cache", app.tenant, json.dumps([scope, asked], allow_nan=False))

    def find(self, question: Question) -> bytes | None:
        entry = self._entries.get(question.key)
        if entry and not self._fresh(entry):
            self._drop(question.key)
            entry = None
        # a provider that streams may leave out the counts, and an app that was promised them would trip
        if entry is None or (question.counted and not entry.counted):
            self.misses += 1
            return None
        self.hits += 1
        self._entries.move_to_end(question.key)
        return entry.answer

    def keep(self, question: Question, reply: bytes, streamed: bool, readable: Callable[[str], bool]) -> None:
        """Keep a finished reply of the original model, if it is worth giving again."""
        if question.void:
            return
        try:
            answer = read(reply, streamed, readable, question.in_json)
        except Unfit:
            return
        self._drop(question.key)
        entry = Entry(question, answer, counts(answer) is not None, self._now())
        self._entries[question.key] = entry
        self._bytes += entry.size
        while len(self._entries) > self._most or self._bytes > self._most_bytes:
            self._drop(next(iter(self._entries)))

    def forget(self, tenant: str, kind: str, code: str) -> None:
        """Nothing that came from a call of this user, conversation or source is given again, not even an answer that is
        still on its way. As in the store, a user may carry on afterwards; the others stay out."""
        self._gone.pop((tenant, kind, code), None)
        self._gone[tenant, kind, code] = self._now()
        while len(self._gone) > GONE:
            self._gone.popitem(last=False)
        for question in list(self._known):
            if question.tenant == tenant and (kind, code) in _names(question.links):
                question.void = True
                entry = self._entries.get(question.key)
                if entry and entry.question is question:
                    self._drop(question.key)

    def sweep(self) -> None:
        for key in [k for k, e in self._entries.items() if not self._fresh(e)]:
            self._drop(key)

    async def keep_tidy(self) -> None:
        """What nobody asks for again has to go in time as well."""
        while True:
            await asyncio.sleep(TIDY_EVERY_S)
            self.sweep()

    def stats(self) -> dict[str, int]:
        return {"answers": len(self._entries), "bytes": self._bytes, "hits": self.hits, "misses": self.misses}

    def _was_deleted(self, tenant: str, links: Links, at: float) -> bool:
        """For a user it counts when the request came in: its last byte may have come after the deletion."""
        for kind, code in _names(links):
            when = self._gone.get((tenant, kind, code or ""))
            if when is not None and (kind != "user" or at <= when):
                return True
        return False

    def _fresh(self, entry: Entry) -> bool:
        return 0 <= self._now() - entry.at < entry.question.seconds  # one from the future is not trusted either

    def _drop(self, key: str) -> None:
        if entry := self._entries.pop(key, None):
            self._bytes -= entry.size


def _names(links: Links) -> list[tuple[str, str | None]]:
    return [("user", links.user), ("conversation", links.conversation), *(("source", s) for s in links.sources)]


def _readable(body: bytes) -> dict[str, Any]:
    """The request, when it is one whose answer can be given again: text only, one answer, nothing more than that."""
    request: dict[str, Any] = json.loads(body.decode(), object_pairs_hook=_once)  # a provider takes nothing but UTF-8
    if not request["messages"] or not all(_is_text(message.get("content")) for message in request["messages"]):
        raise ValueError("not a conversation in text")
    if any(tool["type"] != "function" for tool in request.get("tools") or ()):
        raise ValueError("a tool of the provider's own")
    if any(request.get(name) for name in MORE_THAN_AN_ANSWER) or request.get("n") not in (None, 1):
        raise ValueError("more than one answer in text")
    # Left out of the key, or read below: one the provider would refuse must not get an answer.
    for name, kind in (("stream", bool), ("stream_options", dict), ("response_format", dict)):
        if not isinstance(request.get(name), kind | None):
            raise ValueError(f"{name} is none")
    if request.get("stream_options") and not request.get("stream"):
        raise ValueError("options for a stream that is none")
    return request


def _once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """A name that comes twice is read one way here and maybe another way by the provider."""
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("a name comes twice")
    return found


def _is_text(content: Any) -> bool:
    """No pictures or files: behind the same address there may be another one tomorrow."""
    if isinstance(content, list):
        return all(part["type"] == "text" for part in content)
    return content is None or isinstance(content, str)
