"""The customers of the test cluster, and the judge of what they got.

Requests leave by the clock, whether or not the ones before were answered: customers don't wait for each other, and a
gateway that hangs must not make its own test easier. Each one carries a number, and the stand-ins note what they
answered to it. A request went well when the customer got exactly those bytes, and not much later than it took to make
them. Everything else is a failure, whoever is to blame, and the same calls straight to the provider show what the
machine itself loses.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
import openai

FRONT, SERVER, PROVIDER = (f"http://127.0.0.1:{port}/v1" for port in (30080, 30081, 30090))
OPENING = "Rewrite the user's latest message as one question."
PATIENCE_S = 30.0
LATE_S = 5.0  # more than this on top of the model's own time counts as no answer
# ways: how the request goes, how many a second, and what is asked
WAYS = {
    "front": (FRONT, 16.0, ("chat", "task", "stream", "chat", "task", "refused", "focus", "large")),
    "server": (SERVER, 5.0, ("chat", "task", "stream")),
    "direct": (PROVIDER, 4.0, ("chat", "stream", "refused")),
    "front, with the SDK": (FRONT, 2.0, ("chat",)),
    "server, with the SDK": (SERVER, 2.0, ("chat",)),
}


@dataclass(slots=True)
class Got:
    """One request and what its customer saw."""

    ask: str
    way: str
    kind: str
    at: float
    task: str = ""
    seconds: float = 0.0
    status: int = 0
    sha: str = ""
    route: str = ""
    begun: bool = False  # the first bytes of an answer arrived
    error: str = ""


@dataclass
class Customers:
    key: str
    tasks: Sequence[str]
    usual: str  # the task that is asked most when no other matters more
    focus: str = ""  # the task that matters most right now
    got: list[Got] = field(default_factory=list)
    waiting: dict[str, Got] = field(default_factory=dict)
    _over: threading.Event = field(default_factory=threading.Event)
    _numbers: itertools.count[int] = field(default_factory=itertools.count)

    def __post_init__(self) -> None:
        self._thread = threading.Thread(target=lambda: asyncio.run(self._all()), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._over.set()
        self._thread.join(PATIENCE_S + 10)

    async def _all(self) -> None:
        limits = httpx.Limits(max_connections=2_000, max_keepalive_connections=200)
        async with httpx.AsyncClient(timeout=PATIENCE_S, limits=limits) as http:
            self._http = http
            await asyncio.gather(*(self._way(way) for way in WAYS))

    async def _way(self, way: str) -> None:
        base, rate, kinds = WAYS[way]
        sdk = openai.AsyncOpenAI(api_key=self.key, base_url=base, timeout=PATIENCE_S) if "SDK" in way else None
        began, running = time.monotonic(), set[asyncio.Task[None]]()
        for n, kind in enumerate(itertools.cycle(kinds)):
            await asyncio.sleep(max(0.0, began + n / rate - time.monotonic()))
            if self._over.is_set():
                break
            g = Got(f"n{next(self._numbers)}", way, kind, time.time())
            if kind in ("task", "focus"):
                g.task = self.focus or self.usual if kind == "focus" else self.tasks[n % len(self.tasks)]
            running.add(t := asyncio.create_task(self._ask(g, base, sdk)))
            t.add_done_callback(running.discard)
        await asyncio.gather(*running)

    async def _ask(self, g: Got, base: str, sdk: openai.AsyncOpenAI | None) -> None:
        self.waiting[g.ask] = g
        body, headers = request(g)
        started = time.perf_counter()
        try:
            async with asyncio.timeout(PATIENCE_S):
                if sdk:
                    r = await sdk.chat.completions.with_raw_response.create(**body, extra_headers=headers)
                    g.status, g.sha, g.route, g.begun = r.status_code, sha(r.content), route(r.headers), True
                else:
                    await self._plain(g, base, body, headers | {"Authorization": f"Bearer {self.key}"})
        except openai.APIStatusError as e:
            g.status, g.sha, g.error = e.status_code, sha(e.response.content), f"status {e.status_code}"
        except Exception as e:
            g.error = type(e).__name__
        g.seconds = time.perf_counter() - started
        self.got.append(g)
        del self.waiting[g.ask]

    async def _plain(self, g: Got, base: str, body: Mapping[str, Any], headers: Mapping[str, str]) -> None:
        async with self._http.stream("POST", f"{base}/chat/completions", json=body, headers=headers) as r:
            g.status, g.route, all_ = r.status_code, route(r.headers), b""
            async for piece in r.aiter_raw():
                all_, g.begun = all_ + piece, True
            g.sha = sha(all_)


def request(g: Got) -> tuple[dict[str, Any], dict[str, str]]:
    text = f"{OPENING} ask {g.ask}: how much?" if g.task else f"Hello, ask {g.ask}."
    if g.kind == "refused":
        text += " And please 429."
    if g.kind == "large":  # a chat about a document. The front keeps it in a file, and may have to send it again
        text += " It is about this: " + "a page of a contract, " * 14_000
    headers = {"X-Distill-User": "crowd", "X-Distill-Conversation": g.ask, "X-Distill-Sources": "none"}
    if g.task:
        headers["X-Distill-Task"] = g.task
    # Only what may be kept is copied to a model that watches. These are few: a slow machine cleans 1.7 texts a second,
    # the copy is one more, and a crowd that sends more than that tests a growing queue instead of the faults.
    if g.task == "watched" and g.way == "server":
        headers["X-Distill-Capture"] = "content"
    more = {"stream": True} if g.kind == "stream" else {}
    return {"model": "big", "messages": [{"role": "user", "content": text}]} | more, headers


def route(headers: Mapping[str, str]) -> str:
    return headers.get("x-distill-route", "")


def sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


Told = Mapping[str, Sequence[Mapping[str, Any]]]  # number of a request -> what one side answered to it


def wrong(g: Got, provider: Told, students: Told) -> str:
    """Why this customer has a reason to complain. Empty when there is none."""
    by_student = g.route.startswith("student:")
    answers = [a for a in (students if by_student else provider).get(g.ask, ()) if a["status"]]
    if g.error and not (g.kind == "refused" and g.status):
        return f"no answer ({g.error})"
    if not answers:
        return "an answer that nobody gave"
    same = [a for a in answers if (a["status"], a["sha"]) == (g.status, g.sha)]
    if not same:
        return f"not what the model said (status {g.status}, the model's was {answers[-1]['status']})"
    if g.seconds > (allowed := min(a["seconds"] for a in same) + LATE_S):
        return f"late: {g.seconds:.1f} s, where {allowed:.1f} s is the most"
    return ""


def cut_short(g: Got, died_at: Sequence[float]) -> bool:
    """A streamed answer that had begun when the process giving it was killed. Nobody can go on with it."""
    return g.kind == "stream" and g.begun and any(g.at < t <= g.at + g.seconds + 0.5 for t in died_at)


def silence(got: Sequence[Got], bad: Mapping[str, str], way: str, since: float, until: float) -> float:
    """The longest time in which nobody who asked this way got an answer: from the first failure to the next success,
    both by when they asked."""
    longest, began = 0.0, None
    for g in sorted((g for g in got if g.way == way and since <= g.at < until), key=lambda g: g.at):
        if g.ask in bad:
            began = began or g.at
        elif began:
            longest, began = max(longest, g.at - began), None
    return max(longest, until - began) if began else longest
