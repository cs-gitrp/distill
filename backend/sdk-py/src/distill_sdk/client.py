"""Groups an app's model calls into runs, and says how a run went.

    distill = Distill("https://distill.example.com", os.environ["DISTILL_API_KEY"])
    openai = OpenAI(base_url=distill.base_url, api_key=..., http_client=distill.attach(DefaultHttpxClient()))

    with distill.run("support", user=user.id, conversation=chat.id, sources=[document.id]) as run:
        openai.chat.completions.create(...)      # carries the run by itself
        run.outcome(success=True)

- **It never breaks the app.** The only thing it sends on its own is an outcome. That happens in a thread of its own,
  with a time limit, and what goes wrong is logged (logger "distill_sdk") and never raised.
- **Which calls belong to a run** is a context variable. It follows `await`, tasks started inside the `with`, and
  `asyncio.to_thread`. It does not follow a `threading.Thread` or a `ThreadPoolExecutor` (start their work with
  `contextvars.copy_context().run`), nor a generator that somebody else goes through, such as a streamed web response.
  There, give the call `extra_headers=run.headers`.
- **Text is only kept when it can be found again to be deleted:** a run has to name its user, its conversation and its
  sources. Without one of them the server keeps counts only, unless the app is set up there to keep more.
"""

from __future__ import annotations

import atexit
import contextlib
import logging
import queue
import threading
import uuid
from collections.abc import Callable, Iterable
from contextvars import ContextVar, Token
from types import TracebackType
from typing import Any, Protocol, Self
from urllib.parse import quote

import httpx

log = logging.getLogger("distill_sdk")
HELD = 1_000  # outcomes waiting to be sent; more than that means the server is away
MOST_IDS = 4_000  # letters: servers on the way refuse a request whose headers are much longer
NAMES = "distill_sdk.names"  # what a request said to Distill, kept beside it: redirects take that along, and only that
_current: ContextVar[Run | None] = ContextVar("distill_run", default=None)


class HttpClient(Protocol):
    @property
    def event_hooks(self) -> dict[str, list[Callable[..., Any]]]: ...
    @event_hooks.setter
    def event_hooks(self, hooks: dict[str, list[Callable[..., Any]]], /) -> None: ...


class Distill:
    """One for the whole app; it may be used from any thread. `api_key` is the app's own key for Distill."""

    def __init__(self, base_url: str, api_key: str, timeout_s: float = 5.0) -> None:
        self._root = httpx.URL(base_url.rstrip("/").removesuffix("/v1"))
        self._key = api_key
        self._timeout_s = timeout_s
        self._outcomes: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue(HELD)
        self._sender: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def base_url(self) -> str:
        """What an OpenAI client takes as its `base_url`."""
        return f"{str(self._root).rstrip('/')}/v1"

    def run(
        self,
        task: str,
        *,
        user: object = None,
        conversation: object = None,
        sources: Iterable[object] | None = None,
        private: bool = False,
    ) -> Run:
        """One piece of work, such as answering a question, however many calls it takes.

        `sources` are the ids of the documents that were used. An empty list says that none was; leave it out when you
        don't know. `private` means that nothing is kept, not even counts, also in the runs that start inside this one.
        """
        return Run(self, task, user, conversation, sources, private)

    def attach[Client: HttpClient](self, client: Client) -> Client:
        """Make every request of this client to Distill say which run it belongs to. Requests to anywhere else don't:
        whose conversation it is, is nobody else's business.

        Takes a `Client` or `AsyncClient` of httpx, or of httpx2, which the `openai` package uses since version 3."""
        hooks = client.event_hooks
        hooks["request"].append(self._say_async if hasattr(client, "aclose") else self._say)
        client.event_hooks = hooks
        return client

    def close(self, timeout_s: float = 5.0) -> None:
        """Send the outcomes that are still waiting. Happens by itself when the program ends."""
        with self._lock:
            sender, self._sender = self._sender, None
        if sender and sender.is_alive():
            with contextlib.suppress(queue.Full):
                self._outcomes.put(None, timeout=timeout_s)
            sender.join(timeout_s)

    def _say(self, request: Any) -> None:
        run, said = _current.get(), request.extensions.get(NAMES)
        if not self._is_ours(request.url):
            if said or (run and request.headers.get("x-distill-run") == run.id):  # a redirect takes the headers along
                for name in [name for name in request.headers if name.startswith("x-distill-")]:
                    del request.headers[name]
            return
        if said:  # it was sent somewhere else, and back
            request.headers.update(said)
        if run and run.of is self and "x-distill-run" not in request.headers:  # else it was given to a run by hand
            request.headers.update(run.headers)
        if run and run.private:
            request.headers["X-Distill-Capture"] = "off"
        if said := {k: v for k, v in request.headers.items() if k.startswith("x-distill-")}:
            request.extensions = {**request.extensions, NAMES: said}

    def _is_ours(self, to: Any) -> bool:
        """Also the same server's https address, when we were given the http one: httpx takes the key along there."""
        root, there = self._root, (to.scheme, to.host, to.port)
        safer = ("https", root.host, None) if (root.scheme, root.port) == ("http", None) else None
        same = there in ((root.scheme, root.host, root.port), safer)
        return same and bool(to.path.startswith(f"{root.path.rstrip('/')}/v1/"))

    async def _say_async(self, request: Any) -> None:
        self._say(request)

    def _send_later(self, run_id: str, said: dict[str, Any]) -> None:
        with self._lock:
            if self._sender is None or not self._sender.is_alive():  # the second: after a fork there are no threads
                if self._sender is None:
                    atexit.register(self.close)
                self._sender = threading.Thread(target=self._send, name="distill-outcomes", daemon=True)
                self._sender.start()
        try:
            self._outcomes.put_nowait((run_id, said))
        except queue.Full:
            log.warning("distill: an outcome was dropped, %d are waiting already", HELD)

    def _send(self) -> None:
        with httpx.Client(timeout=self._timeout_s) as http:
            while (item := self._outcomes.get()) is not None:
                run_id, said = item
                try:
                    r = http.post(
                        f"{self.base_url}/runs/{run_id}/outcome",
                        json=said,
                        headers={"Authorization": f"Bearer {self._key}"},
                    )
                    if r.status_code != 200:
                        log.warning("distill: an outcome was not taken (%d): %s", r.status_code, r.text[:200])
                except Exception as e:
                    log.warning("distill: an outcome could not be sent (%s)", type(e).__name__)


class Run:
    """Made by `Distill.run`. `id` is random and says nothing about anybody."""

    def __init__(
        self,
        distill: Distill,
        task: str,
        user: object,
        conversation: object,
        sources: Iterable[object] | None,
        private: bool,
    ) -> None:
        around = _current.get()
        self.id = uuid.uuid4().hex
        self.private: bool = private or (around is not None and around.private)
        self.of = distill
        self._tokens: list[Token[Run | None]] = []
        said = {"X-Distill-Run": self.id, "X-Distill-Task": _shown(str(task))}
        documents, all_named = _sources(sources)
        whose = {"User": _id(user), "Conversation": _id(conversation), "Sources": documents}
        if sum(map(len, whose.values())) > MOST_IDS:
            log.warning("distill: the ids of a run are too long to send, so the server keeps no text of it")
            whose = dict.fromkeys(whose, "")
        said |= {f"X-Distill-{name}": value for name, value in whose.items() if value}
        if self.private:
            said["X-Distill-Capture"] = "off"
        elif all_named and all(whose.values()):
            said["X-Distill-Capture"] = "content"
        self._headers = said

    @property
    def headers(self) -> dict[str, str]:
        """For a client that isn't attached: `extra_headers=run.headers`, or `default_headers` for a client that lives
        as long as the run."""
        return dict(self._headers)

    def outcome(
        self,
        *,
        success: bool | None = None,
        score: float | None = None,
        thumbs: str | None = None,
        event: str | None = None,
    ) -> None:
        """How it went: `score` from 0 to 1, `thumbs` "up" or "down", `event` a short code such as "ticket_reopened".
        The last word on each counts, and it may come long after the run. Of a private run nothing is sent."""
        said = {"success": success, "score": score, "thumbs": thumbs, "event": event}
        said = {k: v for k, v in said.items() if v is not None}
        if said and not self.private:
            self.of._send_later(self.id, said)

    def __enter__(self) -> Self:
        self._tokens.append(_current.set(self))
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        with contextlib.suppress(ValueError):  # a generator can be closed in another context than it began in
            _current.reset(self._tokens.pop())


def _shown(name: str) -> str:
    """A name for people to read. A header has room for plain English letters only, and no spaces at its ends."""
    return "".join(c if " " <= c <= "~" else quote(c, errors="replace") for c in name.strip()[:100]).strip()


def _id(raw: object) -> str:
    """An id as a header carries it."""
    return "" if raw is None else quote(str(raw).strip(), safe="", errors="replace")


def _sources(raw: Iterable[object] | None) -> tuple[str, bool]:
    """As a header carries them, and whether a deletion could find the text by every one of them. "none" is the word for
    no documents, so one that is called that can't be named."""
    if raw is None:
        return "", False
    ids = [_id(s) for s in ([raw] if isinstance(raw, str) else raw)]  # one id on its own, not its letters
    return (",".join(filter(None, ids)), not {"", "none"} & set(ids)) if ids else ("none", True)
