"""Groups an app's model calls into runs, and says how a run went.

    distill = Distill("https://distill.example.com", os.environ["DISTILL_API_KEY"])
    openai = OpenAI(
        base_url=distill.base_url, api_key=distill.api_key, http_client=distill.attach(DefaultHttpxClient())
    )

    with distill.run("support", user=user.id, conversation=chat.id, sources=[document.id]) as run:
        openai.chat.completions.create(...)      # carries the run by itself
        run.outcome(success=True)

- **It never breaks the app.** The only thing it sends on its own is an outcome. That happens in threads of its own,
  with a time limit, and what goes wrong is logged (logger "distill_sdk") and never raised.
- **But a deletion that fails raises:** where the app deletes a user, a chat or a document, it calls
  `distill.forget(user=user.id)`, or `await distill.aforget(...)`, and on `NotForgotten` it asks again later.
- **When Distill can't be reached, a call to the model fails**, unless the app says where else it may go:
  `Distill(..., fallback=Fallback("https://api.openai.com/v1", os.environ["OPENAI_API_KEY"]))`. Then calls of an
  attached client go straight to the provider, without anything of Distill's and unrecorded, until Distill is back.
- **Where there is no Distill,** such as on a developer's machine or in a test, give it no address:
  `Distill(os.environ.get("DISTILL_URL"), os.environ.get("DISTILL_API_KEY"), fallback=...)` is off then, and the same
  code calls the provider.
- **Which calls belong to a run.** It follows `await`, tasks started inside the `with`, and `asyncio.to_thread`. It does
  not follow:
  - a `threading.Thread` or a `ThreadPoolExecutor`: write `with run:` in there, which many threads may do at once;
  - a generator that somebody else goes through, such as a streamed web response: give it
    `StreamingResponse(run.wrap(pieces()))`. A `with distill.run(...)` inside a generator, which a FastAPI dependency
    with `yield` is too, is no way out: it may miss later steps, and between two steps it takes in the calls of
    whoever goes through the generator;
  - a client that isn't attached: give the call `extra_headers=run.headers`.

  **What isn't followed isn't private either:** a `private` run that doesn't reach a thread or a generator leaves the
  calls in there to be recorded. The first call of an attached client that belongs to no run is logged.
- **Text is only kept when it can be found again to be deleted:** a run has to name its user, its conversation and its
  sources, which can also be said later (`run.add_sources`). Without one of them the server keeps counts only, unless
  the app is set up there to keep more. An id is a text, a whole number, a UUID, or an object with a `__str__` of its
  own. With anything else, such as a whole record or a forgotten `await`, the run is sent without ids and asks the
  server for counts only.
"""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Callable, Iterable
from time import monotonic
from typing import Any, Protocol
from uuid import UUID

import httpx

from distill_sdk._log import warn
from distill_sdk.fallback import OWN, STRAIGHT, Detour, Fallback, is_away
from distill_sdk.forget import forget
from distill_sdk.outcomes import Outcomes, fitting
from distill_sdk.runs import PRIVATE, Run, around

NAMES = "distill_sdk.names"  # what a request said to Distill, kept beside it: redirects take that along, and only that
ALONE = (
    "a call belongs to no run. It is recorded like any other, even if it was meant to be private. Make it inside "
    "`with distill.run(...)`. Where a run doesn't reach, such as a thread or a generator, there are `with run:`, "
    "`run.wrap` and `run.headers`. This is said only once"
)
_alone = itertools.count()  # calls like that


class HttpClient(Protocol):
    @property
    def event_hooks(self) -> dict[str, list[Callable[..., Any]]]: ...
    @event_hooks.setter
    def event_hooks(self, hooks: dict[str, list[Callable[..., Any]]], /) -> None: ...


class Distill:
    """One for the whole app; it may be used from any thread. `api_key` is the app's own key for Distill. `timeout_s` is
    the longest that one try to send an outcome may take.

    Without a `base_url`, but with a `fallback`, it is off, as on a developer's machine: the calls go straight to the
    provider, and nothing is recorded or sent."""

    def __init__(
        self, base_url: str | None, api_key: str | None, timeout_s: float = 5.0, *, fallback: Fallback | None = None
    ) -> None:
        self.off: bool = not base_url and fallback is not None
        self._provider = fallback
        if self.off:
            warn("off, because it was given no address. Calls go straight to the model provider")
            return
        if not base_url or not api_key:
            raise ValueError("Distill needs its server's address and the app's key for it")
        self._root = httpx.URL(base_url.rstrip("/").removesuffix("/v1"))
        self._key = api_key
        self._outcomes = Outcomes(self.base_url, api_key, timeout_s)
        self._detour = Detour(fallback, self.base_url, api_key, self._asked) if fallback else None

    @property
    def base_url(self) -> str:
        """What an OpenAI client takes as its `base_url`."""
        if self.off and self._provider:
            return self._provider.base_url.rstrip("/")
        return f"{str(self._root).rstrip('/')}/v1"

    @property
    def api_key(self) -> str:
        """What an OpenAI client takes as its `api_key`: the key for Distill, or for the provider when it is off."""
        return self._provider.api_key if self.off and self._provider else self._key

    def run(
        self,
        task: str,
        *,
        user: object = None,
        conversation: object = None,
        sources: Iterable[object] | str | int | UUID | None = None,
        private: bool = False,
    ) -> Run:
        """One piece of work, such as answering a question, however many calls it takes.

        `sources` are the ids of the documents that were used. An empty list says that none was; leave it out when you
        don't know yet, and call `run.add_sources` when you do. `private` means that nothing is kept, not even counts,
        also in the runs that start inside this one.
        """
        return Run(self, task, user, conversation, sources, private)

    def attach[Client: HttpClient](self, client: Client) -> Client:
        """Make every request of this client to Distill say which run it belongs to. Requests to anywhere else don't:
        whose conversation it is, is nobody else's business. With a `fallback` its calls to a model also go there.

        Takes a `Client` or `AsyncClient` of httpx, or of httpx2, which the `openai` package uses since version 3."""
        hooks = client.event_hooks
        if self.off:
            hooks["request"].append(self._hush_async if hasattr(client, "aclose") else self._hush)
            client.event_hooks = hooks
            return client
        hooks["request"].append(self._say_async if hasattr(client, "aclose") else self._say)
        client.event_hooks = hooks
        if self._detour:
            self._detour.attach(client)
        return client

    def outcome(
        self,
        run_id: str,
        *,
        success: bool | None = None,
        score: float | None = None,
        thumbs: str | None = None,
        event: str | None = None,
    ) -> None:
        """The same as `run.outcome`, for when only the run's id is left, such as a thumbs-up on yesterday's answer."""
        try:
            if not isinstance(run_id, str) or not run_id:
                warn(f"an outcome is not sent, because it names no run ({type(run_id).__name__})")
            elif not run_id.startswith(PRIVATE) and not self.off:
                if said := fitting({"success": success, "score": score, "thumbs": thumbs, "event": event}):
                    self._outcomes.add(run_id, said)
        except Exception as e:
            warn(f"an outcome could not be sent ({type(e).__name__})")

    def forget(
        self, *, user: object = None, conversation: object = None, source: object = None, timeout_s: float = 30.0
    ) -> int:
        """Delete what is kept about one user, conversation or document, and refuse its text from now on. Gives back how
        many records that were.

        Call it where the app deletes them itself. It waits for the answer, about `timeout_s` at most, and raises
        `NotForgotten` when there was none: then nothing may have been deleted, and the app has to ask again later. In
        async code it would hold up everybody else, so there it is `await distill.aforget(user=user.id)`."""
        if self.off:
            warn("a deletion was not sent, because Distill is off here. What it kept while it was on is still there")
            return 0
        about = {"user": user, "conversation": conversation, "source": source}
        return forget(self.base_url, self._key, about, _end(timeout_s), once=is_away(self.base_url))

    async def aforget(
        self, *, user: object = None, conversation: object = None, source: object = None, timeout_s: float = 30.0
    ) -> int:
        """`forget` for async code: it waits in a thread. When the task is cancelled meanwhile, nobody knows whether the
        deletion happened, so ask again."""
        return await asyncio.to_thread(
            self.forget, user=user, conversation=conversation, source=source, timeout_s=timeout_s
        )

    def flush(self, timeout_s: float = 5.0) -> None:
        """Wait until the outcomes have been sent, or the time is up. For a server that may be stopped at any time."""
        if self.off:
            return
        try:
            self._outcomes.flush(_end(timeout_s))
        except Exception as e:
            warn(f"`flush` failed ({type(e).__name__})")

    def close(self, timeout_s: float = 5.0) -> None:
        """The same, and give up what is left then. Happens by itself when the program ends, with 2 seconds."""
        if self.off:
            return
        try:
            self._outcomes.close(_end(timeout_s))
        except Exception as e:
            warn(f"`close` failed ({type(e).__name__})")

    def is_same(self, other: Distill) -> bool:
        """Whether both speak to the same server for the same app."""
        return (self.base_url, self.api_key) == (other.base_url, other.api_key)

    def _say(self, request: Any) -> None:
        inside, said = around(), request.extensions.get(NAMES)
        run = inside and inside.run
        if not self._is_ours(request.url):
            straight = STRAIGHT in request.extensions
            # a redirect takes the headers along
            if said or straight or (run and request.headers.get("x-distill-run") == run.id):
                for name in [n for n in request.headers if n.startswith("x-distill-")]:
                    del request.headers[name]
            if straight:  # a hook of the app's own may have written the key into it
                for name in [n for n, value in request.headers.items() if self._key in value]:
                    del request.headers[name]
            return
        if said:  # it was sent somewhere else, and back
            request.headers.update(said)
        if run and run.of.is_same(self) and "x-distill-run" not in request.headers:  # else it was given one by hand
            for name, value in run.headers.items():  # what the call says of itself stands, such as "off"
                request.headers.setdefault(name, value)
        if inside and inside.private:
            request.headers["X-Distill-Capture"] = "off"
        if said := {k: v for k, v in request.headers.items() if k.startswith("x-distill-")}:
            request.extensions = {**request.extensions, NAMES: said}
        elif request.method == "POST" and (self._asked(request) or "").partition("/")[0] not in OWN:
            if next(_alone) == 0:  # one that asks a model
                warn(ALONE)

    async def _say_async(self, request: Any) -> None:
        self._say(request)

    def _hush(self, request: Any) -> None:
        """When it is off: what the app wrote on a call for Distill itself, such as the name of a step, isn't for the
        provider. Only there, because the same client may also speak to a Distill that is on."""
        there = httpx.URL(self.base_url)
        if (request.url.scheme, request.url.host, request.url.port) == (there.scheme, there.host, there.port):
            for name in [n for n in request.headers if n.startswith("x-distill-")]:
                del request.headers[name]

    async def _hush_async(self, request: Any) -> None:
        self._hush(request)

    def _is_ours(self, to: Any) -> bool:
        """Also the same server's https address, when we were given the http one: httpx takes the key along there."""
        root, there = self._root, (to.scheme, to.host, to.port)
        safer = ("https", root.host, None) if (root.scheme, root.port) == ("http", None) else None
        same = there in ((root.scheme, root.host, root.port), safer)
        return same and bool(to.path.startswith(f"{root.path.rstrip('/')}/v1/"))

    def _asked(self, request: Any) -> str | None:
        """What a request wants of Distill, such as "chat/completions"."""
        path: str = request.url.path
        return path.removeprefix(f"{self._root.path.rstrip('/')}/v1/") if self._is_ours(request.url) else None


def _end(timeout_s: float) -> float:
    return monotonic() + max(0.0, min(timeout_s, 1e6))  # threads can't wait for ever by that name, or for NaN
