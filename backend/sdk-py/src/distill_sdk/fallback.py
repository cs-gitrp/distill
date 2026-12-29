"""Distill down is not the app down: while it can't be reached, calls to a model go to the provider itself."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from distill_sdk._log import warn

AWAY_S = 30.0  # how long nobody asks Distill after it could not be reached
# Orders to Distill itself. No provider should hear whose text is to be deleted
OWN = {"runs", "forget", "ingest", "registry", "deletions", "learned-from", "board", "slices", "health"}
# No connection, or one that broke before an answer, by the names that httpx and httpx2 share. An answer that takes
# longer than the app will wait is none of these: Distill may be at it, and a second one would be paid for too
UNREACHED = {"ConnectError", "ConnectTimeout", "ProxyError", "ReadError", "RemoteProtocolError", "WriteError"}
STRAIGHT = "distill_sdk.straight"  # on a request that goes to the provider
now = time.monotonic

_away: dict[str, float] = {}  # Distill's address, and when to try it again. Some apps make a `Distill` for each request
_lock = threading.Lock()


def is_away(ours: str) -> bool:
    """Whether a call found out in the last half minute that nobody answers at this address."""
    with _lock:
        return now() < _away.get(ours, 0.0)


@dataclass(frozen=True, slots=True)
class Fallback:
    """The model provider's own address, as an OpenAI client takes it ("https://api.openai.com/v1"), and its key."""

    base_url: str
    api_key: str = field(repr=False)


class Detour:
    """`asked` says what a request wants of Distill, such as "chat/completions", or None when it goes elsewhere."""

    def __init__(self, to: Fallback, ours: str, key: str, asked: Callable[[Any], str | None]) -> None:
        self._url, self._ours, self._key, self._asked = httpx.URL(to.base_url.rstrip("/")), ours, key.encode(), asked
        self._auth = f"Bearer {to.api_key}".encode()
        fits = (
            self._url.scheme in ("http", "https") and to.api_key and to.api_key.isascii() and to.api_key.isprintable()
        )
        # Distill never gets the provider's key, whichever of its two schemes is written here
        if not fits or _place(self._url).startswith(_place(httpx.URL(ours.removesuffix("/v1")))):
            raise ValueError("The fallback needs the model provider's own address, not Distill's, and its key")

    def attach(self, client: Any) -> None:
        """Every request of a client goes through its `send`. This one always asks for a stream, because only then a
        connection that broke before the answer can be told from one that broke in it."""
        real = client.send

        def send(request: Any, **how: Any) -> Any:
            if (asked := self._asked(request)) is None or asked.partition("/")[0] in OWN:
                return real(request, **how)
            twice = _can_be_sent_twice(request)
            if (turn := self._turn(twice)) is not None:
                try:
                    r = real(request, **how | {"stream": True})
                except Exception as e:
                    if not self._is_away(e) or not twice:
                        raise
                else:
                    if not self._is_away(r, turn) or not twice:
                        try:
                            if not how.get("stream"):
                                r.read()
                            return r
                        except BaseException:
                            r.close()
                            raise
                    r.close()
            return real(self._instead(request, asked, twice), **how | {"auth": None})

        async def send_async(request: Any, **how: Any) -> Any:
            if (asked := self._asked(request)) is None or asked.partition("/")[0] in OWN:
                return await real(request, **how)
            twice = _can_be_sent_twice(request)
            if (turn := self._turn(twice)) is not None:
                try:
                    r = await real(request, **how | {"stream": True})
                except Exception as e:
                    if not self._is_away(e) or not twice:
                        raise
                else:
                    if not self._is_away(r, turn) or not twice:
                        try:
                            if not how.get("stream"):
                                await r.aread()
                            return r
                        except BaseException:
                            await r.aclose()
                            raise
                    await r.aclose()
            return await real(self._instead(request, asked, twice), **how | {"auth": None})

        client.send = send_async if hasattr(client, "aclose") else send

    def _instead(self, request: Any, asked: str, twice: bool) -> Any:
        """The same call for the provider, which hears nothing of Distill, neither whose call it is nor the key."""
        url = f"{self._url}/{asked}" + (f"?{query}" if (query := request.url.query.decode()) else "")
        headers = [(b"Host", self._url.netloc), (b"Authorization", self._auth)]
        for name, value in request.headers.raw:
            for_one = name.lower() in (b"host", b"authorization", b"cookie")
            if not (for_one or name.lower().startswith(b"x-distill-") or self._key in value):
                headers.append((name, value))
        body = {"content": request.content} if twice else {"stream": request.stream}
        return type(request)(
            request.method, url, headers=headers, extensions=request.extensions | {STRAIGHT: True}, **body
        )

    def _turn(self, twice: bool) -> bool | None:
        """Whether a call asks Distill: False when all is well, True for the one that finds out if it is back, None for
        those that go straight to the provider meanwhile."""
        with _lock:
            until = _away.get(self._ours)
            if until is None:
                return False
            if now() < until or not twice:
                return None
            _away[self._ours] = now() + AWAY_S
            return True

    def _is_away(self, heard: Any, found_out: bool = False) -> bool:
        """What came of asking Distill: an answer, or what went wrong. One of its headers is on every answer of its own,
        also on a bad one that it passes on."""
        if isinstance(heard, Exception):
            why, away = type(heard).__name__, type(heard).__name__ in UNREACHED
        else:
            marked = any(name.startswith("x-distill-") for name in heard.headers)
            why, away = heard.status_code, heard.status_code in (502, 503, 504) and not marked
        with _lock:
            known = self._ours in _away
            if away:
                _away[self._ours] = now() + AWAY_S
            elif found_out and not isinstance(heard, Exception):
                _away.pop(self._ours, None)
        if away and not known:
            warn(f"Distill can't be reached ({why}). Calls go straight to the model provider, and are not recorded")
        elif not away and found_out and known:
            warn("Distill can be reached again, and calls go through it")
        return away


def _place(url: httpx.URL) -> str:
    """Host, port and path. Port 80 and port 443 are the two doors of one server."""
    port = "" if url.port in (None, 80, 443) else f":{url.port}"
    return f"{url.host}{port}{url.path.rstrip('/')}/"


def _can_be_sent_twice(request: Any) -> bool:
    try:
        return request.content is not None
    except RuntimeError:  # it is still being made
        return False
