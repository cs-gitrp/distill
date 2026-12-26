"""Asking the Distill server. Nothing else in this package sends anything, and this can only read and roll back: it has
no way to say start or approve, whoever asks and whichever key they bring."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import Any
from urllib.parse import quote, urlsplit

import anyio
import httpx
from mcp.server.mcpserver.exceptions import ToolError

from distill_mcp.words import one_line

CONNECT_S, WHOLE_S = 5.0, 30.0  # the second is for all of an answer, however slowly it comes
MOST_BYTES = 8_000_000
LOCAL = ("127.0.0.1", "localhost", "::1")
UNSURE = " It is not known whether the rollback happened. Look at list_slices, or ask again: twice does no harm."


class Refused(ToolError):
    """What the caller is told when it didn't work: always our own words, never an exception's. Those can hold a key."""


class NotLetIn(Refused):
    """The Distill server doesn't know the key, or it opens something else."""


class Distill:
    def __init__(self, url: str, transport: httpx.AsyncBaseTransport | None = None, whole_s: float = WHOLE_S) -> None:
        self._url, self._whole_s = url, whole_s
        # Everybody's questions go through this one client, so it may not remember anything: no cookies, and no
        # redirects, which would take a key somewhere else.
        no_cookies = CookieJar(DefaultCookiePolicy(allowed_domains=[]))
        timeout = httpx.Timeout(whole_s, connect=CONNECT_S)
        self.client = httpx.AsyncClient(
            transport=transport, timeout=timeout, cookies=no_cookies, follow_redirects=False
        )

    async def health(self) -> dict[str, Any]:
        return await self._send("GET", "/v1/health")

    async def let_in(self, which: str, key: str) -> None:
        """Raises when the server doesn't know this key. Whatever else is wrong there is no fault of the key's."""
        try:
            await (self.runs(key, {"limit": 1}) if which == "reading" else self.slices(key))
        except NotLetIn:
            raise
        except Refused:
            return

    async def slices(self, app_key: str) -> dict[str, Any]:
        return await self._send("GET", "/v1/slices", app_key)

    async def board(self, reading_key: str) -> dict[str, Any]:
        return await self._send("GET", "/v1/board", reading_key)

    async def runs(self, reading_key: str, asked: Mapping[str, str | int]) -> dict[str, Any]:
        return await self._send("GET", "/v1/runs", reading_key, params=asked)

    async def run(self, reading_key: str, run_id: str) -> dict[str, Any]:
        # an app chooses its own ids. Dots too: "/v1/runs/../slices" would be another question
        return await self._send("GET", "/v1/runs/" + quote(run_id, safe="").replace(".", "%2E"), reading_key)

    async def roll_back(self, app_key: str, what: Mapping[str, str | bool]) -> dict[str, Any]:
        return await self._send("POST", "/v1/slices/rollback", app_key, json=what)

    async def _send(self, method: str, path: str, key: str = "", **more: Any) -> dict[str, Any]:
        headers = {"Accept-Encoding": "identity"} | ({"Authorization": f"Bearer {key}"} if key else {})
        unsure = UNSURE if method == "POST" else ""
        body = bytearray()
        try:
            with anyio.fail_after(self._whole_s):
                async with self.client.stream(method, self._url + path, headers=headers, **more) as reply:
                    async for part in reply.aiter_bytes():
                        body += part
                        if len(body) > MOST_BYTES:
                            raise Refused(f"The Distill server's answer is too long to read here.{unsure}")
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
            raise Refused("The Distill server can't be reached, so nothing was asked or changed.") from None
        except (httpx.TimeoutException, TimeoutError):
            raise Refused(f"The Distill server did not answer within {self._whole_s:g} seconds.{unsure}") from None
        except httpx.HTTPError:
            raise Refused(f"The connection to the Distill server broke off.{unsure}") from None
        try:
            answer = json.loads(body)
        except (ValueError, RecursionError):
            answer = None
        if reply.status_code == 200 and isinstance(answer, dict):
            return answer
        why = answer.get("error") if isinstance(answer, dict) else None
        said = why.get("message") if isinstance(why, dict) else None
        if isinstance(said, str) and 400 <= reply.status_code < 600:
            said = one_line(said.replace(key, "...") if key else said)
            unsure = unsure if reply.status_code >= 500 else ""  # a refusal of its own changes nothing
            nobody_has_one = isinstance(why, dict) and why.get("code") == "no_reader"  # so this can't be one
            kind = NotLetIn if reply.status_code in (401, 403) or nobody_has_one else Refused
            raise kind(f"The Distill server refused ({reply.status_code}): {said}{unsure}")
        raise Refused(f"The Distill server answered {reply.status_code} with something that can't be read.{unsure}")


def address(url: str) -> str:
    """The Distill server's address, or a ValueError that says what is wrong with it."""
    try:
        parts = urlsplit(url.strip())
        host = parts.hostname or ""
        _ = parts.port  # raises for one that is no number
    except ValueError:
        raise ValueError("DISTILL_URL is not an address") from None
    if parts.scheme not in ("http", "https") or not host or parts.query or parts.fragment:
        raise ValueError("DISTILL_URL has to look like https://distill.example.com")
    if parts.username is not None or parts.password is not None:
        raise ValueError("DISTILL_URL must not hold a name or password")
    # over http only to this machine or a name without a dot, which a network of one's own gives. Not to a bare number:
    # http://134744072 is 8.8.8.8
    if parts.scheme == "http" and host not in LOCAL and not re.fullmatch("[a-z][a-z0-9_-]*", host):
        raise ValueError("DISTILL_URL has to be https: over http the keys could be read on the way")
    return url.strip().rstrip("/")
