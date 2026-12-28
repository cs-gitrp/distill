"""What a training job does before it learns from anybody's records (ADR-0022).

    ask = AskFirst("https://distill.example", key)
    plan = {"name": ..., "task": ..., "base": ..., "dataset": ..., "files": ..., "plan": ...}
    rows, ticket = ask.begin({"train": train, "dev": dev}, **plan)
    ...  # training, on `rows` only
    ask.ready(name, ticket, weights, serves_as)

Between making a training set and training on it somebody may have deleted their records. So the server is asked in the
last moment, and says which rows to leave out. No answer means no training: `NotAllowed` is not to be caught.

Only the standard library, because jobs copy this file.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Any

TRIES, TIMEOUT_S = 5, 60.0
Rows = Sequence[Mapping[str, Any]]
Send = Callable[[str, Mapping[str, str], bytes], tuple[int, bytes]]  # address, headers, body -> status, body


class NotAllowed(RuntimeError):
    """The server said no, or couldn't be asked."""


class _Stay(urllib.request.HTTPRedirectHandler):
    """The key is for this server and no other, and only this server may say that a record can be used."""

    def redirect_request(self, *_: Any) -> None:
        return None


def post(url: str, headers: Mapping[str, str], body: bytes) -> tuple[int, bytes]:
    to = urllib.parse.urlsplit(url)
    if to.scheme != "https" and (to.scheme, to.hostname) != ("http", "127.0.0.1"):
        raise NotAllowed("the ids of people's records only travel over https")
    asked = urllib.request.Request(url, body, dict(headers), method="POST")  # noqa: S310 - looked at above
    try:
        with urllib.request.build_opener(_Stay).open(asked, timeout=TIMEOUT_S) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class AskFirst:
    def __init__(self, url: str, key: str, send: Send = post, pause_s: float = 2.0) -> None:
        self._url, self._key, self._send, self._pause = url.rstrip("/"), key, send, pause_s

    def begin(self, parts: Mapping[str, Rows], **plan: str) -> tuple[dict[str, list[Mapping[str, Any]]], str]:
        """The rows that may be used, part by part, and the ticket that belongs to this training."""
        ids = {r["request_id"] for rows in parts.values() for r in rows}
        said = self._ask("/v1/registry", plan | {"records": sorted(ids)})
        try:
            leave_out, ticket = {str(i) for i in said["leave_out"]}, str(said["ticket"])
            fits = leave_out <= ids and said["learns_from"] == len(ids - leave_out)
        except (KeyError, TypeError) as e:
            raise NotAllowed("the server's answer makes no sense") from e
        if not fits:
            raise NotAllowed("the server's answer is about other records")
        return {part: [r for r in rows if r["request_id"] not in leave_out] for part, rows in parts.items()}, ticket

    def begin_made_up(self, **plan: str) -> str:
        """For data nobody real wrote: nothing to leave out, but the model is on the list."""
        return str(self._ask("/v1/registry", plan | {"made_up": True})["ticket"])

    def ready(self, name: str, ticket: str, weights: str, serves_as: str) -> None:
        said = {"ticket": ticket, "weights": weights, "serves_as": serves_as}
        self._ask(f"/v1/registry/{urllib.parse.quote(name, safe='')}/ready", said)

    def _ask(self, path: str, what: Mapping[str, Any]) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        why = ""
        for n in range(TRIES):
            if n:
                time.sleep(self._pause * 2 ** (n - 1))
            try:
                status, body = self._send(self._url + path, headers, json.dumps(what).encode())
                said = json.loads(body)
                if status == 200 and isinstance(said, dict):
                    return said
                why = f"{status}: {said['error']['message']}"
                if status < 500:
                    break
            except (OSError, ValueError, KeyError, TypeError) as e:
                why = type(e).__name__
        raise NotAllowed(f"{path} was not answered with a yes ({why})")
