"""Deletes what Distill keeps about somebody. The one thing here that raises: a deletion that got lost in silence would
be a promise to a person that nobody keeps."""

from __future__ import annotations

import time
from time import monotonic

import httpx

from distill_sdk.runs import NoIds, id_of

PAUSES_S = (0.5, 2.0)  # before a deletion that didn't get through is tried again
CONNECT_S = 10.0  # the longest that a try waits for a connection, as in Node
# Windows needs 2 s to see that a port of the same machine is closed, and as long again for the second address of
# "localhost". Whoever is there answers in a millisecond
CONNECT_HERE_S = 0.3


class NotForgotten(Exception):
    """Nobody said that it was deleted, so it may still be there. Keep the id and ask again later."""


def forget(base_url: str, key: str, about: dict[str, object], end: float, once: bool = False) -> int:
    """Asks up to three times, and not after `end`. `once` is for when Distill is known to be away: it may be back, so
    it is asked, but the app hears sooner that nobody answered."""
    named = {kind: one for kind, one in about.items() if one is not None}
    if len(named) != 1:  # with two, does it mean this chat of this user, or both? And None is a mistake, not nobody
        raise TypeError("`forget` takes one of user, conversation, source and run, and it can't be None")
    [(kind, raw)] = named.items()
    try:
        # spelled as in the headers of a run, where the records got it from
        body = {"kind": kind, "id": raw if kind == "run" and isinstance(raw, str) else id_of(kind, raw)}
    except NoIds as e:
        raise TypeError(str(e)) from None
    if not body["id"]:
        raise TypeError(f"`{kind}` is empty")
    url, trouble = httpx.URL(f"{base_url}/forget"), ""
    with httpx.Client(headers={"Authorization": f"Bearer {key}"}) as http:
        for pause in (0.0,) if once else (0.0, *PAUSES_S):
            if pause and monotonic() + pause >= end:
                break
            time.sleep(pause)
            try:
                r = http.post(url, json=body, timeout=_until(end, url))
                if (safer := https_of(url, r)) is not None:
                    url, r = safer, http.post(safer, json=body, timeout=_until(end, safer))
            except httpx.HTTPError as e:
                trouble = type(e).__name__
                continue
            if r.status_code == 200:
                return _removed(r)
            trouble = f"{r.status_code}: {r.text[:200]}"
            if r.status_code != 429 and r.status_code < 500:
                break
    raise NotForgotten(f"Distill did not delete it ({trouble})")


def _until(end: float, url: httpx.URL) -> httpx.Timeout:
    left = max(0.001, end - monotonic())
    here = url.host in ("localhost", "127.0.0.1", "::1")
    return httpx.Timeout(left, connect=min(left, CONNECT_HERE_S if here else CONNECT_S))


def https_of(url: httpx.URL, r: httpx.Response) -> httpx.URL | None:
    """Where a server sends us from its http address to its own https one. It may have the key there too. Any other host
    may not, and another path is a page to sign in, or the like."""
    if url.scheme != "http" or r.status_code not in (301, 302, 307, 308) or "location" not in r.headers:
        return None
    try:
        to = url.join(r.headers["location"])
    except httpx.InvalidURL:
        return None
    return to if to.scheme == "https" and (to.host, to.raw_path) == (url.host, url.raw_path) else None


def _removed(r: httpx.Response) -> int:
    try:
        return int(r.json()["removed"])
    except (ValueError, TypeError, KeyError):  # a page to sign in says 200 as well
        raise NotForgotten("something answered in Distill's place, so nothing was deleted") from None
