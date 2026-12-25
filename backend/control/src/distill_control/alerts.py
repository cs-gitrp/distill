"""Tells people when a rollout moves (S8). Sends to a Slack-style webhook, away from the request that caused it.

A message that can't be sent is logged and dropped: an alert must never hold up a rollback or a user's request.
"""

from __future__ import annotations

import logging
import threading

import httpx

from distill_control.rollout import Event, Stage

log = logging.getLogger(__name__)
TRIES, TIMEOUT_S = 3, 5.0


def words(slice_id: str, e: Event) -> str:
    if e.stage is Stage.ROLLED_BACK:
        return f"Rolled back {slice_id}: {e.why}. Every call goes to the original model again."
    if e.stage is Stage.PRODUCTION:
        return f"{slice_id} is live: the small model answers every call."
    return f"{slice_id}: the small model now answers {e.share:.0%} of the calls ({e.why})."


class Webhook:
    """`Rollout(tell=Webhook(url, slice_id))`. The address is a secret, so it is never logged."""

    def __init__(self, url: str, slice_id: str, pause_s: float = 1.0) -> None:
        self._url, self._slice, self._pause = url, slice_id, pause_s
        self._client = httpx.Client(timeout=TIMEOUT_S)  # made now: loading certificates can take seconds

    def __call__(self, e: Event) -> threading.Thread:
        t = threading.Thread(target=self._send, args=(words(self._slice, e),), name="alert", daemon=True)
        t.start()
        return t

    def _send(self, text: str) -> None:
        for n in range(TRIES):
            try:
                if self._client.post(self._url, json={"text": text}).is_success:
                    return
            except httpx.HTTPError:
                pass
            threading.Event().wait(self._pause * 2**n)
        log.error("an alert could not be sent after %d tries: %s", TRIES, text)
