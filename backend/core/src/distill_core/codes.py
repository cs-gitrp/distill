"""Codes instead of names: every id that points at a person or their things is stored as a keyed hash.

A run's id is the exception: it is kept as the app sent it, so an app must send a random one that says nothing.
"""

from __future__ import annotations

import hashlib
import hmac


class Coder:
    """Turns a raw id into a stable code. Without the key a code can't be matched to a guessed id."""

    def __init__(self, key: bytes) -> None:
        if len(key) < 32:
            raise ValueError("the coding key must be at least 32 bytes")
        self._key = key

    def code(self, kind: str, tenant: str, raw: str) -> str:
        # kind and tenant are part of the input, so the same id never gives the same code in two places
        message = "\x1f".join((kind, tenant, raw)).encode()
        return hmac.new(self._key, message, hashlib.sha256).hexdigest()[:32]
