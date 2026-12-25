"""Reads the JSON object in a model's reply the way an app does: anything around it is ignored.

One reader for training rows, scores and the check on live answers. If they read differently, a model could pass its
exam and then be stopped in front of people for a code fence nobody minds.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any


def read_object(text: str) -> dict[str, Any] | None:
    """The first JSON object in the text, or None."""
    start = text.find("{")
    if start < 0:
        return None
    try:
        found, _ = json.JSONDecoder().raw_decode(text, start)
    except (ValueError, RecursionError):
        return None
    return found if isinstance(found, dict) else None


def fits(text: str, reads: Mapping[str, Any]) -> bool:
    """Whether a reply holds everything the app takes from it. `reads` names each field and what it must be:
    `{"text": [3, 400]}` (that many letters, without the space around them) or `"yes_or_no"`."""
    found = read_object(text)
    return found is not None and all(_is(found.get(name), kind) for name, kind in reads.items())


def _is(value: Any, kind: Any) -> bool:
    if kind == "yes_or_no":
        return isinstance(value, bool)
    least, most = kind["text"]
    return isinstance(value, str) and least <= len(value.strip()) <= most


def check_reads(reads: Any) -> dict[str, Any]:
    """The same `reads`, or a ValueError: a mistake here would let every reply through, or none."""
    if not isinstance(reads, dict) or not reads:
        raise ValueError("a slice needs what its app reads from a reply, or no reply could be checked")
    for name, kind in reads.items():
        span = kind.get("text") if isinstance(kind, dict) and len(kind) == 1 else None
        if kind != "yes_or_no" and not (isinstance(span, list) and len(span) == 2 and 1 <= span[0] <= span[1]):
            raise ValueError(f"{name}: unknown kind {kind!r}")
    return reads
