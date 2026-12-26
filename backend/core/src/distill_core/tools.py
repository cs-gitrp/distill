"""The tools a request offers, however odd the request is: what an app sent is recorded before anybody checks it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def offered(request: Mapping[str, Any]) -> dict[str, str]:
    """By name, with what the app says they do. One that has no name is there as an empty one."""
    found: dict[str, str] = {}
    listed = [t.get("function") if isinstance(t, dict) else None for t in _list(request.get("tools"))]
    for f in listed + _list(request.get("functions")):  # `functions` is what they were called before 2024
        name, does = (f.get("name"), f.get("description")) if isinstance(f, dict) else (None, None)
        found[name if isinstance(name, str) else ""] = does if isinstance(does, str) else ""
    return found


def _list(what: Any) -> list[Any]:
    return what if isinstance(what, list) else []
