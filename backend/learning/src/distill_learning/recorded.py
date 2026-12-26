"""Reads calls the traffic job wrote to a file back into the events the gateway made."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from distill_core.events import CaptureEvent, Keep, Links


def event(row: dict[str, Any]) -> CaptureEvent:
    known = {k: v for k, v in row.items() if k in CaptureEvent.__dataclass_fields__}
    links = row.get("links") or {}
    known["links"] = Links(links.get("user"), links.get("conversation"), tuple(links.get("sources") or ()))
    known["keep"] = Keep(row["keep"])
    for k in ("request_body", "response_body"):
        known[k] = None if row.get(k) is None else row[k].encode()
    known["usage_tail"] = (row.get("usage_tail") or "").encode()
    return CaptureEvent(**known)


def events(path: Path) -> Iterator[CaptureEvent]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield event(json.loads(line))
