"""Turns a Langfuse export into lines for `python -m distill_sdk import`, on this machine; nothing is sent.

Reads JSON and JSONL as Langfuse writes them: from the export button of a table, from "Download JSON" of a trace, from
the blob storage export (`observations_v2/`, or the older `observations/` with `traces/` beside it) and from the API.
Field names as read on 26 Dec 2026:

- https://langfuse.com/docs/api-and-data-platform/features/export-to-blob-storage (snake_case, times in UTC without
  saying so)
- `ObservationV2` in https://cloud.langfuse.com/generated/api/openapi.yml (camelCase)

Only what is in the export ends up in a line. Langfuse doesn't record why an answer ended, or which documents it used.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SETTINGS = ("temperature", "top_p", "max_tokens", "max_completion_tokens", "seed", "reasoning_effort")
UNNAMED = "OpenAI-generation"  # what Langfuse calls a call to which the app gave no name
NOT_RECORDED = "not_recorded"

Row = dict[str, Any]


class Lacking(ValueError):
    """Why an observation can't be turned."""


@dataclass(slots=True)
class Report:
    calls: int = 0
    others: int = 0  # spans, tools, events
    lacking: Counter[str] = field(default_factory=Counter)
    without: Counter[str] = field(default_factory=Counter)
    rewritten: int = 0

    def __str__(self) -> str:
        out = [f"{self.calls:,} calls turned into lines"]
        out += [f"  {n:,} calls left out: {why}" for why, n in self.lacking.most_common()]
        if self.others:
            out.append(f"  {self.others:,} other observations (spans, tools, events) are no model calls")
        out += [f"  {n:,} of the lines name no {what}" for what, n in self.without.most_common()]
        if self.rewritten:
            out.append(f"  {self.rewritten:,} answers were exported as data, so the spacing of their text may differ")
        if self.calls:
            out += [
                "Langfuse does not record which documents an answer used. Where an app is set up to keep text only if",
                'it can be deleted again, add `sources` to each line: a list of ids, or "none". Without it Distill',
                "keeps counts only.",
                f'It does not record why an answer ended either: such lines say "{NOT_RECORDED}".',
                "Scores are not brought along.",
            ]
        return "\n".join(out)


def turned(paths: Iterable[Path], report: Report) -> Iterator[Row]:
    """The lines, one for each model call in these files. `report` is complete when the last one is out."""
    paths = list(paths)
    whose: dict[str, tuple[Any, Any]] = {}  # trace -> user and session; older exports say it only there
    for row in _rows(paths):
        if not _pick(row, "traceId", "trace_id") and (trace := _pick(row, "id")):
            whose[str(trace)] = _pick(row, "userId", "user_id"), _pick(row, "sessionId", "session_id")
    for row in _rows(paths):
        if not _pick(row, "traceId", "trace_id"):
            continue
        if _pick(row, "type") != "GENERATION":
            report.others += 1
            continue
        try:
            line = _line(row, whose, report)
        except Lacking as e:
            report.lacking[str(e)] += 1
            continue
        report.calls += 1
        report.without.update(what for what in ("user", "conversation") if what not in line)
        yield line


def _rows(paths: Iterable[Path]) -> Iterator[Row]:
    for path in paths:
        with path.open(encoding="utf-8-sig") as f:
            first = _parsed(f.readline())
            if isinstance(first, dict):  # one object on each line
                yield from _unpacked(first)
                for text in f:
                    yield from _unpacked(_parsed(text))
            else:
                f.seek(0)
                yield from _unpacked(json.load(f))


def _unpacked(node: Any) -> Iterator[Row]:
    if isinstance(node, list):
        for each in node:
            yield from _unpacked(each)
    elif isinstance(node, dict):
        inside = [node[k] for k in ("data", "trace", "traces", "observations") if isinstance(node.get(k), dict | list)]
        if inside and "input" in node and "type" in node:  # an observation, whatever else it is called
            inside = []
        for each in inside:
            yield from _unpacked(each)
        if "id" in node:
            yield node


def _line(row: Row, whose: dict[str, tuple[Any, Any]], report: Report) -> Row:
    if _pick(row, "level") == "ERROR":
        raise Lacking("they failed, and the export does not say how")
    trace, started = str(_pick(row, "traceId", "trace_id")), _time(_pick(row, "startTime", "start_time"))
    if started is None:
        raise Lacking("they do not say when they were made")
    usage = _usage(row)
    settings = _settings(_parsed(_pick(row, "modelParameters", "model_parameters")))
    request = _request(_pick(row, "input"))
    message, choices, as_data = _reply(_pick(row, "output"))
    if not choices:
        most = settings.get("max_tokens") or settings.get("max_completion_tokens") or math.inf
        why = "length" if usage.get("completion_tokens", 0) >= most else NOT_RECORDED
        choices = [{"message": message, "finish_reason": "tool_calls" if message.get("tool_calls") else why}]
    report.rewritten += as_data
    named = _pick(row, "providedModelName", "provided_model_name", "model")
    ended = _time(_pick(row, "endTime", "end_time"))
    user, session = whose.get(trace, (None, None))
    name = _pick(row, "name")
    line = {
        "id": _pick(row, "id"),
        "at": started.isoformat(),
        "request": ({"model": named} if named else {}) | settings | request,
        "response": {"choices": choices, "usage": usage},
        "run": trace,
        "task": name if name != UNNAMED else _pick(row, "promptName", "prompt_name"),
        "user": _pick(row, "userId", "user_id") or user,
        "conversation": _pick(row, "sessionId", "session_id") or session,
        "total_ms": (ended - started).total_seconds() * 1000 if ended and ended >= started else None,
    }
    return {k: v for k, v in line.items() if v is not None}


def _request(said: Any) -> Row:
    if said is None:
        raise Lacking("their input is not in the export")
    said = _parsed(said)
    tools = said.get("tools") if isinstance(said, dict) else None
    messages = said.get("messages") if isinstance(said, dict) else said
    if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) and "role" in m for m in messages):
        raise Lacking("their input is not a list of chat messages")
    return {"messages": messages} | ({"tools": tools} if tools else {})


def _reply(said: Any) -> tuple[Row, list[Row], bool]:
    """The message, or the choices when there are several or they are complete; and whether its text had to be written
    out again from data."""
    if said is None:
        raise Lacking("their output is not in the export")
    data = _parsed(said)
    if isinstance(data, dict) and isinstance(data.get("choices"), list) and data["choices"]:
        return {}, data["choices"], False
    if isinstance(data, list) and data and all(_is_message(m) for m in data):
        if len(data) > 1:
            return {}, [{"message": m, "finish_reason": NOT_RECORDED} for m in data], False
        data = data[0]
    if _is_message(data):
        return {"role": "assistant"} | {k: v for k, v in data.items() if v is not None}, [], False
    if isinstance(said, str):
        return {"role": "assistant", "content": said}, [], False
    return {"role": "assistant", "content": json.dumps(said, ensure_ascii=False)}, [], True


def _is_message(said: Any) -> bool:
    return isinstance(said, dict) and "role" in said and ("content" in said or "tool_calls" in said)


def _usage(row: Row) -> Row:
    """Cached and other special tokens stand beside the plain ones there, not in them."""
    said = _parsed(_pick(row, "usageDetails", "usage_details", "usage"))
    counts = {k: n for k, n in said.items() if isinstance(n, int)} if isinstance(said, dict) else {}
    out = {}
    for ours, theirs in (("prompt_tokens", "input"), ("completion_tokens", "output")):
        if parts := [n for k, n in counts.items() if theirs in k.lower()]:
            out[ours] = sum(parts)
    return out


def _settings(said: Any) -> Row:
    out: Row = {}
    for name in SETTINGS if isinstance(said, dict) else ():
        value = said.get(name)
        if name == "reasoning_effort":
            if isinstance(value, str):
                out[name] = value
        elif isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value):
            out[name] = value
    return out


def _time(said: Any) -> datetime | None:
    try:
        at = datetime.fromisoformat(said)
    except (TypeError, ValueError):
        return None
    return at if at.tzinfo else at.replace(tzinfo=UTC)


def _pick(row: Row, *names: str) -> Any:
    """Under whichever of these names the export has it. An empty text is how some exports write "nothing"."""
    return next((row[n] for n in names if row.get(n) not in (None, "")), None)


def _parsed(said: Any) -> Any:
    """What a text holds when it is JSON, or the thing itself."""
    if not isinstance(said, str):
        return said
    try:
        return json.loads(said)
    except (ValueError, RecursionError):
        return said
