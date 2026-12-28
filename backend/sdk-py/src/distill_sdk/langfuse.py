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

NUMBERS = ("temperature", "top_p", "max_tokens", "max_completion_tokens", "seed")
OTHERS = {"reasoning_effort": str, "response_format": dict, "tool_choice": str | dict}
REPLY = {"role", "content", "tool_calls", "function_call", "refusal", "reasoning", "reasoning_content", "annotations"}
UNNAMED = "OpenAI-generation"  # what Langfuse calls a call to which the app gave no name
NOT_RECORDED = "not_recorded"

Row = dict[str, Any]


class Lacking(ValueError):
    """Why an observation can't be turned."""


class NoExport(ValueError):
    """Nothing in these files can be read."""


@dataclass(slots=True)
class Report:
    calls: int = 0
    others: int = 0  # spans, tools, events
    lacking: Counter[str] = field(default_factory=Counter)
    without: Counter[str] = field(default_factory=Counter)
    uncounted: int = 0
    rewritten: int = 0
    unreadable: dict[Path, list[int]] = field(default_factory=dict)  # which lines of which file

    def __str__(self) -> str:
        out = [f"{self.calls:,} calls turned into lines"]
        for path, lines in self.unreadable.items():
            some = ", ".join(map(str, lines[:10])) + (", ..." if len(lines) > 10 else "")
            out.append(f"  {len(lines):,} lines of {path.name} can't be read, and are left out (line {some})")
        out += [f"  {n:,} calls left out: {why}" for why, n in self.lacking.most_common()]
        if self.others:
            out.append(f"  {self.others:,} other observations (spans, tools, events) are no model calls")
        out += [f"  {n:,} of the lines name no {what}" for what, n in self.without.most_common()]
        if self.uncounted:
            out.append(f"  {self.uncounted:,} of the lines do not say how many tokens they took")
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
    """The lines, one for each model call in these files. `report` is complete when the last one is out. Raises
    `NoExport` before the first one when nothing can be read."""
    paths = list(paths)
    whose: dict[str, tuple[Any, Any]] = {}  # trace -> user and session; older exports say it only there
    for row in _rows(paths, report):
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
        report.uncounted += len(line["response"]["usage"]) < 2
        yield line


def _rows(paths: Iterable[Path], report: Report | None = None) -> Iterator[Row]:
    """Everything that can be read. `report` hears of the rest."""
    some = False
    for path in paths:
        lost = []
        for n, node in _nodes(path):
            if isinstance(node, dict | list):
                some = True
                yield from _unpacked(node)
            else:
                lost.append(n)
        if lost and report:
            report.unreadable[path] = lost
    if not some:
        raise NoExport


def _nodes(path: Path) -> Iterator[tuple[int, Any]]:
    """With their line: the whole file when it is one piece of JSON, or else what is on each line. None is a line that
    can't be read, such as the last one of a download that broke off."""
    with path.open("rb") as f:
        if not isinstance(_json(f.readline()), dict):
            f.seek(0)
            if (whole := _json(f.read())) is not None:
                yield 1, whole
                return
        f.seek(0)
        for n, line in enumerate(f, 1):
            if line.strip():
                yield n, _json(line)


def _json(raw: bytes) -> Any:
    try:
        return json.loads(raw.decode("utf-8-sig"))
    except (ValueError, RecursionError):
        return None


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
    request = _settings(_parsed(_pick(row, "modelParameters", "model_parameters"))) | _request(_pick(row, "input"))
    message, choices, as_data = _reply(_pick(row, "output"))
    if not choices:
        most = request.get("max_tokens") or request.get("max_completion_tokens") or math.inf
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
        "request": ({"model": named} if named else {}) | request,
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
    asked = said if isinstance(said, dict) else {"messages": said}
    tools, messages, old = asked.get("tools"), asked.get("messages"), asked.get("functions")
    if not tools and isinstance(old, list):  # from before there were tools
        tools = [{"type": "function", "function": f} for f in old]
    if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) and "role" in m for m in messages):
        raise Lacking("their input is not a list of chat messages")
    return _settings(asked) | {"messages": messages} | ({"tools": tools} if tools else {})


def _reply(said: Any) -> tuple[Row, list[Row], bool]:
    """The message, or the choices when there are several or they are complete; and whether its text had to be written
    out again from data."""
    if said is None:
        raise Lacking("their output is not in the export")
    data = _parsed(said)
    if isinstance(data, dict) and isinstance(data.get("choices"), list) and data["choices"]:
        return {}, [_choice(c) for c in data["choices"]], False
    if isinstance(data, list) and data and all(_is_message(m) for m in data):
        if len(data) > 1:
            return {}, [{"message": _message(m), "finish_reason": NOT_RECORDED} for m in data], False
        data = data[0]
    if _is_message(data):
        return _message(data), [], False
    if isinstance(said, str):
        return {"role": "assistant", "content": said}, [], False
    return {"role": "assistant", "content": json.dumps(said, ensure_ascii=False)}, [], True


def _is_message(said: Any) -> bool:
    """Some exports leave the role out. Without one, an answer that is data of the app's own must not pass for it."""
    return (
        isinstance(said, dict)
        and not said.keys().isdisjoint(("content", "tool_calls", "function_call"))
        and ("role" in said or said.keys() <= REPLY)
    )


def _message(said: Row) -> Row:
    out = {"role": "assistant"} | {k: v for k, v in said.items() if v is not None}
    if (old := out.pop("function_call", None)) and "tool_calls" not in out:
        out["tool_calls"] = [{"id": "call_1", "type": "function", "function": old}]  # it had no id
    return out


def _choice(said: Any) -> Any:
    if not isinstance(said, dict) or not isinstance(said.get("message"), dict):
        return said
    why = said.get("finish_reason")
    return said | {
        "message": _message(said["message"]),
        "finish_reason": "tool_calls" if why == "function_call" else why,
    }


def _usage(row: Row) -> Row:
    """From the first place that has a count: exports of each age have it in another one, and some of them are empty."""
    places = [_parsed(row.get(k)) for k in ("usageDetails", "usage_details", "usage")]
    places = [p for p in places if isinstance(p, dict) and p.get("unit") in (None, "", "TOKENS")]  # not CHARACTERS
    flat = {k: n for k, n in row.items() if k.lower().endswith("tokens")}  # beside the `input` and `output` texts
    out = {}
    for ours, camel, theirs in (
        ("prompt_tokens", "promptTokens", "input"),
        ("completion_tokens", "completionTokens", "output"),
    ):
        for place in (*places, flat):
            counts = {k: n for k, raw in place.items() if (n := _count(raw)) is not None}
            # Langfuse's own names: cached and other special tokens stand beside the plain ones, not in them
            parts = [n for k, n in counts.items() if theirs in k.lower() and "cost" not in k.lower()]
            if parts or ours in counts or camel in counts:
                out[ours] = sum(parts) if parts else counts.get(ours, counts.get(camel, 0))
                break
    return out


def _count(raw: Any) -> int | None:
    """Some databases write large numbers as text, and some tools write every number as 60.0."""
    try:
        n = -1 if isinstance(raw, bool) else int(raw)
        return n if n >= 0 and n == float(raw) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _settings(said: Any) -> Row:
    out: Row = {}
    for name in (*NUMBERS, *OTHERS) if isinstance(said, dict) else ():
        value = said.get(name)
        if name in OTHERS:
            if (value := _parsed(value)) and isinstance(value, OTHERS[name]):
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
