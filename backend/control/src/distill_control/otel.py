"""OpenTelemetry's names for a model call, all in this file, because they still change.

Read on 26 Dec 2026, both of status "development":

- GenAI semantic conventions v0.1.0 (21 Nov 2026), docs/gen-ai/client-inference.md and model/gen-ai/*.json
  https://github.com/open-telemetry/semantic-conventions-genai/tree/v0.1.0
- `user.id`, and the older `enduser.id`: semantic conventions v1.45.0, docs/registry/attributes
  https://github.com/open-telemetry/semantic-conventions/tree/v1.45.0

How spans are written as JSON: https://opentelemetry.io/docs/specs/otlp/#json-protobuf-encoding

There is no convention for which documents an answer used, for a run that isn't one trace, or for a private
conversation. Those have names of our own: `distill.sources`, `distill.run_id`, `distill.task` and `distill.private`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from typing import Any

MODEL_CALLS = ("chat", "generate_content", "text_completion")  # of gen_ai.operation.name
SETTINGS = {
    "gen_ai.request.model": "model",
    "gen_ai.request.temperature": "temperature",
    "gen_ai.request.top_p": "top_p",
    "gen_ai.request.max_tokens": "max_tokens",
    "gen_ai.request.seed": "seed",
    "gen_ai.request.stop_sequences": "stop",
    "gen_ai.request.stream": "stream",
    "gen_ai.request.reasoning.level": "reasoning_effort",
}
FINISHED = {"tool_call": "tool_calls"}  # the others are called the same in a chat completion
FAILED = 2  # a span's status code
CUT_SHORT = {"error", "interrupted"}  # reasons to stop that aren't the end of an answer
SHOWN = {"image": "image_url", "audio": "input_audio"}


class Unclear(ValueError):
    """A span that says two things, or has lost some of what it said."""


def model_calls(payload: Any) -> Iterator[dict[str, Any] | Unclear | None]:
    """Every span as a line of `/v1/ingest/jsonl`, or None when it isn't a model call. A line without `messages` in its
    request comes from a span without content. Raises when this isn't an export of spans at all."""
    for resource in payload.get("resourceSpans", []):
        for scope in resource.get("scopeSpans", []):
            for span in scope.get("spans", []):
                try:
                    yield _line(span, resource.get("resource") or {})
                except Unclear as e:
                    yield e
                except (AttributeError, KeyError, TypeError, ValueError, OverflowError, RecursionError):
                    yield Unclear("not a span as OTLP describes it")


def _line(span: Mapping[str, Any], resource: Mapping[str, Any]) -> dict[str, Any] | None:
    around = _attributes(resource.get("attributes", []))
    said = around | _attributes(span.get("attributes", []))
    if said.get("gen_ai.operation.name") not in MODEL_CALLS:
        return None
    if span.get("droppedAttributesCount"):  # one of them may have said that the conversation is private
        raise Unclear("some of its attributes were dropped before it got here")
    started, ended = int(span["startTimeUnixNano"]), int(span.get("endTimeUnixNano") or 0)
    failed = (span.get("status") or {}).get("code") == FAILED or "error.type" in said
    error = str(said.get("error.type"))
    asked, answered = (_content(said.get(f"gen_ai.{side}.messages")) for side in ("input", "output"))
    reasons = said.get("gen_ai.response.finish_reasons") or []
    ended_by = [m.get("finish_reason") or (reasons[n] if n < len(reasons) else None) for n, m in enumerate(answered)]
    line = {
        "id": f"{span['traceId']}:{span['spanId']}".lower(),
        "at": started / 1e9,
        "total_ms": (ended - started) / 1e6 if ended else None,
        "status": int(error) if re.fullmatch("[45][0-9][0-9]", error) else 200,
        "completed": not failed and not CUT_SHORT.intersection([*ended_by, *reasons]),
        "run": said.get("distill.run_id") or span["traceId"].lower(),
        "task": said.get("distill.task") or said.get("gen_ai.prompt.name"),
        "user": said.get("user.id") or said.get("enduser.id"),
        "conversation": said.get("gen_ai.conversation.id"),
        "sources": said.get("distill.sources"),
        "private": around.get("distill.private") or said.get("distill.private"),
        "request": {ours: said[theirs] for theirs, ours in SETTINGS.items() if said.get(theirs) is not None},
        "response": {
            "usage": {
                "prompt_tokens": said.get("gen_ai.usage.input_tokens"),
                "completion_tokens": said.get("gen_ai.usage.output_tokens"),
            }
        },
    }
    if asked and answered:
        rules = _content(said.get("gen_ai.system_instructions"))
        before = [{"role": "system", "content": _text(rules)}] if rules else []
        line["request"]["messages"] = [*before, *(m for each in asked for m in _messages(each))]
        if tools := _content(said.get("gen_ai.tool.definitions")):
            line["request"]["tools"] = [_tool(t) for t in tools]
        line["response"]["choices"] = [
            {"message": _message("assistant", m["parts"]), "finish_reason": FINISHED.get(str(why), why)}
            for m, why in zip(answered, ended_by, strict=True)
        ]
    return line


def _attributes(pairs: list[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pair in pairs:
        if pair["key"] in out:
            raise Unclear("the same attribute twice")
        out[pair["key"]] = _value(pair.get("value") or {})
    return out


def _value(v: Mapping[str, Any]) -> Any:
    if "intValue" in v:
        return int(v["intValue"])  # written as text, since JSON's numbers are too short for it
    if "arrayValue" in v:
        return [_value(x) for x in v["arrayValue"].get("values", [])]
    if "kvlistValue" in v:
        return _attributes(v["kvlistValue"].get("values", []))
    return next((v[k] for k in ("stringValue", "boolValue", "doubleValue") if k in v), None)


def _content(value: Any) -> list[Any]:
    """Messages are structured. Libraries from before that was possible send them as JSON in a text, and one that was
    cut to a length can't be read any more: then the span is one without content."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    return value if isinstance(value, list) and all(isinstance(x, dict) for x in value) else []


def _messages(m: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """One message, or one for each result when it brings back what several tools said."""
    parts = m["parts"]
    for p in parts:
        if p["type"] == "tool_call_response":
            yield {"role": "tool", "tool_call_id": p.get("id"), "content": _as_text(p.get("response"))}
    rest = [p for p in parts if p["type"] != "tool_call_response"]
    if rest or not parts:
        yield _message(m["role"], rest)


def _message(role: str, parts: list[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"role": role}
    calls = [p for p in parts if p["type"] == "tool_call"]
    thoughts = [p["content"] for p in parts if p["type"] == "reasoning"]
    said = [p for p in parts if p["type"] not in ("tool_call", "reasoning")]
    out["content"] = _text(said) if said else None
    if thoughts:
        out["reasoning"] = "\n".join(thoughts)
    if calls:
        out["tool_calls"] = [
            {
                "id": c.get("id"),
                "type": "function",
                "function": {"name": c["name"], "arguments": _as_text(c.get("arguments") or {})},
            }
            for c in calls
        ]
    return out


def _text(parts: list[Mapping[str, Any]]) -> str | list[dict[str, Any]]:
    """Text as it is. Of a picture, a file or anything else only that it was there: nobody can look inside to scrub."""
    if len(parts) == 1 and parts[0]["type"] == "text":
        return str(parts[0]["content"])
    return [
        {"type": "text", "text": p["content"]}
        if p["type"] == "text"
        else {"type": SHOWN.get(str(p.get("modality")), "file" if p["type"] == "file" else "other")}
        for p in parts
    ]


def _tool(t: Mapping[str, Any]) -> dict[str, Any]:
    about = {k: t[k] for k in ("name", "description", "parameters") if t.get(k) is not None}
    return {"type": "function", "function": about} if t.get("type") == "function" else {"type": t.get("type")}


def _as_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
