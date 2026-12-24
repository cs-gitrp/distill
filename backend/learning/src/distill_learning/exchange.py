"""One chat request and its reply in a single plain shape, whether the reply was streamed or not.

Only fields listed here survive. Anything a provider adds later stays out until someone has looked at it.
"""

from __future__ import annotations

import json
from typing import Any

REQUEST = (
    "model", "messages", "tools", "tool_choice", "parallel_tool_calls", "response_format", "temperature", "top_p",
    "max_tokens", "max_completion_tokens", "stop", "seed", "reasoning_effort",
)  # fmt: skip
MESSAGE = ("role", "content", "name", "tool_calls", "tool_call_id", "refusal", "reasoning", "reasoning_content")
TEXT_PARTS = ("content", "refusal", "reasoning", "reasoning_content")


class Unreadable(ValueError):
    """Not a chat exchange we understand, so nothing of it is kept."""


def _message(m: Any) -> dict[str, Any]:
    if not isinstance(m, dict) or not isinstance(m.get("role"), str):
        raise Unreadable("message without a role")
    out = {k: m[k] for k in MESSAGE if m.get(k) is not None}
    if isinstance(out.get("content"), list):
        out["content"] = [_part(p) for p in out["content"]]
    elif not isinstance(out.get("content", ""), str):
        raise Unreadable("message content of an unknown type")
    if "tool_calls" in out:
        out["tool_calls"] = [_tool_call(c) for c in out["tool_calls"]]
    return out


def _part(p: Any) -> dict[str, Any]:
    if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str):
        return {"type": "text", "text": p["text"]}
    kind = p.get("type") if isinstance(p, dict) else None
    # a picture, recording or file can show anything, and we can't look inside
    return {"type": "text", "text": f"[{kind if kind in ('image_url', 'input_audio', 'file') else 'attachment'}]"}


def _tool_call(c: Any) -> dict[str, Any]:
    f = c.get("function") if isinstance(c, dict) else None
    if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not isinstance(f.get("arguments", ""), str):
        raise Unreadable("tool call of an unknown shape")
    call = {"id": c.get("id"), "type": "function"}
    return call | {"function": {"name": f["name"], "arguments": f.get("arguments", "")}}


def read_request(body: bytes) -> dict[str, Any]:
    try:
        data = json.loads(body)
    except ValueError as e:
        raise Unreadable("request is not JSON") from e
    if not isinstance(data, dict) or not isinstance(data.get("messages"), list) or not data["messages"]:
        raise Unreadable("request without messages")
    out = {k: data[k] for k in REQUEST if data.get(k) is not None}
    out["messages"] = [_message(m) for m in data["messages"]]
    return out


def read_reply(body: bytes) -> dict[str, Any]:
    text = body.decode("utf-8", errors="strict") if body else ""
    if text.lstrip().startswith("{"):
        try:
            choices = json.loads(text).get("choices")
        except ValueError as e:
            raise Unreadable("reply is not JSON") from e
    else:
        choices = _joined(text)
    if not choices or not all(isinstance(c, dict) and c.get("finish_reason") for c in choices):
        raise Unreadable("reply without a finished answer")
    return {
        "choices": [
            {"message": _message({"role": "assistant"} | c["message"]), "finish_reason": c["finish_reason"]}
            for c in choices
        ]
    }


def _joined(text: str) -> list[dict[str, Any]]:
    """Put a streamed reply back together: a detail split over two pieces must be seen whole."""
    choices: dict[int, dict[str, Any]] = {}
    for line in text.splitlines():
        if not line.startswith("data:") or (data := line[5:].strip()) in ("", "[DONE]"):
            continue
        try:
            chunk = json.loads(data)
        except ValueError as e:
            raise Unreadable("a piece of the stream is not JSON") from e
        if not isinstance(chunk, dict) or chunk.get("error"):
            raise Unreadable("the stream reports an error")
        for c in chunk.get("choices") or []:
            whole = choices.setdefault(c.get("index", 0), {"message": {}, "finish_reason": None, "calls": {}})
            whole["finish_reason"] = c.get("finish_reason") or whole["finish_reason"]
            delta = c.get("delta") or {}
            for k in TEXT_PARTS:
                if isinstance(delta.get(k), str):
                    whole["message"][k] = whole["message"].get(k, "") + delta[k]
            for call in delta.get("tool_calls") or []:
                at = whole["calls"].setdefault(
                    call.get("index", 0), {"id": None, "function": {"name": "", "arguments": ""}}
                )
                at["id"] = at["id"] or call.get("id")
                for k in ("name", "arguments"):
                    at["function"][k] += (call.get("function") or {}).get(k) or ""
    for whole in choices.values():
        if calls := whole.pop("calls"):
            whole["message"]["tool_calls"] = [calls[i] for i in sorted(calls)]
    return [choices[i] for i in sorted(choices)]
