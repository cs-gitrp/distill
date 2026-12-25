"""One chat request and its reply in a single plain shape, whether the reply was streamed or not.

Only fields listed here survive. Anything a provider adds later stays out until someone has looked at it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

REQUEST = (
    "model", "messages", "tools", "tool_choice", "parallel_tool_calls", "response_format", "temperature", "top_p",
    "max_tokens", "max_completion_tokens", "stop", "seed", "reasoning_effort",
)  # fmt: skip
MESSAGE = ("role", "content", "name", "tool_calls", "tool_call_id", "refusal", "reasoning", "reasoning_content")
TEXT_PARTS = ("content", "refusal", "reasoning", "reasoning_content")


class Unreadable(ValueError):
    """Not a chat exchange we understand, so nothing of it is kept."""


@contextmanager
def _reading(what: str) -> Iterator[None]:
    """Whatever goes wrong inside is `Unreadable`: one odd reply must not cost the others written in the same batch."""
    try:
        yield
    except Unreadable:
        raise
    except Exception as e:
        raise Unreadable(f"{what} of an unknown shape ({type(e).__name__})") from e


def mended(node: Any) -> Any:
    """Join the halves of an emoji that a stream cut in two, and mark a lone half: that can't be stored as text."""
    text = json.dumps(node, ensure_ascii=False)
    try:
        text.encode()
    except UnicodeEncodeError:
        return json.loads(text.encode("utf-16", "surrogatepass").decode("utf-16", "replace"))
    return node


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
    with _reading("request"):
        data = json.loads(body)
        if not isinstance(data, dict) or not isinstance(data.get("messages"), list) or not data["messages"]:
            raise Unreadable("request without messages")
        out = {k: data[k] for k in REQUEST if data.get(k) is not None}
        out["messages"] = [_message(m) for m in data["messages"]]
        return dict(mended(out))


def read_reply(body: bytes) -> dict[str, Any]:
    with _reading("reply"):
        text = body.decode()
        choices = json.loads(text).get("choices") if text.lstrip().startswith("{") else _joined(text)
        if not choices or not all(isinstance(c, dict) and c.get("finish_reason") for c in choices):
            raise Unreadable("reply without a finished answer")
        out = [
            {"message": _message({"role": "assistant"} | c["message"]), "finish_reason": c["finish_reason"]}
            for c in choices
        ]
        for call in (call for c in out for call in c["message"].get("tool_calls", [])):
            if not call["function"]["name"]:
                raise Unreadable("tool call without a name")
            json.loads(call["function"]["arguments"] or "{}")  # a call nobody can carry out is no example
        return dict(mended({"choices": out}))


def _joined(text: str) -> list[dict[str, Any]]:
    """Put a streamed reply back together: a detail split over two pieces must be seen whole."""
    choices: dict[int, dict[str, Any]] = {}
    for line in re.split(r"\r\n|\n|\r", text):  # not splitlines(), which also cuts at characters a JSON text may hold
        if not line.startswith("data:") or (data := line[5:].strip()) in ("", "[DONE]"):
            continue
        chunk = json.loads(data)
        if not isinstance(chunk, dict) or chunk.get("error"):
            raise Unreadable("the stream reports an error")
        for c in chunk.get("choices") or []:
            whole = choices.setdefault(c.get("index") or 0, {"message": {}, "finish_reason": None, "calls": []})
            whole["finish_reason"] = c.get("finish_reason") or whole["finish_reason"]
            delta = c.get("delta") or {}
            for k in TEXT_PARTS:
                if isinstance(delta.get(k), str):
                    whole["message"][k] = whole["message"].get(k, "") + delta[k]
            for piece in delta.get("tool_calls") or []:
                _add_piece(whole["calls"], piece)
    for whole in choices.values():
        if calls := whole.pop("calls"):
            whole["message"]["tool_calls"] = sorted(calls, key=lambda c: c["index"] or 0)
    return [choices[i] for i in sorted(choices)]


def _add_piece(calls: list[dict[str, Any]], piece: dict[str, Any]) -> None:
    """Add a piece to the call it continues, or start a new call.

    The documented sign of a new call is a new index, but Gemini sends none and some servers send 0 for every call. So a
    piece that brings a name and another id also starts one, and so does any name when there is neither index nor id.
    """
    index, code, function = piece.get("index"), piece.get("id"), piece.get("function") or {}
    name = function.get("name") or ""
    call = next((c for c in reversed(calls) if index is None or c["index"] == index), None)
    if call and name and call["function"]["name"]:
        other = code != call["id"] if code and call["id"] else index is None and not code
        call = None if other else call
    if call is None:
        call = {"index": index, "id": None, "function": {"name": "", "arguments": ""}}
        calls.append(call)
    call["id"] = call["id"] or code
    call["function"]["name"] += name
    call["function"]["arguments"] += function.get("arguments") or ""
