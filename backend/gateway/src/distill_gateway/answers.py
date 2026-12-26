"""An answer in one plain form, to be kept and given back later as JSON or as a stream, whichever the caller asks for.

Strict on the way in. A person who gets a bad answer once may ask again; from a cache the next one gets it as well. So
anything cut off, held back, odd or impossible to put together with certainty is `Unfit`, and simply isn't kept.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from typing import Any

from distill_core import clock

TOP = ("id", "created", "model", "system_fingerprint", "service_tier")
GROWS = ("content", "reasoning", "reasoning_content", "refusal")  # comes in pieces, one after the other
NOT_AGAIN = (
    "refusal",  # the next try may well be answered
    "audio",  # the provider only knows it for a while
    "annotations", "executed_tools",  # it was looked up, and may be out of date
    "function_call",  # the old form of a tool call
)  # fmt: skip


class Unfit(ValueError):
    """An answer nobody should get a second time."""


def read(raw: bytes, streamed: bool, readable: Callable[[str], bool], in_json: bool) -> bytes:
    """The provider's reply in the plain form, or `Unfit`. `readable` is what the app itself needs from the text."""
    try:
        answer = _joined(raw.decode()) if streamed else json.loads(raw)
        _check(answer, readable, in_json)
        return json.dumps(answer).encode()
    except Unfit:
        raise
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError) as e:
        raise Unfit(f"a reply of an unknown shape ({type(e).__name__})") from e


def _check(answer: dict[str, Any], readable: Callable[[str], bool], in_json: bool) -> None:
    (choice,) = answer["choices"]
    message = choice["message"]
    if choice["finish_reason"] not in ("stop", "tool_calls"):
        raise Unfit("it was cut off or held back")
    if any(message.get(name) for name in NOT_AGAIN):
        raise Unfit("it holds something that is only good once")
    if calls := message.get("tool_calls"):
        for call in calls:
            known = call["id"] and call["type"] == "function" and call["function"]["name"]
            if not known or not isinstance(json.loads(call["function"]["arguments"] or "{}"), dict):
                raise Unfit("a tool call nobody can carry out")
        return
    text = message["content"]
    if not text.strip() or not readable(text):
        raise Unfit("the app can't read it")
    if in_json:
        json.loads(text)


def _joined(text: str) -> dict[str, Any]:
    """A stream put back together as the answer it would have been without streaming."""
    top: dict[str, Any] = {}
    message: dict[str, Any] = {"role": "assistant", "content": None}
    calls: list[dict[str, Any]] = []
    logprobs: dict[str, Any] = {}
    finish, ended = None, False
    for line in text.replace("\r\n", "\n").split("\n"):  # not splitlines(), which cuts at letters a text may hold
        if ended or not line.startswith("data:"):
            continue
        if (data := line[5:].strip()) == "[DONE]":
            ended = True
            continue
        chunk = json.loads(data)
        if chunk.get("error"):
            raise Unfit("the stream reports an error")
        top |= {k: chunk[k] for k in (*TOP, "usage") if chunk.get(k) is not None}
        for choice in chunk["choices"]:
            if choice.get("index", 0) != 0:
                raise Unfit("more than one answer")
            finish = choice.get("finish_reason") or finish
            for name, piece in (choice.get("delta") or {}).items():
                _add(message, calls, name, piece)
            for name, piece in (choice.get("logprobs") or {}).items():
                logprobs[name] = (logprobs.get(name) or []) + piece if piece else logprobs.get(name)
    if not ended:
        raise Unfit("the stream broke off")
    if calls:
        message["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in calls]
        finish = "tool_calls" if finish == "stop" else finish  # Gemini says `stop` here, and only when streaming
    choice = {"index": 0, "message": message, "logprobs": logprobs or None, "finish_reason": finish}
    return top | {"object": "chat.completion", "choices": [choice]}


def _add(message: dict[str, Any], calls: list[dict[str, Any]], name: str, piece: Any) -> None:
    if piece is None or name in ("role", "channel"):
        return
    if name in GROWS:
        message[name] = (message.get(name) or "") + piece
    elif name == "tool_calls":
        for part in piece:
            _add_call(calls, part)
    elif message.setdefault(name, piece) != piece:  # pieces of something we don't know how to put together
        raise Unfit(f"two different pieces of {name[:40]!r}")


def _add_call(calls: list[dict[str, Any]], part: dict[str, Any]) -> None:
    """Gemini sends whole calls without an index. Everybody else numbers them and goes on where they stopped."""
    index, function = part.get("index"), part.get("function") or {}
    call = next((c for c in calls if index is not None and c["index"] == index), None)
    if call is None:
        if not part.get("id") or not function.get("name"):
            raise Unfit("a tool call without its beginning")
        start = {"name": function["name"], "arguments": function.get("arguments") or ""}
        calls.append({"type": "function"} | part | {"index": index, "function": start})
        return
    known = call["function"]
    if part.get("id") not in (None, "", call["id"]) or function.get("name") not in (None, "", known["name"]):
        raise Unfit("two tool calls under one number")
    known["arguments"] += function.get("arguments") or ""


def as_json(kept: bytes) -> bytes:
    return json.dumps(_as_new(kept)).encode()


def as_stream(kept: bytes, usage: bool) -> bytes:
    """The whole answer in one piece, then why it ended, then the token counts if the caller wants them."""
    answer = _as_new(kept)
    (choice,) = answer["choices"]
    delta = {k: v for k, v in choice["message"].items() if v is not None}
    if calls := delta.get("tool_calls"):
        delta["tool_calls"] = [{"index": n} | call for n, call in enumerate(calls)]
    top = {k: answer[k] for k in TOP if k in answer} | {"object": "chat.completion.chunk"}
    first = {"index": 0, "delta": delta, "logprobs": choice.get("logprobs"), "finish_reason": None}
    last = {"index": 0, "delta": {}, "logprobs": None, "finish_reason": choice["finish_reason"]}
    chunks: list[dict[str, Any]] = [top | {"choices": [c]} for c in (first, last)]
    if usage:
        chunks = [c | {"usage": None} for c in chunks] + [top | {"choices": [], "usage": answer["usage"]}]
    return b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks) + b"data: [DONE]\n\n"


def _as_new(kept: bytes) -> dict[str, Any]:
    """With an id and a time of its own: an app may file answers under their id, and two alike would collide. The ids of
    tool calls stay. The app sends them back, and the next step of a repeated run is only a repeat when they match."""
    answer: dict[str, Any] = json.loads(kept)
    return answer | {"id": f"chatcmpl-{uuid.uuid4().hex}", "created": int(clock.now())}


def counts(kept: bytes) -> dict[str, Any] | None:
    """The provider's token counts, when it sent any."""
    usage = json.loads(kept).get("usage")
    return usage if isinstance(usage, dict) else None
