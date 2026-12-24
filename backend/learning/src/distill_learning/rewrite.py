"""DocuMind's `rewrite` step as a slice: which calls belong to it, what a usable reply is, and how a rewrite is scored.

A rewrite is good when searching with it finds the part of the document the conversation was about. `Judge` says so
without a model: a search result counts when at least half of it comes from that part.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from typing import Any

OPENING = "Rewrite the user's latest message as one self-contained question"
SHINGLE = 5  # words
HALF = 0.5


def is_rewrite(request: str) -> bool:
    messages = json.loads(request)["messages"]
    return len(messages) == 1 and str(messages[0].get("content", "")).startswith(OPENING)


def question_of(reply: str) -> str | None:
    """The question in a model's reply, read the way DocuMind reads it; None sends DocuMind back to the raw message."""
    found = re.search(r"\{.*\}", reply, re.S)
    try:
        data: Any = json.loads(found[0]) if found else None
    except ValueError:
        return None
    q = data.get("question") if isinstance(data, dict) else None
    return q.strip() if isinstance(q, str) and 3 <= len(q.strip()) <= 400 else None


def latest_message(request: str) -> str:
    """What the person typed, taken back out of the prompt."""
    prompt = json.loads(request)["messages"][0]["content"]
    return str(prompt.rpartition("Latest message: ")[2].partition("\n\nReturn ONLY JSON")[0])


def reply_text(reply: str) -> str:
    return str(json.loads(reply)["choices"][0]["message"].get("content") or "")


def example(row: dict[str, Any]) -> dict[str, Any] | None:
    """One training row, or None when the teacher's own reply was no use. Its hidden reasoning is not copied."""
    text = reply_text(row["reply"])
    if question_of(text) is None:
        return None
    return {
        "request_id": row["request_id"],
        "run_id": row["run_id"],
        "prompt": json.loads(row["request"])["messages"],
        "completion": [{"role": "assistant", "content": text.strip()}],
    }


def shingles(text: str) -> set[tuple[str, ...]]:
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i : i + SHINGLE]) for i in range(len(w) - SHINGLE + 1)}


class Judge:
    def __init__(self, passage: str) -> None:
        self._passage = shingles(passage)

    def right(self, chunk: str) -> bool:
        own = shingles(chunk)
        return bool(own) and len(own & self._passage) >= HALF * len(own)

    def possible(self, chunks: Iterable[str]) -> bool:
        """Whether any piece of the document would count. If none does, the question can't be scored."""
        return any(self.right(c) for c in chunks)

    def hit(self, found: Sequence[str]) -> bool:
        return any(self.right(c) for c in found)
