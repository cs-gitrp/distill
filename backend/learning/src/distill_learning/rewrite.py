"""DocuMind's `rewrite` step as a slice: which calls belong to it, what a usable reply is, and how a rewrite is scored.

A rewrite is judged by what DocuMind's own search finds with it, without another model's opinion:

- `about`: one of the results comes from the part of the document the conversation was about. This is the registered
  recall@5. Every question on the right subject meets it, so it can't tell whether the follow-up was understood.
- `answer`: a result holds the very words that answer *this* question. Repeating an earlier question misses it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from typing import Any

from distill_core.replies import read_object

from distill_learning.dialogues import quotes

# DocuMind files ten kinds of calls under the name `rewrite`; the slice is the one that begins with these words
OPENING = "Rewrite the user's latest message as one self-contained question"
READS = {"question": {"text": [3, 400]}, "asks_for_opinion": "yes_or_no"}  # what DocuMind takes from a reply
ASKS = {"chat_template_kwargs": {"enable_thinking": False}}  # how the small model is asked, in exams and live alike
SHINGLE = 5  # words
HALF = 0.5


def is_rewrite(request: str) -> bool:
    messages = json.loads(request)["messages"]
    return len(messages) == 1 and str(messages[0].get("content", "")).startswith(OPENING)


def question_of(reply: str) -> str | None:
    """The question in a model's reply, or None when DocuMind would go on with the raw message."""
    q = (read_object(reply) or {}).get("question")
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
    """What a list of search results, best first, is worth for one question."""

    def __init__(self, passage: str, answer: str = "") -> None:
        self._passage = shingles(passage)
        self._answer = answer

    def right(self, chunk: str) -> bool:
        own = shingles(chunk)
        return bool(own) and len(own & self._passage) >= HALF * len(own)

    def possible(self, chunks: Iterable[str]) -> bool:
        """Whether any piece of the document would count. If none does, the question can't be scored."""
        return any(self.right(c) for c in chunks)

    def hit(self, found: Sequence[str]) -> bool:
        return any(self.right(c) for c in found)

    def answerable(self, chunks: Iterable[str]) -> bool:
        """Whether the words that answer the question are whole in some piece of the document."""
        return bool(self._answer) and any(quotes(c, self._answer) for c in chunks)

    def rank(self, found: Sequence[str]) -> int | None:
        """The place of the first result that holds the answer, from 1; None when none does."""
        return next((i for i, c in enumerate(found, 1) if quotes(c, self._answer)), None)
