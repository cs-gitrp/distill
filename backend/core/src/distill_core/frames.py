"""An app's own words around a conversation, and the same request in other words (ADR-0024).

A small model that was not trained may do the job with better instructions. Those take the place of the app's own words
before and after the conversation, and of nothing else: what lies between is what people said, and goes through letter
for letter.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any


class OtherWords(ValueError):
    """The request isn't in the words the new ones were made for, so it is not for this model."""


@dataclass(frozen=True, slots=True)
class Frame:
    opening: str
    ending: str

    def between(self, text: Any) -> str:
        """What stands between the app's words, or `OtherWords`."""
        if (
            not isinstance(text, str)
            or len(text) < len(self.opening) + len(self.ending)
            or not text.startswith(self.opening)
            or not text.endswith(self.ending)
        ):
            raise OtherWords("the request does not begin and end with the app's own words")
        return text[len(self.opening) : len(text) - len(self.ending)]


@dataclass(frozen=True, slots=True)
class Swap:
    """What a prompt adapter is: the app's words, and those that stand in for them."""

    old: Frame
    new: Frame

    @property
    def hash(self) -> str:
        text = json.dumps([self.old.opening, self.old.ending, self.new.opening, self.new.ending])
        return "sha256:" + hashlib.sha256(text.encode()).hexdigest()

    def put(self, messages: Any) -> list[Any]:
        """The messages with the first one in the new words. The app's own list stays as it is: the original model may
        still have to answer it."""
        first = messages[0] if isinstance(messages, list) and messages else None
        if not isinstance(first, dict):
            raise OtherWords("the request has no first message")
        between = self.old.between(first.get("content"))
        return [first | {"content": self.new.opening + between + self.new.ending}, *messages[1:]]

    def body(self) -> dict[str, Any]:
        """As it is written to a file."""
        return asdict(self) | {"hash": self.hash}

    @classmethod
    def load(cls, body: Mapping[str, Any]) -> Swap:
        swap = cls(Frame(**body["old"]), Frame(**body["new"]))
        if body["hash"] != swap.hash:
            raise ValueError("these words were changed after they were tried")
        return swap
