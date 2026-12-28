"""A reply without its wrapping (ADR-0025).

An app that reads JSON gets the same keys, quotes and braces every time, and a small model writes those as slowly as the
words that matter. So it learns to write the values alone, one on each line in the app's order, and code puts the
wrapping back before anybody reads the reply. Exams judge what comes out of that code, as the app does.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from distill_core.replies import read_object

YES_OR_NO = {"true": True, "false": False}


@dataclass(frozen=True, slots=True)
class Shape:
    """The fields of every reply in the app's order, each `text` or `yes_or_no`."""

    fields: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if not self.fields or len({name for name, _ in self.fields}) != len(self.fields):
            raise ValueError("a shape names each field of a reply once")
        if other := {kind for _, kind in self.fields} - {"text", "yes_or_no"}:
            raise ValueError(f"unknown kinds: {sorted(other)}")

    @classmethod
    def of(cls, replies: Iterable[str]) -> Shape | None:
        """The shape that all these replies have, or None when they have none in common."""
        found: Shape | None = None
        for reply in replies:
            its = _kinds(read_object(reply))
            if its is None or (found and dict(found.fields) != dict(its)):
                return None
            found = found or cls(its)
        return found

    def shorten(self, reply: str) -> str | None:
        """What the small model learns to write in place of this reply. None when the reply has another shape, or would
        not come back exactly as it was."""
        found = read_object(reply)
        its = _kinds(found)
        if found is None or its is None or dict(its) != dict(self.fields):
            return None
        short = "\n".join(_line(found[name]) for name, _ in self.fields)
        return short if self._read(short) == found else None

    def expand(self, text: str) -> str:
        """The app's JSON. A text in any other shape stays as it is: whether the app can read it is checked next, for
        this model like for any other."""
        found = self._read(text)
        return text if found is None else json.dumps(found, ensure_ascii=False)

    def _read(self, text: str) -> dict[str, Any] | None:
        lines = text.strip().split("\n")
        if len(lines) != len(self.fields):
            return None
        out: dict[str, Any] = {}
        for (name, kind), line in zip(self.fields, lines, strict=True):
            value = YES_OR_NO.get(line) if kind == "yes_or_no" else _unescaped(line)
            if value is None:
                return None
            out[name] = value
        return out

    @property
    def hash(self) -> str:
        return "sha256:" + hashlib.sha256(json.dumps(self.fields).encode()).hexdigest()

    def body(self) -> dict[str, Any]:
        """As it is written to a file."""
        return {"fields": [list(f) for f in self.fields], "hash": self.hash}

    @classmethod
    def load(cls, body: Mapping[str, Any]) -> Shape:
        shape = cls(tuple((str(name), str(kind)) for name, kind in body["fields"]))
        if body["hash"] != shape.hash:
            raise ValueError("this shape was changed after the model had learned it")
        return shape


def _kinds(found: Mapping[str, Any] | None) -> tuple[tuple[str, str], ...] | None:
    if not found:
        return None
    kinds = [
        (name, "yes_or_no" if isinstance(v, bool) else "text" if isinstance(v, str) else "")
        for name, v in found.items()
    ]
    return tuple(kinds) if all(kind for _, kind in kinds) else None


def _line(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).replace("\\", "\\\\").replace("\n", "\\n")


def _unescaped(line: str) -> str | None:
    """The text of one line, or None when a backslash stands before anything else than another one or an `n`."""
    out, rest = [], iter(line)
    for c in rest:
        if c == "\\":
            c = {"\\": "\\", "n": "\n"}.get(next(rest, ""), "")
            if not c:
                return None
        out.append(c)
    return "".join(out)
