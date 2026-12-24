"""Take the personal details out of one request and its reply, before anything is stored.

Two copies come out: one with tags for people to look at, one with natural stand-ins for training. If anything is
unclear (an unknown shape, a name finder that fails, a detail still there at the end) nothing is kept.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any

from distill_core.store import Scrubbed

from distill_learning.exchange import Unreadable, read_reply, read_request
from distill_learning.pii_rules import Span, find, without_overlaps
from distill_learning.stand_ins import StandIns, plain

log = logging.getLogger(__name__)
Names = Callable[[str], list[tuple[int, int]]]
Visit = Callable[[str, str | None], str]

# Fields of a tool call or tool result that say what they hold
FIELDS = {
    **dict.fromkeys(("name", "full_name", "first_name", "last_name", "customer_name", "patient_name"), "PERSON"),
    **dict.fromkeys(("address", "home_address", "street", "street_address"), "ADDRESS"),
    **dict.fromkeys(("dob", "date_of_birth", "birth_date"), "BIRTH_DATE"),
}
# Set by the developer or the provider, never typed by a person
FIXED = {"role", "type", "model", "finish_reason", "id", "tool_call_id"}
SPEAKERS = {"user", "assistant", "system", "developer"}
KEY = "a field name"  # checked for numbers and emails, but not read as a sentence
WORD = r"\w\u0900-\u097f"


class Scrubber:
    """Matches `distill_core.store.Scrubber`."""

    def __init__(self, names: Names, key: bytes) -> None:
        self._names = names
        self._key = key

    def __call__(self, run: str, request: bytes, reply: bytes) -> tuple[Scrubbed, Scrubbed] | None:
        try:
            sides = read_request(request), read_reply(reply)
            return self._scrub(run, sides)
        except Unreadable as e:
            log.info("not kept: %s", e)
        except Exception as e:
            log.warning("not kept: the scrubber failed (%s)", type(e).__name__)  # the message could quote the text
        return None

    def find(self, text: str) -> list[Span]:
        """Everything that would be replaced in one piece of text."""
        spans = self._find(text, None)
        again = _everywhere({text[s.start : s.end] for s in spans if s.kind == "PERSON"})
        more = [Span(m.start(), m.end(), "PERSON") for m in again.finditer(text)] if again else []
        return without_overlaps([*spans, *more])

    def _scrub(self, run: str, sides: tuple[dict[str, Any], dict[str, Any]]) -> tuple[Scrubbed, Scrubbed] | None:
        spans: dict[tuple[str, str | None], list[Span]] = {}

        def look(text: str, field: str | None) -> str:
            if (text, field) not in spans:
                spans[text, field] = self._find(text, field)
            return text

        for side in sides:
            _walk(side, look)
        people = {t[s.start : s.end] for (t, _), found in spans.items() for s in found if s.kind == "PERSON"}
        if again := _everywhere(people):
            for (text, field), found in spans.items():
                more = [Span(m.start(), m.end(), "PERSON") for m in again.finditer(text)]
                spans[text, field] = without_overlaps([*found, *more])

        stand_ins = StandIns(self._key, run)
        out = []
        for side in sides:
            tags: set[str] = set()

            def swap(make: Callable[[str, str], str], tags: set[str] = tags) -> Visit:
                def visit(text: str, field: str | None) -> str:
                    parts, at = [], 0
                    for s in spans[text, field]:
                        parts += [text[at : s.start], make(s.kind, text[s.start : s.end])]
                        tags.add(s.kind)
                        at = s.end
                    return "".join([*parts, text[at:]])

                return visit

            display, train = (_walk(side, swap(make)) for make in (stand_ins.tag, stand_ins.value))
            texts = [json.dumps(x, ensure_ascii=False) for x in (display, train)]
            out.append(Scrubbed(texts[0], texts[1], tuple(sorted(tags))))

        originals = {
            plain(t[s.start : s.end])
            for (t, _), found in spans.items()
            for s in found
            if s.kind not in ("PERSON", "SECRET", "ADDRESS", "BIRTH_DATE") and s.end - s.start >= 8
        }
        if any(o in plain(x) for x in (out[0].display, out[0].train, out[1].display, out[1].train) for o in originals):
            log.warning("not kept: a detail was still there after scrubbing")
            return None
        return out[0], out[1]

    def _find(self, text: str, field: str | None) -> list[Span]:
        known = FIELDS.get(field or "")
        if known and text.strip():
            return [Span(0, len(text), known)]
        names = [] if field == KEY else self._names(text)
        return without_overlaps([*find(text), *(Span(a, b, "PERSON") for a, b in names)])


def _everywhere(people: set[str]) -> re.Pattern[str] | None:
    """A name found once is hidden wherever it appears, in full or by one of its words."""
    forms = {p for p in people if len(plain(p)) > 2}
    forms |= {w for p in people for w in re.findall(rf"[{WORD}]+", p) if len(w) > 2 and not w.islower()}
    if not forms:
        return None
    longest_first = sorted(forms, key=lambda f: (-len(f), f))
    return re.compile(rf"(?<![{WORD}])(?:{'|'.join(map(re.escape, longest_first))})(?![{WORD}])")


def _walk(node: Any, visit: Visit, field: str | None = None, envelope: bool = True) -> Any:
    """Rebuild a JSON value with every piece of text passed through `visit`.

    `envelope` is the chat format itself, where some fields are fixed words; inside tool arguments nothing is.
    """
    if isinstance(node, dict):
        fixed = set[str]()
        if envelope:
            fixed = FIXED if node.get("role") in SPEAKERS else FIXED | {"name"}  # elsewhere it's the name of a tool
        return {
            k if k in FIXED else visit(k, KEY): (
                v if k in fixed and isinstance(v, str | None) else _walk(v, visit, k, envelope)
            )
            for k, v in node.items()
        }
    if isinstance(node, list):
        return [_walk(v, visit, field, envelope) for v in node]
    if isinstance(node, str):
        inside = _json_inside(node)
        if inside is None:
            return visit(node, field)
        return json.dumps(_walk(inside, visit, field, envelope=False), ensure_ascii=False)
    if isinstance(node, int) and not isinstance(node, bool) and abs(node) >= 10**9:
        new = visit(str(node), field)
        return int(new) if new.isdigit() else new
    return node


def _json_inside(text: str) -> Any:
    """Tool arguments and results are JSON written as text, where escapes can hide a name."""
    if text[:1] not in "{[" or not text.strip():
        return None
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None
