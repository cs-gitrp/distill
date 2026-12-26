"""Finds the tasks an app gives its model (M1): calls that ask for the same kind of work become one slice.

An app's prompts are mostly its own words with a person's words filled in. The app's words repeat from call to call, so
they can be told apart by counting, and they say what the task is. Two calls belong together when most of what the app
wrote in them is the same, and they ask for the same shape of answer. The system prompt and the user's message are
compared apart: apps put the same long rules in front of every task, and those would drown the few lines that say what
to do. Calls without wording of their own (a bare chat) are left for the embedding step.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from distill_core.tools import offered

SHINGLE = 4  # words
REPEATED = 3  # wording is the app's own once this many different people sent it; a person nobody named is their run
ALIKE = 0.5  # share of wording two calls of one task have in common, at least
LEAST = 3  # calls; a smaller group isn't a slice yet
FEW = 5  # pieces of wording; less than this in a message is a common phrase, not an instruction
WORD = re.compile(r"[^\W\d_]+")  # numbers, dates and ids say nothing about the task

Piece = tuple[str, str]  # where it was written ("system" or "user") and the words
Wording = frozenset[Piece]


@dataclass(frozen=True, slots=True)
class Call:
    id: str
    run: str
    request: dict[str, Any]
    person: str | None = None

    @property
    def whose(self) -> str:
        """One person asking about one document again and again must not turn it into the app's own words."""
        return f"person {self.person}" if self.person else f"run {self.run}"


@dataclass(frozen=True, slots=True)
class Slice:
    id: int
    calls: tuple[str, ...]
    wording: tuple[str, ...]  # the app's words most of its calls share, for the labeller
    shape: str


@dataclass(frozen=True, slots=True)
class Mined:
    slices: tuple[Slice, ...]
    left: tuple[str, ...]  # calls in no slice

    def slice_of(self) -> dict[str, int]:
        return {c: s.id for s in self.slices for c in s.calls}


def mine(calls: Sequence[Call]) -> Mined:
    texts = [_shingles(c.request) for c in calls]
    people: defaultdict[Piece, set[str]] = defaultdict(set)
    for c, t in zip(calls, texts, strict=True):
        for piece in t:
            if len(people[piece]) < REPEATED:
                people[piece].add(c.whose)
    own = [frozenset(p for p in t if len(people[p]) >= REPEATED) for t in texts]

    groups: list[tuple[str, Counter[Piece], list[int]]] = []  # shape, wording counts, members
    alone: list[int] = []
    # calls with the most common wording first, so a group starts from a typical call
    count = Counter((shape(c.request), w) for c, w in zip(calls, own, strict=True))
    order = sorted(range(len(calls)), key=lambda i: (-count[shape(calls[i].request), own[i]], i))
    for i in order:
        if not own[i]:
            alone.append(i)
            continue
        kind = shape(calls[i].request)
        scored = [(_likeness(own[i], g), n) for n, g in enumerate(groups) if g[0] == kind]
        best, at = max(scored, default=(0.0, -1))
        if best < ALIKE:
            groups.append((kind, Counter(), []))
            at = len(groups) - 1
        groups[at][1].update(own[i])
        groups[at][2].append(i)

    kept = sorted((g for g in groups if len(g[2]) >= LEAST), key=lambda g: (-len(g[2]), min(g[2])))
    slices = tuple(
        Slice(
            n,
            tuple(calls[i].id for i in sorted(members)),
            tuple(sorted({p for (_, p), k in words.items() if 2 * k > len(members)})),
            kind,
        )
        for n, (kind, words, members) in enumerate(kept)
    )
    inside = {c for s in slices for c in s.calls}
    return Mined(slices, tuple(c.id for c in calls if c.id not in inside))


def shape(request: dict[str, Any]) -> str:
    """What the answer has to look like: free text, JSON of some kind, or a choice of tools."""
    wanted = request.get("response_format")
    wanted = wanted if isinstance(wanted, dict) else {}
    schema = wanted.get("json_schema")
    name = schema.get("name") if isinstance(schema, dict) else None
    return "|".join([str(wanted.get("type") or "text"), str(name or ""), *sorted(offered(request))])


def purity(found: dict[str, int], truth: dict[str, str]) -> float:
    """Share of calls whose slice is mostly about their own task. A call in no slice counts as wrong."""
    by_slice: defaultdict[int, Counter[str]] = defaultdict(Counter)
    for call, task in truth.items():
        if call in found:
            by_slice[found[call]][task] += 1
    return sum(max(c.values()) for c in by_slice.values()) / len(truth) if truth else 0.0


def _likeness(wording: Wording, group: tuple[str, Counter[Piece], list[int]]) -> float:
    """Overlap with what more than half of the group's calls say, relative to the smaller of the two, in the part
    where they differ most."""
    _, words, members = group
    usual = {p for p, k in words.items() if 2 * k > len(members)}
    alike = []
    for part in ("system", "user"):
        a, b = ({p for p in w if p[0] == part} for w in (wording, usual))
        if max(len(a), len(b)) >= FEW:
            alike.append(len(a & b) / min(len(a), len(b)) if a and b else 0.0)
    if not alike:  # only a phrase or two anywhere: compare those
        return len(wording & usual) / min(len(wording), len(usual)) if wording and usual else 0.0
    return min(alike)


def _shingles(request: dict[str, Any]) -> Wording:
    out: set[Piece] = set()
    for part, w in lines(request):
        out |= {(part, " ".join(w[i : i + SHINGLE])) for i in range(len(w) - SHINGLE + 1)}
    return frozenset(out)


def lines(request: dict[str, Any]) -> Iterator[tuple[str, list[str]]]:
    """What the task is said to be, line by line in words, and whether it stands in a "system" or a "user" message.
    What was said before by the model or a tool isn't the task."""
    messages = request.get("messages")
    for m in messages if isinstance(messages, list) else []:
        if not isinstance(m, dict) or m.get("role") in ("assistant", "tool"):
            continue
        content = m.get("content")
        parts = content if isinstance(content, list) else [{"text": content}]
        for text in (p.get("text") for p in parts if isinstance(p, dict)):
            for line in text.splitlines() if isinstance(text, str) else ():
                yield "user" if m.get("role") == "user" else "system", [x.casefold() for x in WORD.findall(line)]


def read(request_id: str, run: str, request: str, person: str | None = None) -> Call:
    return Call(request_id, run, json.loads(request), person)
