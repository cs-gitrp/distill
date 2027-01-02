"""More development questions, from an exam that is over (ADR-0027).

An exam can be sat once. After that its questions are worth nothing as an exam and a great deal for practice: what the
next students are chosen by, and whether the next exam is opened at all. They are never learnt from.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from distill_evals.contamination import Guard, Registered

from distill_learning.rewrite import latest_message

PARTS = ("train", "dev", "golden")
LONG = 8  # words: "can you give an example?" is everybody's question

Row = Mapping[str, Any]


class Mixed(ValueError):
    """These sets can't be put together."""


@dataclass(frozen=True, slots=True)
class Grown:
    parts: dict[str, list[Row]]
    added: int
    left: list[str]  # training rows that nearly repeat a question that is practised on now


def typed(row: Row) -> str:
    return latest_message(json.dumps({"messages": row["prompt"]}))


def grow(spent: Mapping[str, Sequence[Row]], new: Mapping[str, Sequence[Row]] | None = None) -> Grown:
    """`spent` is the set whose exam is over, `new` the one whose exam is still to come. Without `new` the spent set
    itself is made into one to practise on: it has no exam any more."""
    base = new or {"train": spent["train"], "dev": spent["dev"], "golden": ()}
    added = [*spent["golden"]] if new is None else [*spent["dev"], *spent["golden"]]
    parts: dict[str, list[Row]] = {p: list(base[p]) for p in PARTS}
    parts["dev"] += added
    asked = [q for row in added if len((q := typed(row)).split()) >= LONG]
    if not asked:
        raise Mixed("the exam that is over has no questions")
    hits = Guard([Registered.of("practice", "an exam that is over", asked)]).check([[typed(r)] for r in parts["train"]])
    gone = {h.row for h in hits}
    left = [str(r["request_id"]) for i, r in enumerate(parts["train"]) if i in gone]
    parts["train"] = [r for i, r in enumerate(parts["train"]) if i not in gone]
    ids = [str(r["request_id"]) for p in PARTS for r in parts[p]]
    if len(set(ids)) != len(ids):
        raise Mixed("a question stands in two parts")
    if shared := conversations(parts["train"]) & conversations([*parts["dev"], *parts["golden"]]):
        raise Mixed(f"{len(shared)} conversations are learnt from and asked about")
    return Grown(parts, len(added), left)


def conversations(rows: Sequence[Row]) -> set[str]:
    return {str(r["run_id"]).rpartition("-")[0] for r in rows}
