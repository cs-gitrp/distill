"""How well names are hidden.

    python tools/measure_scrubber.py <findings.jsonl> [recordings...]  without the model: `save_findings.py` asked it
    python tools/measure_scrubber.py test                              with the model, on the half kept for the end
    python tools/measure_scrubber.py second                            the same, on the set somebody else wrote, which
                                                                       is practice since it was scored
    python tools/measure_scrubber.py third                             the same, on a third set by a third hand: once

Two kinds of mistake. Missing a person: mentions of people left in the practice sets. Swapping an ordinary word:
replaced words in conversations that name nobody, and in recordings of an app answering questions about documents.
The four ways compared in ADR-0015 were measured with this at commit 958c409.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from typing import Any, Protocol

from distill_evals import pii_set, quiet_names, word_names, word_names_2, word_names_3
from distill_learning.exchange import read_reply, read_request
from distill_learning.must_pass import frame
from distill_learning.names import NameFinder
from distill_learning.recorded import events
from distill_learning.scrub import Scrubber
from save_findings import ask, piece_id

FRAME = frame(Path(__file__).resolve().parents[2] / "evals" / "must_pass" / "documind-rewrite.json")


class Saved:
    """Stands in for the model."""

    def __init__(self, *paths: Path) -> None:
        rows = [json.loads(line) for p in paths for line in p.read_text(encoding="utf-8").splitlines()]
        self._found = {r["id"]: r["found"] for r in rows}
        self.unknown = 0

    def knows(self, text: str) -> bool:
        return piece_id(text) in self._found

    def predict_entities(self, text: str, labels: list[str], threshold: float) -> list[dict[str, Any]]:
        self.unknown += not self.knows(text)
        return [{"start": a, "end": b, "score": s} for a, b, s in self._found.get(piece_id(text), ()) if s >= threshold]


def covered(spans: list[Any]) -> set[int]:
    return {i for s in spans for i in range(s.start, s.end)}


def practice(scrubber: Scrubber) -> dict[str, Any]:
    """The half of the first set that is used for building. Its other half was scored once, by `score_scrubber.py`."""
    hit, total = Counter[str](), Counter[str]()
    right = pieces = 0
    for s in pii_set.build("dev", 1000, 1):
        found = scrubber.find(s.text)
        hidden, labelled = covered(found), {i for a, b, _ in s.labels for i in range(a, b)}
        for a, b, kind in s.labels:
            for name in ("all", "names") if kind == "PERSON" else ("all",):
                total[name] += 1
                hit[name] += {i for i in range(a, b) if s.text[i].isalnum()} <= hidden
        for f in found:
            pieces += 1
            right += bool(labelled & set(range(f.start, f.end)))
    return shares(hit, total) | {"precision": round(right / pieces, 4)}


class Talk(Protocol):
    @property
    def kind(self) -> str: ...
    @property
    def messages(self) -> tuple[str, ...]: ...
    @property
    def people(self) -> tuple[tuple[int, int, int], ...]: ...
    @property
    def words(self) -> tuple[tuple[int, int, int], ...]: ...


def words_and_names(scrubber: Scrubber, talks: Iterable[Talk], everything: bool = False) -> dict[str, Any]:
    """`everything`: also every miss, and the lines apart for each group of a set that has groups."""
    hit, total, lost = Counter[str](), Counter[str](), Counter[str]()
    hit_in, total_in = Counter[str](), Counter[str]()
    missed, touched = list[str](), list[str]()
    for t in talks:
        spans = scrubber.look([read_request(ask(list(t.messages)))])
        hidden_in = [covered(spans[m, "content"]) for m in t.messages]
        for n, a, b in t.people:
            text = t.messages[n][a:b]
            name = "people in small letters" if text.islower() else "people with capitals"
            ok = {i for i in range(a, b) if t.messages[n][i].isalnum()} <= hidden_in[n]
            total[name] += 1
            hit[name] += ok
            total_in[group := f"{t.kind}, {getattr(t, 'group', '')}"] += 1
            hit_in[group] += ok
            if everything and text.lower() not in earlier():
                total[f"{name}, in no earlier set"] += 1
                hit[f"{name}, in no earlier set"] += ok
            lost[text.lower()] += not ok
            if not ok:
                missed.append(f"{text} | {t.messages[n]}")
        for n, a, _ in t.words:
            total["the word itself hidden"] += 1
            hit["the word itself hidden"] += a in hidden_in[n]
        if t.kind == "phrases":
            total["phrases touched"] += 1
            hit["phrases touched"] += any(hidden_in)
            total_in[group := f"{t.kind}, {getattr(t, 'group', '')}"] += 1
            hit_in[group] += any(hidden_in)
            touched += [f"{m[s.start : s.end]} | {m}" for m in t.messages for s in spans[m, "content"]]
    groups = {"by group": shares(hit_in, total_in)} if len(total_in) > 2 else {}
    more = groups | {"every miss": missed, "every phrase touched": touched} if everything else {}
    return shares(hit, total) | {"people missed": dict((+lost).most_common(None if everything else 12))} | more


@cache
def earlier() -> frozenset[str]:
    """How everybody is called in the sets that the scrubber was built on or scored with before."""
    sets = [*word_names.build("dev", 600, 1), *word_names.build("test", 600, 2026)]
    sets += [*quiet_names.build(400, 1), *word_names_2.build()]
    return frozenset(t.messages[n][a:b].lower() for t in sets for n, a, b in t.people)


def shares(hit: Counter[str], total: Counter[str]) -> dict[str, Any]:
    return {k: [f"{hit[k]}/{total[k]}", round(hit[k] / total[k], 4)] for k in total}


def recording(scrubber: Scrubber, calls: list[Any]) -> dict[str, Any]:
    changed = keys = 0
    words = Counter[str]()
    for sides in calls:
        spans = scrubber.look(sides)
        prompt = sides[0]["messages"][0]["content"]
        inside = covered([s for s in spans[prompt, "content"] if s.kind == "PERSON"])
        end = len(prompt) - len(FRAME[1])
        changed += any(i < len(FRAME[0]) or i >= end for i in inside)
        keys += any(field == "a field name" and found for (_, field), found in spans.items())
        for (text, _), found in spans.items():
            words.update(" ".join(text[s.start : s.end].split()) for s in found if s.kind == "PERSON")
    return {
        "calls": len(calls),
        "app wording touched": changed,
        "field names touched": keys,
        "names replaced": words.total(),
        "different": len(words),
        "most": dict(words.most_common(60)),
    }


def commit() -> str:
    git = ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    return subprocess.run(git, capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    key = b"measured" * 4
    if sys.argv[1] == "test":
        print(json.dumps(words_and_names(Scrubber(NameFinder(), key), word_names.build("test", 600, 2026)), indent=1))
        return
    if sys.argv[1] == "second":  # once: there is no second run to look at, so every miss is printed
        scores = words_and_names(Scrubber(NameFinder(), key), word_names_2.build(), everything=True)
        print(
            json.dumps({"commit": commit(), "conversations": 700, "seed": 2812} | scores, ensure_ascii=False, indent=1)
        )
        return
    if sys.argv[1] == "third":  # once as well
        scores = words_and_names(Scrubber(NameFinder(), key), word_names_3.build("third", 1200, 2912), everything=True)
        print(
            json.dumps({"commit": commit(), "conversations": 1200, "seed": 2912} | scores, ensure_ascii=False, indent=1)
        )
        return
    model = Saved(Path(sys.argv[1]))
    scrubber = Scrubber(NameFinder(model), key)
    print(json.dumps(practice(scrubber) | words_and_names(scrubber, word_names.build("dev", 600, 1)), indent=1))
    print("words as names:", json.dumps(words_and_names(scrubber, quiet_names.build(400, 1)), indent=1))
    print("the same by somebody else:", json.dumps(words_and_names(scrubber, word_names_2.build()), indent=1))
    for path in map(Path, sys.argv[2:]):
        sides = [
            (read_request(e.request_body), read_reply(e.response_body))
            for e in events(path)
            if e.request_body and e.response_body and e.status == 200 and e.completed
        ]
        print(path, json.dumps(recording(scrubber, sides), ensure_ascii=False))
    print("pieces the model was never asked about:", model.unknown)


if __name__ == "__main__":
    main()
