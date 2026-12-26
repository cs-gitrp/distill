"""Compare ways of hiding names, with what the name model said saved by `save_findings.py`. See ADR-0015.

    python tools/compare_scrubbers.py <findings.jsonl> [recordings...]

Two kinds of mistake. Missing a person: mentions of people left in the practice sets. Swapping an ordinary word:
replaced words in conversations that name nobody, and in recordings of an app answering questions about documents.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from distill_evals import pii_set, word_names
from distill_learning.exchange import read_reply, read_request
from distill_learning.must_pass import frame
from distill_learning.names import NameFinder
from distill_learning.recorded import events
from distill_learning.scrub import Rules, Scrubber
from save_findings import ask, piece_id

FRAME = frame(Path(__file__).resolve().parents[2] / "evals" / "must_pass" / "documind-rewrite.json")
VARIANTS = {
    "0 as it is": Rules(),
    "1 words nobody is called are careful": Rules(careful=True),
    "2 such words are not hidden alone": Rules(alone=False),
    "3 ...and such names only where they were seen": Rules(alone=False, whole="place"),
    "4 ...or not at all": Rules(alone=False, whole="drop"),
}


class Saved:
    """Stands in for the model."""

    def __init__(self, path: Path) -> None:
        rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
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
    hit, total = Counter[str](), Counter[str]()
    right = pieces = 0
    lost: list[str] = []
    for s in pii_set.build("dev", 1000, 1):
        found = scrubber.find(s.text)
        hidden, labelled = covered(found), {i for a, b, _ in s.labels for i in range(a, b)}
        for a, b, kind in s.labels:
            ok = {i for i in range(a, b) if s.text[i].isalnum()} <= hidden
            for name in ("all", "names") if kind == "PERSON" else ("all",):
                total[name] += 1
                hit[name] += ok
        for f in found:
            pieces += 1
            right += bool(labelled & set(range(f.start, f.end)))
    for t in word_names.build("dev", 600, 1):
        spans = scrubber.look([read_request(ask(list(t.messages)))])
        hidden_in = [covered(spans[m, "content"]) for m in t.messages]
        for n, a, b in t.people:
            text = t.messages[n][a:b]
            name = "small letters" if text.islower() else "capitals"
            total[name] += 1
            hit[name] += (
                ok := set(range(a, b)) - {i for i in range(a, b) if not t.messages[n][i].isalnum()} <= hidden_in[n]
            )
            if not ok:
                lost.append(text.lower())
        for n, a, _ in t.words:
            total["the word itself hidden"] += 1
            hit["the word itself hidden"] += a in hidden_in[n]
        if t.kind == "phrases":
            total["phrases touched"] += 1
            hit["phrases touched"] += any(hidden_in)
            total["app wording touched"] += 1
            wording = t.messages[-1].partition("Latest message: ")[0]
            hit["app wording touched"] += any(i < len(wording) for i in hidden_in[-1])
    out: dict[str, Any] = {k: f"{hit[k]}/{total[k]} {100 * hit[k] / total[k]:.1f}%" for k in total}
    return out | {"precision": f"{100 * right / pieces:.2f}%", "people missed": dict(Counter(lost).most_common(12))}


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


if __name__ == "__main__":
    model = Saved(Path(sys.argv[1]))
    recorded = {}
    for path in map(Path, sys.argv[2:]):
        sides = [
            (read_request(e.request_body), read_reply(e.response_body))
            for e in events(path)
            if e.request_body and e.response_body and e.status == 200 and e.completed
        ]
        recorded[path.parts[-3]] = sides
    for name, rules in VARIANTS.items():
        scrubber = Scrubber(NameFinder(model), b"compared" * 4, rules)
        print("\n##", name)
        print(json.dumps(practice(scrubber), indent=1, ensure_ascii=False))
        for source, sides in recorded.items():
            print(source, json.dumps(recording(scrubber, sides), ensure_ascii=False))
    print("\npieces the model was never asked about:", model.unknown)
