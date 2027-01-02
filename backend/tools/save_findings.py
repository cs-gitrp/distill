"""Write down what the name model finds, so that changes to the scrubber can be compared in seconds without it.

    python tools/save_findings.py <out.jsonl> [recordings...]     where the model fits: Kaggle or GitHub Actions
    python tools/measure_scrubber.py <out.jsonl> [recordings...]  anywhere

Reads the practice halves of our own sets, the second set of names that are words (scored on 28 Dec 2026, practice since
then), and every recording it is given (made-up people and public documents only). One line per piece of text the model
was asked about: its hash, and where it saw a person, with how sure it was.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from distill_evals import pii_set, quiet_names, word_names, word_names_2, word_names_3
from distill_learning.names import MODEL, REVISION, NameFinder
from distill_learning.recorded import events
from distill_learning.scrub import Scrubber

LOWEST = 0.05  # below the scrubber's own thresholds, so that others can be tried too
REPLY = json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}).encode()


def piece_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:24]


def ask(messages: list[str]) -> bytes:
    roles = ("user", "assistant") * len(messages)
    said = [{"role": r, "content": m} for r, m in zip(roles, messages, strict=False)]
    return json.dumps({"model": "m", "messages": said}).encode()


def practice() -> list[bytes]:
    """The same conversations `measure_scrubber.py` asks about, and the half of the third set that was used since."""
    # with the names of its scenes, which `build` leaves out. The file itself was announced with its fingerprint
    third = [t for _, scene, t in word_names_3._build("third", 1200, 2912) if not put_aside(scene)]
    talks = [*word_names.build("dev", 600, 1), *quiet_names.build(400, 1), *word_names_2.build(), *third]
    return [ask([s.text]) for s in pii_set.build("dev", 1000, 1)] + [ask([m]) for t in talks for m in t.messages]


def put_aside(scene: str) -> bool:
    """The half of the third set that stays unread and unscored (ADR-0015)."""
    return hashlib.sha256(f"quiet4|{scene}".encode()).digest()[0] % 2 == 1


class Writing:
    """The model, with everything it says written to a file."""

    def __init__(self, path: Path, known: Iterable[Path] = ()) -> None:
        from gliner import GLiNER  # type: ignore[import-not-found,unused-ignore]

        self._model = GLiNER.from_pretrained(MODEL, revision=REVISION)
        rows = [json.loads(line) for k in known for line in k.read_text(encoding="utf-8").splitlines()]
        self._known = {r["id"]: r["found"] for r in rows}  # by an earlier job of the same model
        self._file = path.open("w", encoding="utf-8")
        self.pieces = self.new = 0

    def predict_entities(self, text: str, labels: list[str], threshold: float) -> list[dict[str, Any]]:
        if (spans := self._known.get(piece_id(text))) is None:
            found = self._model.predict_entities(text, labels, threshold=LOWEST)
            spans = [[e["start"], e["end"], round(float(e["score"]), 4)] for e in found]
            self.new += 1
        self._file.write(json.dumps({"id": piece_id(text), "found": spans}) + "\n")
        self._file.flush()
        self.pieces += 1
        return [{"start": a, "end": b, "score": s} for a, b, s in spans if s >= threshold]


if __name__ == "__main__":
    model = Writing(Path(sys.argv[1]), sorted(Path("/kaggle/input").rglob("findings.jsonl")))
    scrubber = Scrubber(NameFinder(model), b"findings" * 4)
    start = time.time()
    for n, request in enumerate(practice()):
        scrubber(f"practice{n}", request, REPLY)
    print(f"practice: {model.pieces} pieces, {model.new} of them new, {time.time() - start:.0f} s", flush=True)
    recordings = [Path(a) for a in sys.argv[2:]] or sorted(Path("/kaggle/input").rglob("rewrites.jsonl"))
    for path in sorted(recordings, key=lambda p: p.stat().st_size):
        for n, e in enumerate(events(path)):
            if e.request_body and e.response_body:
                scrubber(f"{path.parent}{n}", e.request_body, e.response_body)
            if n % 200 == 0:
                print(f"{path}: {n} calls, {model.pieces} pieces, {time.time() - start:.0f} s", flush=True)
