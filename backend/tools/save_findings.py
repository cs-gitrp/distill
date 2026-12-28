"""Write down what the name model finds, so that changes to the scrubber can be compared in seconds without it.

    python tools/save_findings.py <out.jsonl> [recordings...]     where the model fits: Kaggle or GitHub Actions
    python tools/measure_scrubber.py <out.jsonl> [recordings...]  anywhere

Reads the practice halves of our own sets and every `rewrites.jsonl` it is given (synthetic recordings only). One line
per piece of text the model was asked about: its hash, and where it saw a person, with how sure it was.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from distill_evals import pii_set, quiet_names, word_names
from distill_learning.names import MODEL, NameFinder
from distill_learning.recorded import events
from distill_learning.scrub import Scrubber

LOWEST = 0.3  # below the scrubber's own threshold, so that others can be tried too
REPLY = json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}).encode()


def piece_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:24]


def ask(messages: list[str]) -> bytes:
    roles = ("user", "assistant") * len(messages)
    said = [{"role": r, "content": m} for r, m in zip(roles, messages, strict=False)]
    return json.dumps({"model": "m", "messages": said}).encode()


def practice() -> list[bytes]:
    """The same conversations `measure_scrubber.py` asks about."""
    talks = [*word_names.build("dev", 600, 1), *quiet_names.build(400, 1)]
    return [ask([s.text]) for s in pii_set.build("dev", 1000, 1)] + [ask([m]) for t in talks for m in t.messages]


class Writing:
    """The model, with everything it says written to a file."""

    def __init__(self, path: Path) -> None:
        from gliner import GLiNER  # type: ignore[import-not-found,unused-ignore]

        self._model = GLiNER.from_pretrained(MODEL)
        self._file = path.open("w", encoding="utf-8")
        self.pieces = 0

    def predict_entities(self, text: str, labels: list[str], threshold: float) -> list[dict[str, Any]]:
        found = self._model.predict_entities(text, labels, threshold=LOWEST)
        spans = [[e["start"], e["end"], round(float(e["score"]), 4)] for e in found]
        self._file.write(json.dumps({"id": piece_id(text), "found": spans}) + "\n")
        self._file.flush()
        self.pieces += 1
        return [e for e in found if e["score"] >= threshold]


if __name__ == "__main__":
    model = Writing(Path(sys.argv[1]))
    scrubber = Scrubber(NameFinder(model), b"findings" * 4)
    start = time.time()
    for n, request in enumerate(practice()):
        scrubber(f"practice{n}", request, REPLY)
    print(f"practice: {model.pieces} pieces, {time.time() - start:.0f} s", flush=True)
    recordings = [Path(a) for a in sys.argv[2:]] or sorted(Path("/kaggle/input").rglob("rewrites.jsonl"))
    for path in sorted(recordings, key=lambda p: p.stat().st_size):
        for n, e in enumerate(events(path)):
            if e.request_body and e.response_body:
                scrubber(f"{path.parent}{n}", e.request_body, e.response_body)
            if n % 200 == 0:
                print(f"{path}: {n} calls, {model.pieces} pieces, {time.time() - start:.0f} s", flush=True)
