"""Score the scrubber on the seeded set. Run in GitHub Actions ("Scrubber score"), where the name model fits.

    python tools/score_scrubber.py <dev|test> <how many> <seed>

How it counts, fixed before the `test` half was ever scored:
- each snippet goes through the whole scrubber as a user message in a run of its own;
- a detail is found when every letter and digit of it lies inside something the scrubber replaced, whatever it called it
  (hiding a phone number as a "card" still hides it); the bars C4.recall_all and C4.recall_checksum use this;
- `precision` is the share of replaced pieces that touch a labelled detail;
- `leaked` counts snippets whose stored text still holds a labelled detail in full: a second look, by another route.
The `test` half is scored once. Whatever it says is published.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter

from distill_evals.pii_set import build
from distill_learning.names import NameFinder
from distill_learning.scrub import Scrubber

split, count, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
scrubber = Scrubber(NameFinder(), b"score" * 8)
reply = json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}).encode()
hit, total = Counter[str](), Counter[str]()
right = pieces = leaked = refused = touched = 0
missed, extra = [], []
started = time.perf_counter()
snippets = build(split, count, seed)
for n, s in enumerate(snippets):
    request = json.dumps({"model": "m", "messages": [{"role": "user", "content": s.text}]}).encode()
    kept = scrubber(f"run{n}", request, reply)
    refused += kept is None
    found = scrubber.find(s.text)
    covered = {i for f in found for i in range(f.start, f.end)}
    labelled = {i for a, b, _ in s.labels for i in range(a, b)}
    for f in found:
        good = bool(labelled & set(range(f.start, f.end)))
        pieces, right = pieces + 1, right + good
        if not good:
            extra.append(f"{f.kind}: {s.text[f.start : f.end]}")
    stored = "" if kept is None else kept[0].train + kept[0].display
    leaked += any(s.text[a:b] in stored for a, b, _ in s.labels)
    for a, b, kind in s.labels:
        ok = {i for i in range(a, b) if s.text[i].isalnum()} <= covered
        for name in ("all", kind, f"{kind}/{s.language}" if kind == "PERSON" else s.language):
            total[name] += 1
            hit[name] += ok
        if not ok:
            missed.append(f"{kind}: {s.text}")
    touched += bool(s.labels)
checksum = ("AADHAAR", "PAN", "CARD")
out = {
    "split": split,
    "seed": seed,
    "snippets": len(snippets),
    "snippets_with_details": touched,
    "recall_all": round(hit["all"] / total["all"], 4),
    "recall_checksum": round(sum(hit[k] for k in checksum) / sum(total[k] for k in checksum), 4),
    "precision": round(right / pieces, 4),
    "by_kind": {k: f"{hit[k]}/{total[k]}" for k in sorted(total)},
    "leaked_snippets": leaked,
    "refused": refused,
    "ms_per_snippet": round((time.perf_counter() - started) * 1000 / len(snippets), 1),
    "missed": missed[:40],
    "replaced_for_nothing": extra[:40],
}
print(json.dumps(out, ensure_ascii=False, indent=1))
