"""Which open model finds names in English, Hinglish and Devanagari? Development half of the seeded set only.

Rule, fixed before the first run: the highest recall wins; within one point, fewer false alarms; then speed.

    python tools/spikes/name_models.py <gliner|gliner2|hf> <model id>
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from typing import Any

from distill_evals.pii_set import build

engine, model_id = sys.argv[1:3]
snippets = build("dev", 480, 2)
PEOPLE = {"PER", "PERSON", "private_person", "person"}
runs: dict[str, Any] = {}
if engine == "gliner":
    from gliner import GLiNER

    model = GLiNER.from_pretrained(model_id)
    for threshold in (0.3, 0.5):

        def spans(text: str, threshold: float = threshold) -> list[tuple[int, int]]:
            return [(e["start"], e["end"]) for e in model.predict_entities(text, ["person"], threshold=threshold)]

        runs[f"threshold {threshold}"] = spans
elif engine == "gliner2":
    from gliner2 import AutoExtractor

    extractor = AutoExtractor.from_pretrained(model_id)
    for threshold in (0.3, 0.5):

        def spans(text: str, threshold: float = threshold) -> list[tuple[int, int]]:
            found = extractor.extract_entities(text, ["person"], threshold=threshold, include_spans=True)
            return [(e["start"], e["end"]) for e in found["entities"].get("person", [])]

        runs[f"threshold {threshold}"] = spans
else:
    from transformers import pipeline

    tag = pipeline("token-classification", model=model_id, aggregation_strategy="simple")

    def spans(text: str) -> list[tuple[int, int]]:
        return [(e["start"], e["end"]) for e in tag(text) if e["entity_group"] in PEOPLE]

    runs["default"] = spans

out: dict[str, Any] = {"model": model_id, "snippets": len(snippets), "runs": {}}
for name, spans in runs.items():
    hit, total, false = Counter[str](), Counter[str](), 0
    missed = []
    started = time.perf_counter()
    for s in snippets:
        found: set[int] = set()
        for a, b in spans(s.text):
            found |= {i for i in range(a, b) if not s.text[i].isspace()}
        labelled = {i for a, b, _ in s.labels for i in range(a, b)}
        false += bool(found - labelled)
        for a, b, kind in s.labels:
            if kind == "PERSON":
                total[s.language] += 1
                ok = {i for i in range(a, b) if s.text[i].isalnum()} <= found
                hit[s.language] += ok
                if not ok:
                    missed.append(s.text)
    ms = (time.perf_counter() - started) * 1000 / len(snippets)
    out["runs"][name] = {
        "recall": round(sum(hit.values()) / sum(total.values()), 4),
        "by_language": {k: f"{hit[k]}/{total[k]}" for k in total},
        "snippets_with_false_alarm": false,
        "ms_per_snippet": round(ms, 1),
        "missed": missed[:8],
    }
print(json.dumps(out, ensure_ascii=False))
