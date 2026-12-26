"""Announces the training of DocuMind's rewriter in the ledger, before it starts.

    python tools/announce_rewrite.py <dataset.json> <dev-summary.json> [--write]

`dev-summary.json` is rewrite_score.py on the development questions with no student there yet. It fixes how many of the
first results may hold the answer, by the rule in evals/bars/2026-12-25-phase1-l4-method.json, and refuses when the exam
can't tell the teacher from a model that is wrong on purpose. Without --write it only shows the entry. It is written
only when both cheaper ways are on record and neither passed (ADR-0006, announce_rungs.py).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from distill_evals.card import NotReady, fingerprint
from distill_evals.ledger import Entry, read
from distill_evals.rungs import EXISTING, INSTRUCTIONS, standing
from distill_learning.must_pass import blocking
from ledger import record
from make_card import CASES, EXTRA_MARGIN, ROOT, RULE, prices_now, taught_by

SLICE = "documind/rewrite"
BARS = "evals/bars/2026-12-25-phase1-l4-method.json"
ADDED = "evals/bars/2026-12-25-phase1-l4-added-1.json"


def places(summary: Mapping[str, Any]) -> int:
    """The smallest number of first results at which the exam tells a good rewrite from a wrong one."""
    if set(summary["all"]["about_the_subject"]) != {"raw", "wrong", "meant", "teacher"}:
        raise SystemExit("a student has already sat these questions: too late to choose how they are counted")
    for k in (1, 3, 5):
        by = summary["all"][f"in_first_{k}"]
        if by["teacher"] - by["wrong"] >= (RULE.control_gap or 0):
            return k
    raise SystemExit("the exam can't tell the teacher from a model that is wrong on purpose: nothing is trained yet")


def climbed_to_training(book: Sequence[Entry], dataset: str) -> None:
    """Nothing is trained while a cheaper way is untried, or has passed and its candidate has not sat the exam."""
    so_far = standing(book, SLICE, dataset)
    for rung, name in ((EXISTING, "an existing cheaper model"), (INSTRUCTIONS, "better instructions")):
        how = so_far.get(rung)
        if how in (None, "open", "passed"):
            what = {None: "is not in the ledger", "open": "is still open"}
            raise NotReady(f"rung {rung} ({name}) {what.get(how, 'passed: its candidate sits the exam first')}")


def entry(dataset: Mapping[str, Any], summary: Mapping[str, Any]) -> dict[str, Any]:
    taught_by(dataset)
    if (summary.get("part"), summary.get("dataset")) != ("dev", dataset["id"]):
        raise NotReady("these are not the development questions of this data")
    k, rows = places(summary), dataset["rows"]
    learnt = rows["train"] - dataset["teacher_reply_unusable"]["train"]
    points = {"margin": f"{100 * RULE.margin:g}", "extra": f"{100 * EXTRA_MARGIN:g}"}
    dev = {w: summary["all"][f"in_first_{k}"][w] for w in ("raw", "wrong", "teacher", "meant")}
    return {
        "slice": SLICE,
        "dataset": dataset["id"],
        "rule": asdict(RULE),
        "extra_margin": EXTRA_MARGIN,
        "places": k,
        "cases": fingerprint(ROOT / CASES),
        "prices": prices_now(),
        "experiment": "Can Qwen3.5-2B, taught by gpt-oss-20b, take over rewriting DocuMind's follow-up questions?",
        "hypothesis": "After fine-tuning it finds the right part of the document as often as gpt-oss-20b, within 3 "
        "points, and the exact answer within 5, at no more than a third of the cost.",
        "data": f"Made-up conversations about public documents: {learnt} calls to learn from, {rows['dev']} for "
        f"development, {rows['golden']} goldens from people and conversations that are in neither. The teacher is "
        "gpt-oss-20b, run by us on Kaggle's free cards.",
        "training": "LoRA rank 16, 2 epochs, batch 16, learning rate 0.0002, seed 0, on two cards; the first is the "
        "candidate whatever the second shows.",
        "eval": "DocuMind's own code reads each reply and searches with it. How everything is counted: "
        f"{BARS} and {ADDED}. The exact answer has to be in the first {f'{k} results' if k > 1 else 'result'}.",
        "before_training": {
            "measured_on": "the development questions whose answer stands whole in one piece of the document",
            "questions": summary["all"]["answerable"],
            "exact_answer_found": dev,
        },
        "bar": f"All of: 95% interval of the difference above -{points['margin']} points on the right part of the "
        f"document, and above -{points['extra']} points on the exact answer and on seeing that an opinion is asked; on "
        "the questions that do ask for one, nearer to the teacher than to a model that never sees it; a model that is "
        f"wrong on purpose at least {100 * (RULE.control_gap or 0):g} points behind the teacher; all "
        f"{len(blocking(ROOT / CASES))} must-pass cases; cost at most {RULE.cost:.2f} and p95 time at most "
        f"{RULE.latency:g} times the original's, both at the same load; enough goldens for the disagreement seen.",
        "decision_rule": "A program decides, written before: judged() in backend/tools/make_card.py. One condition "
        "missed is a no. One that can't be measured, or needs more questions, is can't tell.",
        "stops": "If the student finds the exact answer less often in development than the raw question does, the "
        "goldens stay closed and the result is `stopped`. The job that holds the goldens checks this before it starts.",
        "baselines": "The raw question without rewriting, and the same model untrained. Reported, not compared for the "
        "decision.",
    }


if __name__ == "__main__":
    dataset, summary = (json.loads(Path(p).read_text(encoding="utf-8")) for p in sys.argv[1:3])
    body = entry(dataset, summary)
    print(json.dumps(body, indent=1, ensure_ascii=False))
    try:
        climbed_to_training(read(ROOT / "results" / "ledger.jsonl"), dataset["id"])
    except NotReady as e:
        if "--write" in sys.argv[3:]:
            raise
        print(f"\nOnly shown, and not ready to be written: {e}.")
    if "--write" in sys.argv[3:]:
        print(record("preregister", body).line())
