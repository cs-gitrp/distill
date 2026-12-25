"""The evidence card for DocuMind's rewriter, made from what the jobs measured (P7).

    python tools/make_card.py <folder> <number of the ledger entry that announced it> <results/file.json>

The folder holds golden-scores.jsonl (rewrite_score.py), speed.json and must-pass-student.jsonl (rewrite_serve.py) and
original.json (measure_original.py). Writes the results file, the card and the web app's proof sheet. It decides
nothing by itself: the rule is `distill_evals.decide`, fixed before.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from distill_evals.card import Number, make
from distill_evals.decide import Measured, Rule, decide
from distill_evals.ledger import Entry, read
from distill_learning.must_pass import blocking, failures

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "evals" / "must_pass" / "documind-rewrite.json"
ORIGINAL = "openai/gpt-oss-20b"
RULE = Rule(red_team=False)  # not an agent slice; the cases that try to give the model orders are must-pass cases


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def costs(speed: dict[str, Any], original: dict[str, Any], prices: dict[str, Any]) -> dict[str, float]:
    """USD for one question. The student pays for a card that is always busy; `break_even_a_day` says from how many
    questions a day renting that card around the clock is cheaper than the original at all."""
    price = next(p for p in prices["models"] if p["model"] == ORIGINAL)
    hour = prices["machines"][0]["usd_per_hour"]
    old = (original["tokens"]["in"] * price["in"] + original["tokens"]["out"] * price["out"]) / 1e6
    new = hour / 3600 / speed["student"]["together"]["questions_per_s"]
    return {"original": old, "student": new, "ratio": new / old, "break_even_a_day": math.ceil(24 * hour / old)}


def card(folder: Path, announced: Entry, source: str, prices: dict[str, Any], measured_at: str) -> dict[str, Any]:
    scores = [r for r in lines(folder / "golden-scores.jsonl") if r["scored"]]
    speed = json.loads((folder / "speed.json").read_text(encoding="utf-8"))
    original = json.loads((folder / "original.json").read_text(encoding="utf-8"))
    said = {r["request_id"]: r["text"] for r in lines(folder / "must-pass-student.jsonl")}
    wrong = failures(CASES, said)
    has_to = blocking(CASES)
    cost = costs(speed, original, prices)
    hits = {who: [float(r["hit"][who]) for r in scores] for who in ("raw", "teacher", "student", "untrained")}
    student_p95, original_p95 = speed["student"]["alone"]["p95_s"], original["p95_s"]
    decision = decide(
        Measured(
            hits["student"],
            hits["teacher"],
            [c not in wrong for c in sorted(has_to)],
            cost["ratio"],
            student_p95 / original_p95,
        ),
        RULE,
    )
    rate = {who: round(sum(h) / len(h), 4) for who, h in hits.items()}
    return make(
        slice_id="documind/rewrite",
        student="Qwen3.5-2B, fine-tuned",
        original="gpt-oss-20b",
        announced=announced,
        measured_at=measured_at,
        rule=RULE,
        decision=decision,
        numbers={
            "finds the passage": Number(rate["student"], rate["teacher"], "share of questions", source),
            "without any rewriting": Number(rate["raw"], None, "share of questions", source),
            "the same small model, untrained": Number(rate["untrained"], None, "share of questions", source),
            "cost": Number(
                round(cost["student"] * 1e6, 2),
                round(cost["original"] * 1e6, 2),
                "USD for a million questions",
                source,
            ),
            "time, 95% within": Number(student_p95, original_p95, "seconds", source),
        },
        evidence=[source],
        failures=[
            {
                "id": r["id"],
                "asked": r["query"]["raw"],
                "original looked for": r["query"]["teacher"],
                "small model looked for": r["query"]["student"],
            }
            for r in scores
            if r["hit"]["teacher"] and not r["hit"]["student"]
        ],
        caveats=[
            "The conversations are made up by a model, from public documents. Real people ask differently.",
            f"The small model's cost is for a card that is always busy. Rented around the clock, it only pays from "
            f"{cost['break_even_a_day']:,} questions a day.",
            "Its time was measured on the machine it runs on, one question at a time; the original's is the "
            "provider's own timer. Neither includes the network.",
        ],
    )


if __name__ == "__main__":
    folder, number, results = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    announced = next(e for e in read(ROOT / "results" / "ledger.jsonl") if e.seq == number)
    prices = json.loads((ROOT / "config" / "prices.json").read_text(encoding="utf-8"))
    at = datetime.fromtimestamp((folder / "golden-scores.jsonl").stat().st_mtime, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    made = card(folder, announced, results, prices, at)
    (ROOT / results).write_text(json.dumps(made, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    proof = ROOT / "frontend" / "web" / "data" / "proof.json"
    cards = [c for c in json.loads(proof.read_text(encoding="utf-8"))["cards"] if c["hash"] != made["hash"]]
    proof.write_text(json.dumps({"cards": [*cards, made]}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(made["answer"], made["quality"], *made["gates"], sep="\n")
