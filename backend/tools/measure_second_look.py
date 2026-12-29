"""Whether a second look at live answers notices a wrong model, and leaves a good one alone (ADR-0011).

    python tools/measure_second_look.py <part> <examined model> <another> <out.json> <folder> [<folder> ...]

The folders hold `<part>.jsonl`, the questions with the original's replies, and `<part>-<model>.jsonl`, the answers of
rewrite_serve. Each trial splits the questions in two halves. One stands for the exam, the live answers come from the
other, and the rollout itself decides. It prints numbers and no question. The bars:
evals/bars/2026-12-29-phase7-second-look-2.json.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from choose_student import ROOT, Files
from distill_control.rollout import Rollout, Stage
from distill_core.alike import alike, usual
from distill_learning.rewrite import READS, latest_message, reply_text

SEED, TRIALS = 20261230, 1000
BARS = "evals/bars/2026-12-29-phase7-second-look-2.json"
Pair = Mapping[str, float]


def first_question(prompt: str) -> str:
    return re.split(r"\nassistant: ", prompt.split("Conversation:\nuser: ", 1)[1], maxsplit=1)[0]


def compared(rows: Sequence[Mapping[str, Any]], said: Mapping[str, str]) -> list[Pair]:
    return [alike(said[r["request_id"]], reply_text(r["reply"]), READS) for r in rows]


@dataclass(frozen=True, slots=True)
class Trial:
    """`other` answers in place of the examined model, in that share of the requests."""

    name: str
    own: list[Pair]
    other: list[Pair]
    share: float
    looks: int
    stage: Stage = Stage.CANARY


def sent_off_after(t: Trial, exam: Sequence[int], live: Sequence[int], r: random.Random) -> int:
    """How many looks it took, or 0 when it went on answering."""
    rollout = Rollout("s", "m", "card", second=usual([t.own[i] for i in exam], READS), stage=t.stage)
    for n in range(1, t.looks + 1):
        i = r.choice(live)
        rollout.looked(float(n), t.other[i] if r.random() < t.share else t.own[i])
        if rollout.stage is Stage.ROLLED_BACK:
            return n
    return 0


def tried(t: Trial) -> dict[str, Any]:
    r, took, half = random.Random(f"{SEED} {t.name}"), [], len(t.own) // 2  # noqa: S311 - a draw, no secret
    for _ in range(TRIALS):
        order = r.sample(range(len(t.own)), len(t.own))
        took.append(sent_off_after(t, order[:half], order[half:], r))
    caught = sorted(n for n in took if n)
    slow = caught[int(0.9 * (len(caught) - 1))] if caught else None
    return {
        "sent_off": len(caught) / TRIALS, "within_looks": t.looks,
        "looks_it_took": {"half_of_the_time": median(caught) if caught else None, "slowest_tenth": slow},
    }  # fmt: skip


def main(args: Sequence[str]) -> None:
    part, examined, another, out, *folders = args
    files = Files([Path(f) for f in folders])
    rows = files.many(f"{part}.jsonl")
    typed = {r["request_id"]: latest_message(json.dumps({"messages": r["prompt"]})) for r in rows}
    first = {r["request_id"]: first_question(r["prompt"][0]["content"]) for r in rows}

    def answers(name: str) -> dict[str, str]:
        return {a["request_id"]: a["text"] for a in files.many(f"{part}-{name}.jsonl")}

    def always(said: Mapping[str, str]) -> dict[str, str]:
        return {k: json.dumps({"question": q, "asks_for_opinion": False}) for k, q in said.items()}

    own, two = compared(rows, answers(examined)), compared(rows, answers(another))
    wrong, copied = compared(rows, always(first)), compared(rows, always(typed))
    everybody = Stage.PRODUCTION
    trials = [
        Trial("the examined model itself", own, own, 0.0, 500),
        Trial("wrong on purpose", own, wrong, 1.0, 60),
        Trial("wrong in every third answer", own, wrong, 1 / 3, 200),
        Trial("hands every question on as typed", own, copied, 1.0, 500),
        Trial(f"{another} in its place", own, two, 1.0, 500),
        Trial("answers everybody: the examined model itself", own, own, 0.0, 5_000, everybody),
        Trial("answers everybody: wrong in every third answer", own, wrong, 1 / 3, 5_000, everybody),
    ]
    with ProcessPoolExecutor() as pool:
        found = dict(zip((t.name for t in trials), pool.map(tried, trials), strict=True))
    got = {
        "S7.good_model_sent_off": found["the examined model itself"]["sent_off"],
        "S7.wrong_model_caught": found["wrong on purpose"]["sent_off"],
        "S7.third_wrong_caught": found["wrong in every third answer"]["sent_off"],
    }
    bars = {b["id"]: b for b in json.loads((ROOT / BARS).read_text(encoding="utf-8"))["bars"]}
    met = {k: v <= bars[k]["value"] if bars[k]["op"] == "<=" else v >= bars[k]["value"] for k, v in got.items()}
    report = {
        "eval": "S7.second_look", "rule": BARS, "seed": SEED, "trials": TRIALS, "part": part, "questions": len(rows),
        "bars": {k: {"bar": f"{bars[k]['op']} {bars[k]['value']}", "got": got[k], "passed": met[k]} for k in got},
        "models": found,
        "answers": {
            name: "sha256:" + hashlib.sha256(files.path(f"{part}-{name}.jsonl").read_bytes()).hexdigest()
            for name in (examined, another)
        },
    }  # fmt: skip
    text = json.dumps(report, indent=1, ensure_ascii=False) + "\n"
    print(text)
    Path(out).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1:])
