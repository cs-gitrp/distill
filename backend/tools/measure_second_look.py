"""Whether a second look at live answers notices a wrong model, and leaves a good one alone (ADR-0011).

    python tools/measure_second_look.py <dev.jsonl> <answers of the examined model> <answers of another> [<out.json>]

`dev.jsonl` holds the development questions with the original's replies; the answers are those of rewrite_serve. Each
trial splits the questions in two halves. One stands for the exam, the live answers come from the other, and the
rollout itself decides. The bars: evals/bars/2026-12-29-phase7-second-look.json.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from typing import Any

from distill_control.rollout import Rollout, Stage
from distill_core.alike import alike, from_exam
from distill_learning.rewrite import READS, latest_message, reply_text

SEED, TRIALS = 20261229, 1000
BARS = "evals/bars/2026-12-29-phase7-second-look.json"
Pair = Mapping[str, float]


def first_question(prompt: str) -> str:
    return re.split(r"\nassistant: ", prompt.split("Conversation:\nuser: ", 1)[1], maxsplit=1)[0]


def compared(rows: Sequence[Mapping[str, Any]], said: Mapping[str, str]) -> list[Pair]:
    return [alike(said[r["request_id"]], reply_text(r["reply"]), READS) for r in rows]


def sent_off_after(exam: Sequence[Pair], live: Callable[[random.Random], Pair], looks: int, r: random.Random) -> int:
    """How many looks it took, or 0 when it went on answering."""
    rollout = Rollout("s", "m", "card", second=from_exam(exam, READS), stage=Stage.PRODUCTION)
    for n in range(1, looks + 1):
        rollout.looked(float(n), live(r))
        if rollout.stage is Stage.ROLLED_BACK:
            return n
    return 0


def trials(job: tuple[str, list[Pair], list[Pair], float, int]) -> tuple[str, dict[str, Any]]:
    """`other` answers in place of the examined model, in that share of the requests."""
    name, own, other, share, looks = job
    r, took = random.Random(f"{SEED} {name}"), []  # noqa: S311 - a draw, no secret
    for _ in range(TRIALS):
        order = r.sample(range(len(own)), len(own))
        exam, live = order[: len(own) // 2], order[len(own) // 2 :]

        def answer(r: random.Random, live: list[int] = live) -> Pair:
            i = r.choice(live)
            return other[i] if r.random() < share else own[i]

        took.append(sent_off_after([own[i] for i in exam], answer, looks, r))
    caught = sorted(n for n in took if n)
    slow = caught[int(0.9 * (len(caught) - 1))] if caught else None
    return name, {
        "sent_off": len(caught) / TRIALS, "within_looks": looks,
        "looks_it_took": {"half_of_the_time": median(caught) if caught else None, "slowest_tenth": slow},
    }  # fmt: skip


def main(args: Sequence[str]) -> None:
    dev, examined, another, *out = map(Path, args)
    rows = [json.loads(x) for x in dev.read_text(encoding="utf-8").splitlines()]
    texts = [json.dumps({"messages": r["prompt"]}) for r in rows]
    typed = {r["request_id"]: latest_message(t) for r, t in zip(rows, texts, strict=True)}
    first = {r["request_id"]: first_question(r["prompt"][0]["content"]) for r in rows}

    def answers(path: Path) -> dict[str, str]:
        return {a["request_id"]: a["text"] for a in map(json.loads, path.read_text(encoding="utf-8").splitlines())}

    def always(said: Mapping[str, str]) -> dict[str, str]:
        return {k: json.dumps({"question": q, "asks_for_opinion": False}) for k, q in said.items()}

    own, two = compared(rows, answers(examined)), compared(rows, answers(another))
    wrong, copied = compared(rows, always(first)), compared(rows, always(typed))
    jobs = [
        ("the examined model itself", own, own, 0.0, 500),
        ("wrong on purpose", own, wrong, 1.0, 60),
        ("wrong in every third answer", own, wrong, 1 / 3, 200),
        ("hands every question on as typed", own, copied, 1.0, 500),
        ("the bigger student in its place", own, two, 1.0, 500),
    ]
    with ProcessPoolExecutor(3) as pool:
        found = dict(pool.map(trials, jobs))
    got = {
        "S7.good_model_sent_off": found["the examined model itself"]["sent_off"],
        "S7.wrong_model_caught": found["wrong on purpose"]["sent_off"],
        "S7.third_wrong_caught": found["wrong in every third answer"]["sent_off"],
    }
    root = Path(__file__).resolve().parents[2]
    bars = {b["id"]: b for b in json.loads((root / BARS).read_text(encoding="utf-8"))["bars"]}
    met = {k: v <= bars[k]["value"] if bars[k]["op"] == "<=" else v >= bars[k]["value"] for k, v in got.items()}
    report = {
        "eval": "S7.second_look", "rule": BARS, "seed": SEED, "trials": TRIALS, "questions": len(rows),
        "bars": {k: {"bar": f"{bars[k]['op']} {bars[k]['value']}", "got": got[k], "passed": met[k]} for k in got},
        "models": found,
        "what_the_exam_would_say": {n: [f.at_most, f.allowed] for n, f in from_exam(own, READS).items()},
        "answers": {p.name: "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest() for p in (examined, another)},
    }  # fmt: skip
    text = json.dumps(report, indent=1, ensure_ascii=False) + "\n"
    print(text)
    if out:
        out[0].write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1:])
