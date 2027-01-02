"""Whether a model that gets one answer in twenty wrong after it went live is noticed (ADR-0011).

    python tools/measure_one_in_twenty.py <part> <model> <out.json> <folder> [<folder> ...]

The folders are those of measure_second_look.py. In each trial the real rollout sees copies in shadow, is started, and
gets second looks until it ends the rollout or the looks are over. It prints numbers and no question. The bars:
evals/bars/2027-01-02-phase7-one-in-twenty.json.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from statistics import median
from typing import Any

from choose_student import ROOT, Files
from distill_control.rollout import Rollout, Stage
from distill_core.alike import usual
from distill_learning.rewrite import READS
from measure_second_look import Pair, compared, first_question

SEED, TRIALS = 20270102, 300
BARS = "evals/bars/2027-01-02-phase7-one-in-twenty.json"
CARD = "the card of its exam"


@dataclass(frozen=True, slots=True)
class Trial:
    name: str
    own: list[Pair]
    wrong: list[Pair]
    share: float
    copies: int
    looks: int
    halves: bool = False  # its copies come from one half of the questions and its live answers from the other


def sent_off_after(t: Trial, r: random.Random) -> int:
    """How many looks it took, or 0 when it went on answering."""
    order = r.sample(range(len(t.own)), len(t.own))
    before, live = (order[::2], order[1::2]) if t.halves else (order, order)
    rollout = Rollout("s", "m", CARD, second=usual([t.own[i] for i in order], READS))
    for i in r.choices(before, k=t.copies):
        rollout.copied(t.own[i])
    rollout.start(0.0, CARD)
    rollout.stage = Stage.PRODUCTION
    for n, i in enumerate(r.choices(live, k=t.looks), start=1):
        rollout.looked(float(n), t.wrong[i] if r.random() < t.share else t.own[i])
        if rollout.stage is Stage.ROLLED_BACK:
            return n
    return 0


def tried(t: Trial) -> dict[str, Any]:
    took = [sent_off_after(t, random.Random(f"{SEED} {t.name} {n}")) for n in range(TRIALS)]  # noqa: S311 - no secret
    caught = sorted(n for n in took if n)
    slow = caught[ceil(0.9 * len(caught)) - 1] if caught else None
    return {
        "sent_off": round(len(caught) / TRIALS, 4), "after_copies": t.copies, "within_looks": t.looks,
        "looks_it_took": {"half_of_the_time": median(caught) if caught else None, "slowest_tenth": slow},
    }  # fmt: skip


def slipped(said: str, n: int) -> str:
    """The same answer with one number, or else one long word, that isn't right."""
    try:
        question = str(json.loads(said)["question"])
    except (ValueError, KeyError, TypeError):
        return said
    found = list(re.finditer(r"\d+", question)) or sorted(re.finditer(r"\w{5,}", question), key=lambda m: -len(m[0]))
    if not found:
        return said
    m = found[0]
    other = str(int(m[0]) + 1 + n % 7) if m[0].isdigit() else "something"
    return json.dumps({"question": question[: m.start()] + other + question[m.end() :], "asks_for_opinion": False})


def main(args: Sequence[str]) -> None:
    part, model, out, *folders = args
    files = Files([Path(f) for f in folders])
    rows = files.many(f"{part}.jsonl")
    said = {a["request_id"]: a["text"] for a in files.many(f"{part}-{model}.jsonl")}
    first = {r["request_id"]: first_question(r["prompt"][0]["content"]) for r in rows}
    own = compared(rows, said)
    wrong = compared(rows, {k: json.dumps({"question": q, "asks_for_opinion": False}) for k, q in first.items()})
    slips = compared(rows, {k: slipped(text, n) for n, (k, text) in enumerate(said.items())})
    trials = [
        Trial("S7.one_in_twenty_noticed", own, wrong, 1 / 20, 20_000, 10_000),
        Trial("S7.one_in_ten_noticed", own, wrong, 1 / 10, 5_000, 10_000),
        Trial("S7.good_model_after_shadow_sent_off", own, own, 0.0, 20_000, 20_000),
        Trial("one in twenty, after 5,000 copies", own, wrong, 1 / 20, 5_000, 10_000),
        Trial("one in twenty, after 1,000 copies", own, wrong, 1 / 20, 1_000, 10_000),
        Trial("one wrong word or number in every tenth answer", own, slips, 1 / 10, 20_000, 10_000),
        Trial("a good model that gets other questions than before", own, own, 0.0, 20_000, 10_000, halves=True),
    ]
    with ProcessPoolExecutor(2) as pool:
        found = dict(zip((t.name for t in trials), pool.map(tried, trials), strict=True))
    bars = json.loads((ROOT / BARS).read_text(encoding="utf-8"))["bars"]
    met = {}
    for b in bars:
        got = found[b["id"]]["sent_off"]
        passed = got <= b["value"] if b["op"] == "<=" else got >= b["value"]
        met[b["id"]] = {"bar": f"{b['op']} {b['value']}", "got": got, "passed": passed}
    answers = "sha256:" + hashlib.sha256(files.path(f"{part}-{model}.jsonl").read_bytes()).hexdigest()
    report = {
        "eval": "S7.one_in_twenty", "rule": BARS, "seed": SEED, "trials": TRIALS, "part": part, "questions": len(rows),
        "model": model, "answers": answers, "bars": met, "models": found,
    }  # fmt: skip
    text = json.dumps(report, indent=1, ensure_ascii=False) + "\n"
    print(text)
    Path(out).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1:])
