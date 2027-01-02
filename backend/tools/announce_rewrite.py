"""Announces the training of DocuMind's rewriter in the ledger, before it starts.

    python tools/announce_rewrite.py <data folder> <dev-summary.json> [--second <lessons.json>] [--write]

The data folder holds dataset.json, train.jsonl and dev.jsonl. `dev-summary.json` is rewrite_score.py on the development
questions with no student there yet. It fixes how many of the first results may hold the answer, by the rule in
evals/bars/2026-12-25-phase1-l4-method.json, and refuses when the exam can't tell the teacher from a model that is wrong
on purpose. Without --write it only shows the entry. It is written only when both cheaper ways are on record and neither
passed (ADR-0006, announce_rungs.py).

The jobs that train, pack and serve read what they do from this entry: which students, how they learn, what a reply
looks like and how it is served. So what was announced is what is done (ADR-0025).

`--second` is for the second round (ADR-0027): two students of one size, one of them taught by chosen lessons. The
original's time, the prices and every limit stay those of the first round, and so do the two cheaper ways, which were
tried on its data: the app asks in the same words. The first round has to have a result.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from choose_student import CASES, ROOT
from distill_core.shapes import Shape
from distill_evals.card import NotReady, fingerprint
from distill_evals.datasets import goldens_needed
from distill_evals.ledger import Entry, read
from distill_evals.rungs import EXISTING, INSTRUCTIONS, standing
from distill_evals.students import CHOICE, costs
from distill_learning.lessons import MEANT
from distill_learning.must_pass import blocking
from distill_learning.rewrite import ASKS, READS
from ledger import record
from make_card import EXTRA_MARGIN, RULE, prices_now, taught_by

SLICE = "documind/rewrite"
BARS = "evals/bars/2026-12-25-phase1-l4-method.json"
ADDED = "evals/bars/2026-12-25-phase1-l4-added-1.json"
SPEEDS = "results/2026-12-26-serving-speeds.json"
STUDENTS = [
    {"name": "0.8b", "model": "Qwen/Qwen3.5-0.8B", "revision": "2fc06364715b967f1860aea9cf38778875588b17"},
    {"name": "2b", "model": "Qwen/Qwen3.5-2B", "revision": "15852e8c16360a2fea060d615a32b45270f8a8fc"},
]
SECOND = [
    STUDENTS[0] | {"name": "0.8b-all", "learns": "train"},
    STUDENTS[0] | {"name": "0.8b-chosen", "learns": "lessons"},
]
DIFFERED = 0.097  # share of the questions on which the first student and its teacher were not both right or both wrong


def students_of(dataset: Mapping[str, Any]) -> list[dict[str, str]]:
    """Those of the round this data is of, for a rehearsal: it has no plan to read them from."""
    return SECOND if dataset.get("round", 1) > 1 else STUDENTS


# Where the adapters sit. Qwen3.5 mixes words by linear attention in three of every four layers, whose parts have other
# names. The first list had only those of ordinary attention, so the first round learnt in every fourth of these layers.
LAYERS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]
LAYERS += ["gate_proj", "up_proj", "down_proj"]
TRAINING: dict[str, Any] = {"rank": 16, "epochs": 2, "batch": 16, "rate": 2e-4, "seed": 0, "layers": LAYERS}
SERVED = {
    "server": "llama.cpp b13683",
    "weights": "Q8_0",
    "at_once": 32,
    "tokens_each": 1024,
    "settings": [
        *("--no-cache-prompt", "--cache-ram", "0", "--ctx-checkpoints", "0", "--backend-sampling"),
        *("--spec-type", "ngram-simple,draft-mtp", "--spec-draft-n-max", "4", "--spec-draft-p-min", "0.5"),
        *("--spec-ngram-simple-size-n", "2", "--spec-ngram-simple-size-m", "4"),
    ],
    "loads": [1, 2, 4, 8, 16, 32],
    # the likeliest word, as with temperature 0, without sorting all the others first
    "asks": ASKS | {"samplers": ["top_k"], "top_k": 1},
}


def places(summary: Mapping[str, Any]) -> int:
    """The smallest number of first results at which the exam tells a good rewrite from a wrong one."""
    if set(summary["all"]["about_the_subject"]) != {"raw", "wrong", "meant", "teacher"}:
        raise SystemExit("a student has already sat these questions: too late to choose how they are counted")
    for k in (1, 3, 5):
        by = summary["all"][f"in_first_{k}"]
        if by["teacher"] - by["wrong"] >= (RULE.control_gap or 0):
            return k
    raise SystemExit("the exam can't tell the teacher from a model that is wrong on purpose: nothing is trained yet")


def first_round(book: Sequence[Entry]) -> Entry:
    """The training before this one, which has to be over."""
    over = {e.body["of"] for e in book if e.kind == "result"}
    plans = [e for e in book if e.kind == "preregister" and e.body.get("slice") == SLICE and "students" in e.body]
    if not plans or plans[-1].seq not in over:
        raise NotReady("there is no first round in the ledger, or it has no result yet")
    return plans[-1]


def climbed_to_training(book: Sequence[Entry], dataset: str) -> None:
    """Nothing is trained while a cheaper way is untried, or has passed and its candidate has not sat the exam."""
    so_far = standing(book, SLICE, dataset)
    for rung, name in ((EXISTING, "an existing cheaper model"), (INSTRUCTIONS, "better instructions")):
        how = so_far.get(rung)
        if how in (None, "open", "passed"):
            what = {None: "is not in the ledger", "open": "is still open"}
            raise NotReady(f"rung {rung} ({name}) {what.get(how, 'passed: its candidate sits the exam first')}")


def measured_original(book: Sequence[Entry], dataset: str) -> dict[str, Any]:
    """The time and the tokens of the original as rung 1 wrote them down, before anything was tried against it."""
    found = [e.body for e in book if (e.body.get("rung"), e.body.get("slice")) == (EXISTING, SLICE)]
    found = [b for b in found if b["on"]["dataset"] == dataset]
    if not found:
        raise NotReady("rung 1 is not in the ledger, and it has what the original needs for a question")
    return dict(found[-1]["original"])


def shape_of(rows: Sequence[Mapping[str, Any]]) -> Shape:
    """What the teacher's replies have in common, learnt from the training questions alone."""
    shape = Shape.of(r["completion"][0]["content"] for r in rows)
    if shape is None or not all(name in dict(shape.fields) for name in READS):
        raise NotReady("the teacher's replies don't share one shape that the app can read")
    if lost := sum(shape.shorten(r["completion"][0]["content"]) is None for r in rows):
        raise NotReady(f"{lost} replies would not come back as they were")
    return shape


def again(before: Entry, lessons: Mapping[str, Any], dataset: Mapping[str, Any]) -> dict[str, Any]:
    """What the second round says in other words than the first."""
    if lessons["of"] != dataset["id"]:
        raise NotReady("these lessons were chosen from other training questions")
    n, unusable = lessons["lessons"], dataset["teacher_reply_unusable"]
    all_of_them, goldens = (dataset["rows"][part] - unusable.get(part, 0) for part in ("train", "golden"))
    enough = max(k for k in range(1000) if goldens_needed(k / 1000, RULE.margin) <= goldens) / 10
    notes = lessons["whose"].get(MEANT, 0)
    dev, spent = dataset["rows"]["dev"], dataset.get("practice", {}).get("added", 0)
    luck = 196 * math.sqrt(DIFFERED / dev)
    return {
        "after": before.seq,
        "students": SECOND,
        "lessons": dict(lessons),
        "goldens": goldens,
        "original_measured_on": before.body["dataset"],
        "experiment": "Can Qwen3.5-0.8B take over rewriting DocuMind's follow-up questions when it learns from more "
        "of them, in all of its layers, and does it help to learn only from rewrites with which the search found the "
        "answer?",
        "hypothesis": "The one of the two that sits the exam finds the right part of the document as often as "
        "gpt-oss-20b, within 3 points, and the exact answer within 5, at no more than a third of the cost and in no "
        "more than 1.1 times its time. We expect it to be the one taught by chosen lessons. If it is the other, a yes "
        "says nothing for choosing.",
        "why_two": f"After the first round (entry {before.seq}) the small model still handed questions on as they "
        "came. Its teacher does that too, and so does the small model untrained. The two here have the same size and "
        "settings. One "
        f"learns from every reply of the teacher ({all_of_them}), the other from {n} rewrites chosen by what "
        "DocuMind's search finds with them (adr/0027-learn-only-what-worked.md)"
        + (f", {notes} of them from the notes and the others the teacher's own" if notes else ", all the teacher's own")
        + ". Questions without a rewrite that finds the answer are left out there, so the second also learns from "
        "fewer questions and in fewer steps: that goes against choosing, and isn't corrected. How the two compare is "
        f"seen on the development questions only, where less than about {luck:.0f} points can be luck if they disagree "
        f"as often as the first student and its teacher did ({100 * DIFFERED:g}% of the questions). It is reported and "
        "decides nothing but which of them sits the exam.",
        "data": f"Made-up conversations about public documents: {all_of_them} calls to learn from, those of "
        f"the first round among them and the new ones pointing back more often, {dev} for development"
        + (f" ({spent} of them from the first round, its exam among them, which is over)" if spent else "")
        + f", {goldens} goldens from people, conversations and documents that no "
        "training and no earlier exam has seen. The teacher is gpt-oss-20b, run by us on Kaggle's "
        "free cards.",
        "training": f"LoRA rank {TRAINING['rank']}, {TRAINING['epochs']} epochs, batch {TRAINING['batch']}, "
        f"learning rate {TRAINING['rate']}, seed {TRAINING['seed']}, one card each, as in the first round. One thing "
        "is not: in the first round the adapters sat in only every fourth of the layers that mix words, because the "
        "parts of the others have other names in this model and the list didn't have them. Now they sit in all, in "
        "both students. So against the first round three things are new: the lessons, more questions, and this. The "
        "exam can't say which of them helped. The first of the two is trained a second time with another seed, only to "
        "see how much is luck: that one is never a candidate.",
        "stops": "The goldens stay closed and the result is `stopped` when no student is left by `choice`, and when "
        f"a yes is out of reach. The rule wants more goldens the more often student and teacher differ, and {goldens} "
        f"are enough for {enough:g}% of the questions. When they differ more often than that on the development "
        "questions already, no exam can end in a yes, so none is held. The job that holds the goldens works both out "
        "itself before it starts.",
        "original_note": "The time and the tokens of gpt-oss-20b at Groq are those measured on 26 Dec on 100 "
        "development questions of the first round. The limits come from them, and they aren't measured again.",
        "also_reported": "On the development questions, with the result: how far trainings with different seeds lie "
        "apart, and what 8 bits cost against the 16 it was trained in. The registration of 25 Dec also promises a "
        "repeat with the same seed and the exam in 16 bits. Those aren't done.",
        "known_weakness": "Of 40 answer keys of the first round's development questions, read by hand after its exam, "
        "29 marked words that answer the question, 5 in part and 6 did not. The new exam's keys are made the same way. "
        "They are the same for every model, but a difference on the exact answer looks about a seventh smaller than it "
        "is. No bar moves for that.",
    }


def entry(
    dataset: Mapping[str, Any],
    summary: Mapping[str, Any],
    original: Mapping[str, Any],
    shape: Shape,
    second: tuple[Entry, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    taught_by(dataset)
    if (summary.get("part"), summary.get("dataset")) != ("dev", dataset["id"]):
        raise NotReady("these are not the development questions of this data")
    k, rows = places(summary), dataset["rows"]
    learnt = rows["train"] - dataset["teacher_reply_unusable"]["train"]
    points = {"margin": f"{100 * RULE.margin:g}", "extra": f"{100 * EXTRA_MARGIN:g}"}
    dev = {w: summary["all"][f"in_first_{k}"][w] for w in ("raw", "wrong", "teacher", "meant")}
    prices = prices_now()
    dollars = costs(1.0, original["tokens"], prices["original"], 0.0)["original"] * 1e6
    names = " and ".join(s["model"].rpartition("/")[2] for s in STUDENTS)
    return {
        "slice": SLICE,
        "dataset": dataset["id"],
        "rule": asdict(RULE),
        "extra_margin": EXTRA_MARGIN,
        "places": k,
        "cases": fingerprint(ROOT / CASES),
        "prices": prices,
        "original": dict(original),
        "limits": {
            "p95_s": round(RULE.latency * original["p95_s"], 4),
            "usd_for_a_million_questions": round(RULE.cost * dollars, 2),
        },
        "students": STUDENTS,
        "training_settings": TRAINING,
        "shape": shape.body(),
        "served": SERVED,
        "experiment": f"Can {names.replace(' and ', ' or ')}, taught by gpt-oss-20b, take over rewriting DocuMind's "
        "follow-up questions?",
        "hypothesis": "After fine-tuning, one of them finds the right part of the document as often as gpt-oss-20b, "
        "within 3 points, and the exact answer within 5, at no more than a third of the cost and in no more than 1.1 "
        "times its time.",
        "why_two": "Before any training, 16 ways of serving published models were timed on one T4. The 2B missed the "
        f"time limit in all of them, the 0.8B by little ({SPEEDS}). Their size is the only difference between the two "
        "here, so what the smaller one costs in quality can be seen.",
        "replies": "Both learn to write the values of a reply alone, one on each line. Code puts the JSON around them "
        "before anybody reads it, in the exam and live alike (`shape`).",
        "data": f"Made-up conversations about public documents: {learnt} calls to learn from, {rows['dev']} for "
        f"development, {rows['golden']} goldens from people and conversations that are in neither. The teacher is "
        "gpt-oss-20b, run by us on Kaggle's free cards.",
        "training": f"LoRA rank {TRAINING['rank']}, {TRAINING['epochs']} epochs, batch {TRAINING['batch']}, learning "
        f"rate {TRAINING['rate']}, seed {TRAINING['seed']}, one card each. The 0.8B is trained a second time with "
        "another seed, only to see how much is luck: that one is never a candidate.",
        "choice": CHOICE,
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
        "stops": "The goldens stay closed and the result is `stopped` when no student is left by `choice`. The job "
        "that holds the goldens works this out itself before it starts.",
        "baselines": "The raw question without rewriting, and the chosen model untrained, which is asked for JSON. "
        "Reported, not compared for the decision.",
    } | (again(*second, dataset) if second else {})


if __name__ == "__main__":
    data = Path(sys.argv[1])
    dataset, summary = (json.loads(p.read_text(encoding="utf-8")) for p in (data / "dataset.json", Path(sys.argv[2])))
    learnt = [json.loads(x) for x in (data / "train.jsonl").read_text(encoding="utf-8").split("\n") if x]
    book, second, on = read(ROOT / "results" / "ledger.jsonl"), None, dataset["id"]
    if "--second" in sys.argv:
        chosen = json.loads(Path(sys.argv[sys.argv.index("--second") + 1]).read_text(encoding="utf-8"))
        second = first_round(book), chosen
        on = second[0].body["dataset"]
    body = entry(dataset, summary, measured_original(book, on), shape_of(learnt), second)
    print(json.dumps(body, indent=1, ensure_ascii=False))
    try:
        climbed_to_training(book, on)
    except NotReady as e:
        if "--write" in sys.argv[3:]:
            raise
        print(f"\nOnly shown, and not ready to be written: {e}.")
    if "--write" in sys.argv[3:]:
        print(record("preregister", body).line())
