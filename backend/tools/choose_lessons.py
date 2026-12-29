"""Keeps, for every training question, the rewrite with which DocuMind's search found the answer (ADR-0027).

    python tools/choose_lessons.py <folder for the lessons> <folder> [<folder> ...]

The folders hold the training set (train.jsonl, dataset.json), the notes and tries (rewrite_lessons.py: endings.jsonl,
train-try-*.jsonl) and what the search found (rewrite_score.py with PART=train: train-scores.jsonl, train-summary.json).
Writes lessons.jsonl, in the form of train.jsonl, and lessons.json: how many there are, whose words they are, and the
hash that the announcement names. It only counts and compares, so the same folders always give the same lessons.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from choose_student import Files
from distill_evals.card import NotReady
from distill_learning.dialogues import Dialogue
from distill_learning.lessons import MEANT, TEACHER, choose
from distill_learning.rewrite import question_of


def sha(body: bytes) -> str:
    return "sha256:" + hashlib.sha256(body).hexdigest()


def lessons(files: Files) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dataset, summary = files.one("dataset.json"), files.one("train-summary.json")
    rows = files.many("train.jsonl")
    ends = {d["id"]: d for d in files.many("endings.jsonl")}
    # an exam that got more questions has a new set, but its training part holds only rows that were scored before
    if summary["dataset"] not in (dataset["id"], dataset.get("before", {}).get("id")):
        raise NotReady("the scores are of another training set")
    for name, hashed in [*summary["answers"].items(), ("scores", summary["scores"])]:
        if sha(files.path(f"train-{name}.jsonl").read_bytes()) != hashed:
            raise NotReady(f"train-{name}.jsonl isn't what was scored")
    by_request = {
        name: {a["request_id"]: a["text"] for a in files.many(f"train-{name}.jsonl")}
        for name in sorted(summary["answers"])
    }
    places = {r["id"]: r["rank"] for r in files.many("train-scores.jsonl")}
    out, whose, where, copied = [], Counter[str](), Counter[int](), Counter[str]()
    for r in rows:
        talk = Dialogue.read(ends[r["run_id"]])
        own = r["completion"][-1]["content"]
        replies = {TEACHER: own} | {name: said[r["request_id"]] for name, said in by_request.items()}
        if talk.meant:
            replies[MEANT] = json.dumps({"question": talk.meant}, ensure_ascii=False)
        lesson = choose(talk, replies, places[r["request_id"]])
        typed = talk.turns[-1][1].strip()
        copied["the teacher"] += question_of(own) == typed
        if lesson is None:
            continue
        copied["the lessons"] += question_of(lesson.reply) == typed
        whose[lesson.by] += 1
        where[lesson.place] += 1
        out.append(r | {"completion": [{"role": "assistant", "content": lesson.reply}]})
    return out, {
        "of": dataset["id"],
        "questions": len(rows),
        "lessons": len(out),
        "whose": dict(whose.most_common()),
        "place_of_the_answer": dict(sorted(where.items())),
        "handed_on_as_typed": dict(copied),
        "scores": summary["scores"],
    }


def main(args: Sequence[str]) -> None:
    out, *folders = map(Path, args)
    made, about = lessons(Files(folders))
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in made)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lessons.jsonl").write_text(text, encoding="utf-8", newline="\n")
    about["id"] = sha(text.encode())
    (out / "lessons.json").write_text(json.dumps(about, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(about, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
