"""Make lessons of the tau2 conversations that `learning/kaggle/tau2_play.py` recorded (ADR-0028).

    python tools/tau2_lessons.py <folder with calls.jsonl, marks.jsonl and about.json> <folder to write to>

The way an app's own agent would go: the gateway's calls into the trace store, the mark told as the outcome of its run,
the runs read back as whole conversations. Only the ones that solved their task teach. Nothing is scrubbed, because the
customers are tau2's inventions; for real ones the store would refuse to keep text without a scrubber.

Refuses a recording of anything but the training tasks, and looks for exam tasks in it all the same.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from distill_core.store import Scrubbed, TraceStore
from distill_envs.episodes import how_it_went
from distill_envs.tau2 import refuse_exam, trouble
from distill_envs.whole import Talk, dataset_row, lesson, listen, solved
from distill_evals.teachers import Teachers, load
from distill_learning.exchange import read_reply, read_request
from distill_learning.recorded import events

ROOT = Path(__file__).resolve().parents[2]
TENANT, APP, TASK = "synthetic", "tau2", "telecom"
VERSION = 1


def as_it_is(run: str, request: bytes, reply: bytes) -> tuple[Scrubbed, Scrubbed]:
    """In the scrubber's place: the same form, every word kept."""
    sides = (json.dumps(x, ensure_ascii=False) for x in (read_request(request), read_reply(reply)))
    first, second = (Scrubbed(text, text, ()) for text in sides)
    return first, second


def lines(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def heard(folder: Path, marks: dict[str, dict[str, Any]]) -> tuple[list[Talk], Counter[str]]:
    batch = sorted((e for e in events(folder / "calls.jsonl") if e.run_id in marks), key=lambda e: e.at)
    latest = max(e.at for e in batch)
    store = TraceStore(":memory:", as_it_is, source="synthetic", clock=lambda: latest)
    for i in range(0, len(batch), 200):
        store.write(batch[i : i + 200])
    for run, mark in marks.items():
        store.note_outcome(TENANT, APP, run, {"success": json.dumps(bool(mark["solved"]))})
    outcomes = {run: how_it_went(store.outcome(TENANT, APP, run)) for run in marks}
    found = listen(store.training_rows(TENANT, TASK, APP), outcomes)
    store.close()
    return found.talks, found.left_out


def main(folder: Path, out: Path) -> dict[str, Any]:
    about = json.loads((folder / "about.json").read_text(encoding="utf-8"))
    if about["part"] != "train":
        raise SystemExit(f"these are conversations of the part {about['part']!r}: only the training tasks may teach")
    if not about["finished"]:
        raise SystemExit("the recording isn't finished: go on from it first")
    # a try that was played again because the customer broke isn't in the marks, so it teaches nothing either
    marks = {m["run_id"]: m for m in lines(folder / "marks.jsonl")}
    exam = json.loads((ROOT / "evals" / "exclusions" / "tau2" / "telecom.json").read_text(encoding="utf-8"))
    refuse_exam([m["task"] for m in marks.values()], exam["troubles"])
    talks, left_out = heard(folder, marks)
    whole = {t.run_id for t in talks if len(t.mine) == marks[t.run_id]["agent_turns"]}
    good = [t for t in solved(talks) if t.run_id in whole]
    teachers = Teachers(load(ROOT / "config" / "teachers.json"), "synthetic", "self-hosted")
    taught = teachers.check(dataset_row(t) for t in good)
    rows = [lesson(t) | {"task": marks[t.run_id]["task"], "trial": marks[t.run_id]["trial"]} for t in good]
    rows.sort(key=lambda r: (r["task"], r["trial"]))
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    solved_tasks = Counter(r["task"] for r in rows)
    report = {
        "id": "sha256:" + hashlib.sha256(f"{VERSION}\n{body}".encode()).hexdigest(),
        "lessons": len(rows),
        "turns": sum(len(r["mine"]) for r in rows),
        "conversations": len(marks),
        "solved": sum(bool(m["solved"]) for m in marks.values()),
        "solved_but_not_recorded_whole": sum(bool(m["solved"]) for run, m in marks.items() if run not in whole),
        "tasks": len({m["task"] for m in marks.values()}),
        "tasks_with_a_lesson": len(solved_tasks),
        "by_kind": dict(Counter(trouble(r["task"]).kind for r in rows).most_common()),
        "left_out": dict(left_out),
        "taught_by": taught,
        "by_source": {"train": {"synthetic": len(rows)}},
        "played": {k: about[k] for k in ("same", "who", "tau2", "distill", "agent", "customer")},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "lessons.jsonl").write_text(body, encoding="utf-8", newline="\n")
    (out / "dataset.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    where = Path(sys.argv[1])
    found = [where] if (where / "marks.jsonl").exists() else sorted({p.parent for p in where.rglob("marks.jsonl")})
    if len(found) != 1:
        raise SystemExit(f"one recording was expected in {where}, found {len(found)}")
    print(json.dumps(main(found[0], Path(sys.argv[2])), indent=1))
