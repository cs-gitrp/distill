"""tau2's telecom exam, from the plan to the result (D3, ADR-0028).

    python tools/tau2_exam.py announce <folder> [--write]     before anything is trained
    python tools/tau2_exam.py sit <folder> <who> <game.json>  asked by the job before it opens the exam
    python tools/tau2_exam.py score <folder> [--write]        when all three have played

`<folder>` holds the outputs of the jobs, each in a folder of its own: `tau2_play.py` leaves about.json and marks.jsonl,
`tau2_lessons.py` dataset.json, `tau2_sft.py` a json beside each packed model.

`announce` needs the lessons and the teacher's practice with both ways of thinking. It picks the way by the registered
rule and writes down everything the later jobs have to keep to. `sit` says who may play the exam: the teacher, the
student that solved more of the practice tasks, and that student's untrained model. Without an open plan, or with
anything played or trained in another way than the plan says, nobody.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from distill_evals.card import fingerprint
from distill_evals.exam import Closed
from distill_evals.ledger import Entry, problems, read
from distill_evals.public_exam import by_the_hour, by_the_token, judged, pick, tries
from distill_evals.tries import pass_k
from ledger import record

ROOT = Path(__file__).resolve().parents[2]
SLICE = "tau2/telecom"
BARS = "evals/bars/2026-12-29-phase3-tau2.json"
ORIGINAL = "openai/gpt-oss-20b"
EFFORTS = ("low", "medium")  # the cheaper one first: it wins if they are level
STUDENTS = [  # the smaller one first, for the same reason
    {"name": "2b", "model": "Qwen/Qwen3.5-2B", "revision": "15852e8c16360a2fea060d615a32b45270f8a8fc"},
    {"name": "4b", "model": "Qwen/Qwen3.5-4B", "revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"},
]
TRAINING = {"rank": 16, "rate": 1e-4, "epochs": 3, "batch": 4, "longest": 16384, "seed": 1}
GAME = ("customer", "task", "tau2", "llama_cpp", "most_tokens", "people")  # the same for whoever plays
TRIES = {"teacher": 4, "student": 4, "student-untrained": 1}


@dataclass(frozen=True)
class Run:
    about: dict[str, Any]
    marks: list[dict[str, Any]]


def runs(folder: Path) -> list[Run]:
    found = []
    for path in sorted(folder.rglob("about.json")):
        about = json.loads(path.read_text(encoding="utf-8"))
        with (path.parent / "marks.jsonl").open(encoding="utf-8") as f:
            found.append(Run(about, [json.loads(line) for line in f]))
    return found


def models(folder: Path) -> dict[str, dict[str, Any]]:
    """The packed students, by name."""
    beside = [p.with_suffix(".json") for p in sorted(folder.rglob("*.gguf"))]
    found = [json.loads(p.read_text(encoding="utf-8")) for p in beside if p.exists()]
    return {m["student"]: m for m in found}


def played(among: Sequence[Run], part: str, who: str, many: int) -> Run:
    """The one finished run of this part by this player."""
    found = [r for r in among if (r.about["part"], r.about["who"]) == (part, who)]
    if len(found) != 1:
        raise Closed(f"{len(found)} runs of {who} on the part {part!r}: there has to be one")
    about = found[0].about
    if not about["finished"]:
        raise Closed(f"{who} hasn't finished the part {part!r}")
    if about["tries"] != many:
        raise Closed(f"{who} tried each task {about['tries']} times on the part {part!r}, not {many}")
    return found[0]


def same_game(about: Mapping[str, Any], game: Mapping[str, Any], who: str) -> None:
    if odd := [k for k in GAME if about.get(k) != game[k]]:
        raise Closed(f"{who} played another game than the plan's: {', '.join(odd)}")


def tasks_of(run: Run) -> list[str]:
    return sorted({m["task"] for m in run.marks})


def prices() -> dict[str, Any]:
    """The plan holds them, so a later price can't decide."""
    listed = json.loads((ROOT / "config" / "prices.json").read_text(encoding="utf-8"))
    teacher = next(p for p in listed["models"] if p["model"] == ORIGINAL)
    off = next(d for d in listed["discounts"] if d["provider"] == teacher["provider"] and ORIGINAL in d["models"])
    return {
        "teacher": teacher,
        "read_before": off,
        "machine": next(m for m in listed["machines"] if m["used_for"] == "student"),
    }


# before the training


def thinks(agent: Mapping[str, Any]) -> str | None:
    asked = agent["args"].get("extra_body", {}).get("chat_template_kwargs", {})
    effort: str | None = asked.get("reasoning_effort")
    return effort


def plan(practised: Sequence[Run], dataset: Mapping[str, Any]) -> dict[str, Any]:
    by = {e: played([r for r in practised if thinks(r.about["agent"]) == e], "practice", "teacher", 1) for e in EFFORTS}
    game = {k: by["low"].about[k] for k in GAME}
    same_game(by["medium"].about, game, "the teacher that thinks 'medium'")
    effort = pick({e: r.marks for e, r in by.items()})
    agent, taught = by[effort].about["agent"], dataset["played"]
    if (taught["who"], taught["agent"]) != ("teacher", agent):
        raise Closed(f"the lessons have to come from the teacher that thinks {effort!r}")
    if any(taught[k] != game[k] for k in ("tau2", "customer")):
        raise Closed("the lessons come from another game than the practice")
    if {source for part in dataset["by_source"].values() for source in part} != {"synthetic"}:
        raise Closed("only tau2's own customers may teach here")
    registered = json.loads((ROOT / BARS).read_text(encoding="utf-8"))
    names = " or ".join(s["model"].rpartition("/")[2] for s in STUDENTS)
    practice = tasks_of(by["low"])
    return {
        "slice": SLICE,
        "dataset": dataset["id"],
        "bars": {"file": BARS, "sha256": fingerprint(ROOT / BARS)},
        "game": game,
        "teacher": {
            "effort": effort,
            "agent": agent,
            "practice_solved": {e: sum(m["solved"] for m in r.marks) for e, r in by.items()},
        },
        "practice_tasks": practice,
        "students": STUDENTS,
        "training_settings": TRAINING,
        "prices": prices(),
        "experiment": f"Can {names}, taught by gpt-oss-20b, take over serving the customers of tau2's telecom tasks?",
        "hypothesis": "After learning from conversations in which gpt-oss-20b solved the customer's trouble, one of "
        "them solves the exam's tasks as often as gpt-oss-20b, within 5 points, for at most a third of the cost.",
        "data": f"tau2's 74 training tasks, played by gpt-oss-20b with invented customers. {dataset['lessons']} solved "
        f"conversations of {dataset['conversations']}, about {dataset['tasks_with_a_lesson']} of the tasks, are the "
        f"lessons: {dataset['turns']} turns. {len(practice)} other tasks are for the choices before the exam. No "
        "combination of faults is in two of the three sets.",
        "training": f"LoRA rank {TRAINING['rank']}, {TRAINING['epochs']} epochs, {TRAINING['batch']} conversations for "
        f"each step, learning rate {TRAINING['rate']}, seed {TRAINING['seed']}. A whole conversation is one lesson, "
        f"and only the agent's turns are learnt. One longer than {TRAINING['longest']} tokens is left out and counted.",
        "choice": "The student that solves more of the practice tasks sits the exam, the smaller one if they are "
        "level. One whose training or packing doesn't finish is out.",
        "eval": "tau2's own mark for its 40 exam tasks: the state of the phone and of the account at the end. Four "
        "tries for the teacher and the student, one for the untrained student. Each plays once.",
        "cost": "For the first try of every task. The teacher: its tokens at the list price, with the discount for "
        "those that our own server had read before. The student: how long one T4 needs for the same conversations "
        f"played again, {game['people']} at once and without waiting for customers, on a server that hasn't seen "
        "them. What its card took in the exam itself, waiting included, is published beside it.",
        "bar": "; ".join(f"{b['id']}: {b['metric']} {b['op']} {b['value']:g}" for b in registered["bars"]),
        "decision_rule": "All bars met: passed. One missed: missed. Undecided if the teacher solves less than 30% of "
        "the exam's conversations, whatever else comes out, and if the bars are met by a student that isn't better "
        "than before its training (the 95% interval over tasks has to be above zero). A program decides, written "
        "before: judged() in backend/evals/src/distill_evals/public_exam.py.",
        "stops": "If no student can be packed and served, the exam stays closed and the result is `stopped`.",
    }


def open_plan(book: Sequence[Entry]) -> Entry:
    """The one announced tau2 experiment that has no result yet."""
    if found := problems(list(book)):
        raise Closed(f"the ledger is broken: {found[0]}")
    over = {e.body["of"] for e in book if e.kind == "result"}
    plans = [e for e in book if e.kind == "preregister" and e.body.get("slice") == SLICE and e.seq not in over]
    if len(plans) != 1:
        raise Closed(f"{len(plans)} open plans for {SLICE} in the ledger: there has to be one")
    if plans[0].body["bars"]["sha256"] != fingerprint(ROOT / BARS):
        raise Closed("the bars aren't those that were announced")
    return plans[0]


# before the exam


def as_announced(model: Mapping[str, Any], body: Mapping[str, Any]) -> None:
    name = model["student"]
    student = next((s for s in body["students"] if s["name"] == name), None)
    if student is None or (model["trained_from"], model["revision"]) != (student["model"], student["revision"]):
        raise Closed(f"{name} isn't one of the announced students")
    if model["rehearsal"] or (model["dataset"], model["settings"]) != (body["dataset"], body["training_settings"]):
        raise Closed(f"{name} wasn't trained as announced")


def chosen(body: Mapping[str, Any], packed: Mapping[str, Mapping[str, Any]], practised: Sequence[Run]) -> str:
    """The student that sits the exam. Every one that exists has practised, with the weights that would sit it."""
    if not packed:
        raise Closed("no trained student is here")
    for name in packed:
        as_announced(packed[name], body)
    found = {}
    for name in [s["name"] for s in body["students"] if s["name"] in packed]:
        run = played(practised, "practice", name, 1)
        same_game(run.about, body["game"], name)
        if run.about["agent"]["weights"] != packed[name]["weights"]:
            raise Closed(f"{name} practised with other weights")
        if tasks_of(run) != body["practice_tasks"]:
            raise Closed(f"{name} practised on other tasks than the teacher")
        found[name] = run.marks
    return pick(found)


def sit(folder: Path, who: str, game: Mapping[str, Any], book: Sequence[Entry]) -> dict[str, Any]:
    if who not in TRIES:
        raise Closed(f"only {', '.join(TRIES)} may sit the exam")
    announced = open_plan(book)
    body = announced.body
    same_game(game, body["game"], who)
    seat = {"plan": announced.hash, "tries": TRIES[who], "effort": body["teacher"]["effort"]}
    if who == "teacher":
        return seat | {"who": "teacher"}
    return seat | {"who": chosen(body, models(folder), runs(folder)) + who.removeprefix("student")}


# after it


def score(folder: Path, book: Sequence[Entry]) -> dict[str, Any]:
    announced = open_plan(book)
    body, every, packed = announced.body, runs(folder), models(folder)
    name = chosen(body, packed, every)
    who = {"teacher": "teacher", "student": name, "student-untrained": f"{name}-untrained"}
    sat = {role: played(every, "exam", player, TRIES[role]) for role, player in who.items()}
    weights = {"student": packed[name]["weights"], "student-untrained": packed[name]["untrained"]}
    for role, run in sat.items():
        same_game(run.about, body["game"], role)
        if run.about["plan"] != announced.hash:
            raise Closed(f"the {role} played by another plan")
        if role in weights and run.about["agent"]["weights"] != weights[role]:
            raise Closed(f"the {role} played with other weights")
    if sat["teacher"].about["agent"] != body["teacher"]["agent"]:
        raise Closed("the teacher didn't play as in the plan")
    solved = {role: tries(run.marks, TRIES[role]) for role, run in sat.items()}
    paid, again = body["prices"], sat["student"].about["replay"]
    first = [m for m in sat["teacher"].marks if m["trial"] == 0]
    if (again["conversations"], again["at_once"]) != (len(first), body["game"]["people"]):
        raise Closed("the student's conversations weren't played again as announced")
    hour = paid["machine"]["usd_per_hour"]
    usd = (
        by_the_token(first, paid["teacher"], paid["read_before"]["off"]),
        by_the_hour(again["seconds"], again["conversations"], hour),
    )
    registered = json.loads((ROOT / BARS).read_text(encoding="utf-8"))
    r = judged(solved["teacher"], solved["student"], solved["student-untrained"], usd, registered)
    return {
        "what": "gpt-oss-20b, a small model that learned from it, and that small model before it learned, on the 40 "
        "exam tasks of tau2's telecom domain. gpt-oss-20b also plays every customer. All of them are invented.",
        "plan": {"entry": announced.seq, "hash": announced.hash},
        "outcome": r.outcome,
        "bars": [asdict(g) for g in r.bars],
        "conditions": [asdict(g) for g in r.conditions],
        "student": {k: packed[name][k] for k in ("student", "name", "weights", "trained_from", "revision")},
        "student_minus_teacher": asdict(r.against_teacher),
        "trained_minus_untrained_first_try": asdict(r.against_untrained),
        "usd_for_a_conversation": {
            "teacher": usd[0],
            "student": usd[1],
            "student_waiting_for_customers_included": by_the_hour(
                sat["student"].about["played_s"], len(sat["student"].marks), hour
            ),
        },
        "played_again": again,
        "players": {role: about_a_player(run, solved[role]) for role, run in sat.items()},
        "practice_solved": body["teacher"]["practice_solved"]
        | {n: sum(m["solved"] for m in played(every, "practice", n, 1).marks) for n in packed},
    }


def about_a_player(run: Run, solved: Mapping[str, Sequence[bool]]) -> dict[str, Any]:
    marks = run.marks
    kinds = {kind: [m["solved"] for m in marks if m["kind"] == kind] for kind in sorted({m["kind"] for m in marks})}
    shares = {k: pass_k(solved, k).share for k in range(1, run.about["tries"] + 1)}
    each = ("agent_turns", "agent_in", "agent_read_before", "agent_out", "seconds")
    return {
        "conversations": len(marks),
        "solved_in_all_of_k_tries": {str(k): asdict(share) if share else None for k, share in shares.items()},
        "solved_by_kind": {kind: round(sum(those) / len(those), 3) for kind, those in kinds.items()},
        "ended": dict(Counter(m["ended"] for m in marks).most_common()),
        "customers_replaced": sum(m["again"] for m in marks),
        "each": {k: round(sum(m[k] for m in marks) / len(marks), 1) for k in each},
    }


def result(found: Mapping[str, Any], where: str) -> dict[str, Any]:
    kept = ("student", "bars", "conditions", "student_minus_teacher", "usd_for_a_conversation")
    metrics = {k: found[k] for k in kept}
    return {"of": found["plan"]["entry"], "outcome": found["outcome"], "metrics": metrics, "evidence": [where]}


def main(command: str, folder: Path, *more: str) -> None:
    book = read(ROOT / "results" / "ledger.jsonl")
    if command == "sit":
        print(json.dumps(sit(folder, more[0], json.loads(Path(more[1]).read_text(encoding="utf-8")), book)))
    elif command == "announce":
        lessons = sorted(folder.rglob("dataset.json"))
        if len(lessons) != 1:
            raise Closed(f"{len(lessons)} sets of lessons in {folder}: there has to be one")
        body = plan(runs(folder), json.loads(lessons[0].read_text(encoding="utf-8")))
        print(json.dumps(body, indent=1, ensure_ascii=False))
        if "--write" in more:
            print(record("preregister", body).line())
    elif command == "score":
        text = json.dumps(found := score(folder, book), indent=1, ensure_ascii=False)
        print(text)
        if "--write" in more:
            where = f"results/{datetime.now(UTC).date()}-d3-tau2-telecom.json"
            (ROOT / where).write_text(text + "\n", encoding="utf-8", newline="\n")
            print(record("result", result(found, where)).line())
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    try:
        main(sys.argv[1], Path(sys.argv[2]), *sys.argv[3:])
    except Closed as e:
        raise SystemExit(f"no: {e}") from None
