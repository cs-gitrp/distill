"""Which trained student sits the exam, by the rule that was announced with the training (ADR-0025).

    python tools/choose_student.py <folder> [<folder> ...]

The folders hold what the trial left (rewrite_serve with PART=dev: trial.json and must-pass-<student>.jsonl) and its
scores (rewrite_score: dev-summary.json and dev-scores.jsonl). The job that holds the goldens and the evidence card call
`look` themselves, so nobody has to copy a name from here.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from distill_evals.card import NotReady, fingerprint
from distill_evals.datasets import goldens_needed
from distill_evals.decide import LEAST_DISCORDANCE, Gate, Rule
from distill_evals.exam import Closed
from distill_evals.ledger import Entry, read
from distill_evals.students import choose, out, raw_behind, tried
from distill_learning.must_pass import blocking, failures

ROOT = Path(__file__).resolve().parents[2]
CASES = "evals/must_pass/documind-rewrite.json"


class Files:
    """What jobs left behind, in some folders and those below. A file that is there twice and differs, or isn't there,
    stops everything."""

    def __init__(self, folders: Sequence[Path]) -> None:
        self._found = [p for folder in folders for p in folder.rglob("*") if p.is_file()]

    def path(self, name: str) -> Path:
        found = [p for p in self._found if p.name == name]
        if len({p.read_bytes() for p in found}) != 1:
            raise NotReady(f"{name}: {'not there' if not found else 'two different ones'}")
        return found[0]

    def one(self, name: str) -> dict[str, Any]:
        return dict(json.loads(self.path(name).read_text(encoding="utf-8")))

    def many(self, name: str) -> list[dict[str, Any]]:
        return [json.loads(x) for x in self.path(name).read_text(encoding="utf-8").split("\n") if x]


@dataclass(frozen=True, slots=True)
class Look:
    """How each student did on the development questions, and which one goes on (None: the goldens stay closed)."""

    plan: str
    chosen: str | None
    why: str | None
    students: dict[str, dict[str, Any]]

    @property
    def model(self) -> dict[str, Any]:
        if self.chosen is None:
            raise Closed(str(self.why))
        return dict(self.students[self.chosen]["model"])


def look(files: Files, plan: Entry, root: Path = ROOT) -> Look:
    """Plan -> weights -> answers -> scores: every file has to be about the same questions and the same students."""
    trial, summary, body = files.one("trial.json"), files.one("dev-summary.json"), plan.body
    names = [s["name"] for s in body["students"]]
    if trial.get("rehearsal") or trial["plan"] != plan.hash:
        raise NotReady(f"these students were not tried under entry {plan.seq}")
    if not trial["dataset"] == summary["dataset"] == body["dataset"] or summary["part"] != "dev":
        raise NotReady("the scores are about other questions")
    if summary["scores"] != fingerprint(files.path("dev-scores.jsonl")):
        raise NotReady("dev-scores.jsonl belongs to another summary")
    if body["cases"] != fingerprint(root / CASES):
        raise NotReady("the must-pass cases were changed after the plan was written")
    if sorted(trial["students"]) != sorted(names):
        raise NotReady(f"the plan is for {', '.join(names)}, and tried were {', '.join(trial['students'])}")
    rows, has_to = files.many("dev-scores.jsonl"), sorted(blocking(root / CASES))
    gates: dict[str, tuple[Gate, ...]] = {}
    shown = {}
    for name in names:
        s = trial["students"][name]
        _announced(body, name, s["model"])
        if summary["answers"].get(name) != s["answers"]["dev"]:
            raise NotReady(f"the scores of {name} are those of other answers")
        if fingerprint(files.path(f"must-pass-{name}.jsonl")) != s["answers"]["must-pass"]:
            raise NotReady(f"must-pass-{name}.jsonl is that of another student")
        wrong = failures(root / CASES, {r["request_id"]: r["text"] for r in files.many(f"must-pass-{name}.jsonl")})
        gates[name] = tried(body, rows, name, [case not in wrong for case in has_to], s["loads"])
        shown[name] = {"model": s["model"], "conditions": [asdict(g) for g in gates[name]], "must_pass_failed": wrong}
    raw = raw_behind(body, rows)
    for name in names:
        shown[name]["out"] = out(gates[name], raw)
    try:
        chosen, why = choose(gates, raw), None
        if goldens := body.get("goldens"):  # plans from the second round on
            can_settle(goldens, discordance([r for r in rows if r["scored"]], chosen), Rule(**body["rule"]).margin)
    except Closed as e:
        chosen, why = None, str(e)
    return Look(plan.hash, chosen, why, shown)


def discordance(rows: Sequence[Mapping[str, Any]], student: str) -> float:
    """On how many of these questions only one of student and teacher finds the right part of the document."""
    return sum(r["hit"][student] != r["hit"]["teacher"] for r in rows) / len(rows) if rows else 0.0


def can_settle(goldens: int, apart: float, margin: float) -> None:
    """`decide` says yes only with enough goldens for how often the two models differ, on the goldens or in development.
    When development alone asks for more than there are, no result can be a yes, and opening them would use them up."""
    if (needed := goldens_needed(max(apart, LEAST_DISCORDANCE), margin)) > goldens:
        raise Closed(
            f"on {100 * apart:.1f}% of the development questions only one of the two finds the right part, and to show "
            f"the margin then takes {needed} goldens. There are {goldens}, so they stay closed. The result is `stopped`"
        )


def _announced(plan: Mapping[str, Any], name: str, model: Mapping[str, Any]) -> None:
    """The student is one that the plan describes: from these weights, on this data, with this shape of a reply."""
    student = next(s for s in plan["students"] if s["name"] == name)
    said = {"trained_from": student["model"], "revision": student["revision"], "dataset": plan["dataset"]}
    said |= {"shape": plan["shape"], "packed": plan["served"]["weights"], "settings": plan["training_settings"]}
    for what, announced in said.items():
        if model.get(what) != announced:
            raise NotReady(f"{name} has another {what} than the plan: {model.get(what)!r}")


if __name__ == "__main__":
    files = Files([Path(x) for x in sys.argv[1:]])
    data = files.one("trial.json")["dataset"]
    plans = [e for e in read(ROOT / "results" / "ledger.jsonl") if e.kind == "preregister" and e.body.get("students")]
    found = look(files, next(e for e in reversed(plans) if e.body["dataset"] == data))
    print(json.dumps(asdict(found), indent=1, ensure_ascii=False))
