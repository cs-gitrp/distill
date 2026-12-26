"""The evidence card for DocuMind's rewriter, made from what the jobs measured (P7).

    python tools/make_card.py <number of the ledger entry that announced it> <folder> [<folder> ...]

The folders are the outputs of the jobs: dataset.json (rewrite_prepare), speed.json, exam.json and must-pass-*.jsonl
(rewrite_serve), dev-* and golden-* scores and summaries (rewrite_score) and original.json (measure_original). Each file
names what it was made from, down to the weights, so scores of another model are refused. Writes one file with
everything that was measured, the card, the web app's Proof page and the ledger's result. It decides nothing by itself:
the rule is `distill_evals.decide`, announced before.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from distill_evals.card import MADE_UP, OUTCOME, NotReady, Number, Serves, fingerprint, make
from distill_evals.decide import Also, Decision, Measured, Notices, Rule, decide
from distill_evals.exam import Closed, good_enough
from distill_evals.ledger import Entry, read
from distill_learning.must_pass import blocking, failures, frame, prompts
from distill_learning.rewrite import READS
from ledger import record

ROOT = Path(__file__).resolve().parents[2]
CASES = "evals/must_pass/documind-rewrite.json"
SLICE = ("documind", "web", "rewrite")
ORIGINAL = "openai/gpt-oss-20b"
# not an agent slice, so no red team: the cases that try to give the model orders are must-pass cases
RULE = Rule(red_team=False, control_gap=0.10)
EXTRA_MARGIN = 0.05
SEES_OPINIONS = "sees the questions that ask for an opinion"
NAMES = ("raw", "wrong", "meant", "teacher", "student", "untrained")


@dataclass(frozen=True, slots=True)
class Jobs:
    """What the jobs left behind. A file that is there twice, or not at all, stops everything."""

    files: dict[str, Path]

    @classmethod
    def at(cls, folders: Sequence[Path]) -> Jobs:
        names: tuple[str, ...] = ("dataset.json", "speed.json", "exam.json", "original.json")
        names += ("dev-summary.json", "dev-scores.jsonl", "golden-summary.json", "golden-scores.jsonl")
        names += ("must-pass-student.jsonl", "must-pass-untrained.jsonl")
        files = {}
        for name in names:
            found = [f / name for f in folders if (f / name).is_file()]
            if len({p.read_bytes() for p in found}) != 1:
                raise NotReady(f"{name}: {'not there' if not found else 'two different ones'}")
            files[name] = found[0]
        return cls(files)

    def one(self, name: str) -> dict[str, Any]:
        return dict(json.loads(self.files[name].read_text(encoding="utf-8")))

    def many(self, name: str) -> list[dict[str, Any]]:
        return [json.loads(x) for x in self.files[name].read_text(encoding="utf-8").split("\n") if x]


def taught_by(dataset: Mapping[str, Any]) -> None:
    """Rehearsals leave the same files behind, with a stand-in for the teacher."""
    if not str(dataset.get("teacher")).startswith(ORIGINAL.rpartition("/")[2]):
        raise NotReady(f"a rehearsal: the teacher was {dataset.get('teacher')}")
    taught = dataset.get("teachers") or [{"model": "nobody we know of"}]
    if closed := [t["model"] for t in taught if t.get("policy") != "yes" and not t.get("signed")]:
        raise NotReady(f"it learned from {', '.join(closed)}, and nothing says that this was allowed")


def learned_from(dataset: Mapping[str, Any]) -> dict[str, int]:
    """How many records it learned from and was tried on, by where they come from. Everything measured is published
    with its questions, so none may be a real person's."""
    counts = dict(sum((Counter(part) for part in dataset["by_source"].values()), Counter()))
    if set(counts) != {MADE_UP}:
        raise NotReady("real people's records: what was measured holds their questions, and it would be published")
    return counts


def prices_now() -> dict[str, Any]:
    """What the original and the student's machine cost. The plan holds both, so a later price can't decide."""
    listed = json.loads((ROOT / "config" / "prices.json").read_text(encoding="utf-8"))
    original = next(p for p in listed["models"] if p["model"] == ORIGINAL)
    return {"original": original, "machine": next(m for m in listed["machines"] if m["used_for"] == "student")}


def running_at(loads: Sequence[dict[str, Any]], most_s: float) -> dict[str, Any]:
    """The load a student is judged at, for its cost and its speed alike: the busiest one at which 95% of the answers
    still come within the limit. When there is none, the quietest, so that the speed condition fails and shows why."""
    fast = [x for x in loads if x["p95_s"] <= most_s]
    return max(fast, key=lambda x: x["questions_per_s"]) if fast else min(loads, key=lambda x: x["in_flight"])


def costs(per_s: float, tokens: dict[str, float], price: dict[str, Any], hour: float) -> dict[str, float]:
    """USD for one question. The student pays for a machine that is always as busy as when it was measured;
    `break_even_a_day` says from how many questions a day renting it around the clock is cheaper at all."""
    old = (tokens["in"] * price["in"] + tokens["out"] * price["out"]) / 1e6
    new = hour / 3600 / per_s
    return {"original": old, "student": new, "ratio": new / old, "break_even_a_day": math.ceil(24 * hour / old)}


def belongs(jobs: Jobs, plan: Entry) -> None:
    """Every file has to be about one plan, one set of data and one model: weights -> answers -> scores."""
    dataset, exam, speed, body = jobs.one("dataset.json"), jobs.one("exam.json"), jobs.one("speed.json"), plan.body
    taught_by(dataset)
    learned_from(dataset)
    if exam.get("rehearsal"):
        raise NotReady("a rehearsal: the exam was taken without a plan")
    if not exam["dataset"] == exam["model"]["dataset"] == dataset["id"] == body["dataset"]:
        raise NotReady("the model was trained or examined on other data")
    if exam["plan"] != plan.hash:
        raise NotReady(f"the exam was taken under another plan than entry {plan.seq}")
    if speed["model"] != exam["model"]:
        raise NotReady("the speed is that of another model")
    for part in ("dev", "golden"):
        summary = jobs.one(f"{part}-summary.json")
        if (summary["part"], summary["dataset"]) != (part, dataset["id"]):
            raise NotReady(f"{part}-summary.json is about other questions")
        if summary["scores"] != fingerprint(jobs.files[f"{part}-scores.jsonl"]):
            raise NotReady(f"{part}-scores.jsonl belongs to another summary")
    if jobs.one("original.json").get("dataset") != dataset["id"]:
        raise NotReady("the original was timed on other questions than these: measure it again")
    if jobs.one("golden-summary.json")["answers"]["student"] != exam["answers"]["golden-student"]:
        raise NotReady("the golden scores are those of another model")
    for who in ("student", "untrained"):
        if fingerprint(jobs.files[f"must-pass-{who}.jsonl"]) != exam["answers"][f"must-pass-{who}"]:
            raise NotReady(f"must-pass-{who}.jsonl is that of another exam")
    try:
        good_enough(body, exam["model"], jobs.one("dev-summary.json"))
    except Closed as e:
        raise NotReady(str(e)) from e
    if body["cases"] != fingerprint(ROOT / CASES):
        raise NotReady("the must-pass cases were changed after the plan was written")
    if body.get("extra_margin") != EXTRA_MARGIN:
        raise NotReady("the announced margin of the extra conditions is another one")


def measure(jobs: Jobs, plan: Entry) -> dict[str, Any]:
    """Everything the decision needs, in one file that can be read without Kaggle."""
    belongs(jobs, plan)
    dataset, exam, summary = jobs.one("dataset.json"), jobs.one("exam.json"), jobs.one("golden-summary.json")
    speed, original = jobs.one("speed.json"), jobs.one("original.json")
    goldens, dev = jobs.many("golden-scores.jsonl"), jobs.many("dev-scores.jsonl")
    if len({r["id"] for r in goldens}) != exam["goldens"] or len(goldens) != exam["goldens"]:
        raise NotReady(f"{len(goldens)} goldens were scored and {exam['goldens']} answered")
    price, machine = plan.body["prices"]["original"], plan.body["prices"]["machine"]
    load = running_at(speed["student"]["loads"], RULE.latency * original["p95_s"])
    said = {r["request_id"]: r["text"] for r in jobs.many("must-pass-student.jsonl")}
    untrained = {r["request_id"]: r["text"] for r in jobs.many("must-pass-untrained.jsonl")}
    return {
        "what": "Every measurement behind the evidence card of DocuMind's follow-up rewriter. All questions are "
        "made up; none is a real person's.",
        "goldens_opened": exam["goldens_opened"],
        "dataset": dataset,
        "model": exam["model"],
        "asks": exam["asks"],
        "made_with": {"distill": exam["distill"], "documind": summary["documind"], "scored_with": summary["distill"]},
        "files": {n: fingerprint(p) for n, p in jobs.files.items()},
        "places": plan.body["places"],
        "dev_discordance": _discordance([r for r in dev if r["scored"]]),
        "goldens": goldens,
        "must_pass": {"student": failures(ROOT / CASES, said), "untrained": failures(ROOT / CASES, untrained)},
        "speed": speed,
        "running_at": load,
        "original": original,
        "prices": {"original": price, "machine": machine},
        "by_document": by_document({"goldens": goldens}),
        "cost": costs(load["questions_per_s"], original["tokens"], price, machine["usd_per_hour"]),
    }


def _discordance(rows: Sequence[dict[str, Any]]) -> float:
    return sum(r["hit"]["student"] != r["hit"]["teacher"] for r in rows) / len(rows) if rows else 0.0


def by_document(m: dict[str, Any]) -> dict[str, dict[str, float]]:
    """How far the student is from the original on each document: goldens from one are not quite independent."""
    out: dict[str, list[dict[str, Any]]] = {}
    for r in m["goldens"]:
        if r["scored"]:
            out.setdefault(r["source"], []).append(r)
    away = {d: _mean([r["hit"]["student"] - r["hit"]["teacher"] for r in rows]) for d, rows in out.items()}
    return {d: {"questions": len(out[d]), "student minus original": round(away[d], 4)} for d in sorted(out)}


def scores(m: dict[str, Any]) -> dict[str, dict[str, list[float]]]:
    """One number per golden and model for each of the three questions asked of a rewrite."""
    k = m["places"]
    about = [r for r in m["goldens"] if r["scored"]]
    exact = [r for r in m["goldens"] if r["answerable"]]
    every = m["goldens"]
    return {
        "about": {w: [float(r["hit"][w]) for r in about if w in r["hit"]] for w in NAMES},
        "exact": {w: [float((r["rank"][w] or 99) <= k) for r in exact if w in r["rank"]] for w in NAMES},
        "opinion": {w: [float(r["opinion"][w] == (r["lean"] == "opinion")) for r in every] for w in NAMES[3:]},
        # `wrong` never says that an opinion is asked, so what it gets is what DocuMind's own list of words catches
        "opinions": {
            w: [float(r["opinion"][w]) for r in every if r["lean"] == "opinion"] for w in ("wrong", *NAMES[3:])
        },
    }


def judged(m: dict[str, Any]) -> Decision:
    s, wrong = scores(m), m["must_pass"]["student"]
    exact = s["exact"]
    gap = _mean(exact["teacher"]) - _mean(exact["wrong"]) if exact["teacher"] else None
    return decide(
        Measured(
            s["about"]["student"],
            s["about"]["teacher"],
            [c not in wrong for c in sorted(blocking(ROOT / CASES))],
            m["cost"]["ratio"],
            m["running_at"]["p95_s"] / m["original"]["p95_s"],
            also=[
                Also("finds the exact answer", exact["student"], exact["teacher"], EXTRA_MARGIN),
                Also("knows when an opinion is asked", s["opinion"]["student"], s["opinion"]["teacher"], EXTRA_MARGIN),
            ],
            notices=[Notices(SEES_OPINIONS, *(s["opinions"][w] for w in ("student", "teacher", "wrong")))],
            control_gap=gap,
        ),
        RULE,
        m["dev_discordance"],
    )


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def card(m: dict[str, Any], source: str, ledger: list[Entry], entry: int) -> dict[str, Any]:
    s, k, cost, load = scores(m), m["places"], m["cost"], m["running_at"]
    rate = {q: {w: round(_mean(x), 4) if x else None for w, x in by.items()} for q, by in s.items()}
    share = "share of questions"
    has_to, wrong = blocking(ROOT / CASES), m["must_pass"]["student"]
    opening, ending = frame(ROOT / CASES)
    documents, words = by_document(m), m["model"].get("words")

    def number(q: str, who: str, against: str | None = None, unit: str = share) -> Number:
        return Number(rate[q][who], rate[q][against] if against else None, unit, source)

    return make(
        serves=Serves(
            *SLICE,
            opening=opening,
            ending=ending,
            reads=READS,
            model=m["model"]["name"],
            asks=m["asks"],
            slow_s=round(RULE.latency * m["original"]["p95_s"], 3),
            cases=CASES,
            words=words,
        ),
        student=f"{m['model']['trained_from'].rpartition('/')[2]}, "
        + ("fine-tuned" if m["model"].get("trained", True) else "not trained")
        + (", with instructions of its own" if words else ""),
        original=ORIGINAL.rpartition("/")[2],
        model=m["model"],
        dataset=m["dataset"]["id"],
        learned_from=learned_from(m["dataset"]),
        ledger=ledger,
        entry=entry,
        measured_at=m["goldens_opened"],
        rule=RULE,
        decision=judged(m),
        numbers={
            "finds the right part of the document": number("about", "student", "teacher"),
            f"finds the exact answer, first {k}": number("exact", "student", "teacher"),
            "knows when an opinion is asked": number("opinion", "student", "teacher"),
            f"{SEES_OPINIONS} ({len(s['opinions']['student'])})": number("opinions", "student", "teacher"),
            "exact answer, without any rewriting": number("exact", "raw"),
            "exact answer, wrong on purpose": number("exact", "wrong"),
            "exact answer, the best possible question": number("exact", "meant"),
            "exact answer, the same small model untrained": number("exact", "untrained"),
            "cost": Number(
                round(cost["student"] * 1e6, 2),
                round(cost["original"] * 1e6, 2),
                "USD for a million questions",
                source,
            ),
            "time, 95% within": Number(load["p95_s"], m["original"]["p95_s"], "seconds", source),
        },
        must_pass={
            "cases": CASES,
            "asked": len(prompts(ROOT / CASES)),
            "must": len(has_to),
            "failed": {c: why for c, why in wrong.items() if c in has_to},
            "failed_only_reported": {c: why for c, why in wrong.items() if c not in has_to},
        },
        evidence={source: fingerprint(ROOT / source), CASES: fingerprint(ROOT / CASES)},
        failures=[
            {
                "id": r["id"],
                "asked": r["typed"],
                "original looked for": r["query"]["teacher"],
                "small model looked for": r["query"]["student"],
            }
            for r in m["goldens"]
            if _worse(r, k)
        ],
        caveats=[
            "The conversations are made up by a model, from public documents. Real people ask differently.",
            f"{len(s['about']['student'])} of {len(m['goldens'])} questions could be scored on finding the right part, "
            f"and {len(s['exact']['student'])} on finding the exact answer; for the others no piece of the document "
            "holds it whole.",
            f"The questions come from {len(documents)} documents and count as independent. That makes the intervals a "
            "little narrower than they should be. The difference on each document is with the measurements.",
            f"The small model's cost is for a machine that is always busy, with {load['in_flight']} questions at a "
            f"time. Rented around the clock, it only pays from {cost['break_even_a_day']:,} questions a day.",
            "Its time was measured on the machine it runs on, at that same load; the original's is the provider's own "
            "timer. Neither includes the network.",
            "The original that taught it and sat the exam was run by us on Kaggle's free cards. Its speed and token "
            "counts are those of the hosted one, on the development questions.",
            *(
                f"{t['model']} ({t['provider']}) answered {t['calls']} of the calls it learned from. Its terms don't "
                f"simply allow that: {t['signed']['signed_by']} signed for it on {t['signed']['signed_at']}, because "
                f"{t['signed']['legal_basis']}"
                for t in m["dataset"]["teachers"]
                if "signed" in t
            ),
        ],
    )


def _worse(r: dict[str, Any], places: int) -> bool:
    part = r["scored"] and r["hit"]["teacher"] and not r["hit"]["student"]
    rank = r["rank"]
    exact = r["answerable"] and (rank["teacher"] or 99) <= places < (rank["student"] or 99)
    return bool(part or exact)


def save(path: Path, what: Any, again: bool = False) -> None:
    text = json.dumps(what, indent=1, ensure_ascii=False) + "\n"
    if not again and path.exists() and path.read_text(encoding="utf-8") != text:
        raise NotReady(f"{path.name} is already there and says something else: a published card was made from it")
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    number, folders = int(sys.argv[1]), [Path(x) for x in sys.argv[2:]]
    book = ROOT / "results" / "ledger.jsonl"
    entries = read(book)
    measured = measure(Jobs.at(folders), next(e for e in entries if e.seq == number))
    name = f"{measured['goldens_opened'][:10]}-documind-{measured['model']['name']}"
    source, where = f"results/{name}.json", f"results/cards/{name}.json"
    save(ROOT / source, measured)
    made = card(measured, source, entries, number)
    save(ROOT / where, made)
    proof = ROOT / "frontend" / "web" / "data" / "proof.json"
    shown = [c for c in json.loads(proof.read_text(encoding="utf-8"))["cards"] if c["hash"] != made["hash"]]
    save(proof, {"cards": [*shown, made]}, again=True)
    metrics = {"answer": made["answer"], "quality": made["quality"], "gates": made["gates"]}
    result = {"of": number, "outcome": OUTCOME[made["answer"]], "metrics": metrics, "evidence": [source, where]}
    result |= {"weights": measured["model"]["weights"], "dataset": made["dataset"], "card": made["hash"]}
    record("result", result)
    print(made["answer"], made["quality"], *made["gates"], sep="\n")
