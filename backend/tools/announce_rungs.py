"""The two rungs before training, in the ledger: what will be tried, written before, and what came out (ADR-0024).

    python tools/announce_rungs.py existing <dataset.json> <dev-summary.json> <original.json> [--write]
    python tools/announce_rungs.py instructions <dataset.json> <dev-summary.json> [--write]
    python tools/announce_rungs.py result <1 or 2> <folder> [<folder> ...] [--write]

`dev-summary.json` is rewrite_score.py on the development questions with nobody's answers but the original's, and
`original.json` comes from measure_original.py. `existing` works out from prices, companies and terms which models may
be asked at all; when none may, the rung is skipped, and the entry says why for each. The folders of a `result` are
those with dataset.json, train.jsonl, dialogues.jsonl, original.json, rung.json with everything beside it, and the
dev-* scores of the candidates. Without --write the entry is only shown.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from announce_rewrite import places
from choose_student import CASES, ROOT
from distill_core.frames import Frame, Swap
from distill_evals.card import NotReady, fingerprint
from distill_evals.decide import Gate
from distill_evals.ledger import Entry, read
from distill_evals.rungs import (
    EXISTING,
    INSTRUCTIONS,
    SKIPPED,
    best,
    existing,
    on_development,
    outcome,
    plan_of,
    rates,
    sees_opinions,
    standing,
)
from distill_evals.students import costs, running_at
from distill_learning.copied import Said
from distill_learning.dialogues import Dialogue
from distill_learning.must_pass import blocking, failures, frame
from distill_learning.prompt_search import faults, given, seen_by_it, show_again, who_asked
from ledger import record
from make_card import (
    EXTRA_MARGIN,
    ORIGINAL,
    RULE,
    learned_from,
    prices_now,
    save,
    taught_by,
)

SLICE, APP = "documind/rewrite", "documind"
BARS = "evals/bars/2026-12-26-phase4-rungs.json"
PRICES, COMPANIES = "config/prices.json", "config/companies.json"
SEARCH = {
    "library": "gepa 0.1.4",
    "small_model": "Qwen/Qwen3.5-2B, not trained",
    "improving_model": "gpt-oss-20b, run by us",
    "questions_asked_at_most": 600,
    "questions_with_notes": 120,
    "choosing_questions": 40,
    "at_a_time": 5,
    "finalists": 3,
    "minutes_at_most": 80,
    "seed": 0,
}
Body = dict[str, Any]


def _of(path: str) -> Any:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def _start(dataset: Mapping[str, Any], summary: Mapping[str, Any], book: Sequence[Entry], rung: int) -> Body:
    """What both plans fix, and that there may be one now."""
    taught_by(dataset)
    learned_from(dataset)
    if (summary.get("part"), summary.get("dataset")) != ("dev", dataset["id"]):
        raise NotReady("these are not the development questions of this data")
    so_far = standing(book, SLICE, dataset["id"])
    if so_far.get(rung, SKIPPED) != SKIPPED:  # one that was skipped asked nobody anything
        raise NotReady(f"rung {rung} is in the ledger for this data ({so_far[rung]}): another try needs new questions")
    if rung == INSTRUCTIONS and so_far.get(EXISTING) in (None, "open", "passed"):
        raise NotReady(f"rung 1 comes first, and the ledger has it as: {so_far.get(EXISTING, 'nothing')}")
    return {
        "slice": SLICE,
        "rung": rung,
        "on": {"dataset": dataset["id"], "part": "dev", "questions": dataset["rows"]["dev"]},
        "places": places(summary),
        "cases": fingerprint(ROOT / CASES),
        "bars": BARS,
    }


def _timed(original: Body, dataset: str) -> Body:
    """What the original needs for a question. It is written down before anything is tried against it: timed again on a
    slow day, it would be easier to beat."""
    if original.get("dataset") != dataset:
        raise NotReady("the original was timed on other questions than these: measure it again")
    kept = ("provider", "timer", "measured", "questions", "p50_s", "p95_s", "waited_in_the_queue_p50_s", "tokens")
    return {k: original[k] for k in kept}


def _behind(margin: float, questions: int) -> str:
    """How many questions a margin leaves: with a few hundred of them, points sound finer than they are."""
    return f"at most {max(k for k in range(questions + 1) if k / questions < margin - 1e-9)} of {questions}"


def _planned(body: Body, summary: Mapping[str, Any]) -> Body:
    """The conditions, the same for both rungs."""
    k, found, prices = body["places"], summary["all"], prices_now()
    was = body["original"]
    dollars = costs(1.0, was["tokens"], prices["original"], 0.0)["original"] * 1e6
    return body | {
        "rule": json.loads(json.dumps(asdict(RULE))),
        "extra_margin": EXTRA_MARGIN,
        "prices": prices,
        "limits": {
            "p95_s": round(RULE.latency * was["p95_s"], 4),
            "usd_for_a_million_questions": round(RULE.cost * dollars, 2),
        },
        "eval": "DocuMind's own code reads each reply and searches with it, as in every other test of this slice. The "
        f"exact answer has to be in the first {f'{k} results' if k > 1 else 'result'}.",
        "bar": f"All of, on the development questions: less than {100 * RULE.margin:g} points behind the original on "
        f"the right part of the document ({_behind(RULE.margin, found['scored'])}), "
        f"less than {100 * EXTRA_MARGIN:g} on the exact answer ({_behind(EXTRA_MARGIN, found['answerable'])}) and on "
        f"seeing that an opinion is asked ({_behind(EXTRA_MARGIN, found['questions'])}); "
        f"all {len(blocking(ROOT / CASES))} must-pass cases; cost at most {RULE.cost:.2f} and p95 time at most "
        f"{RULE.latency:g} times the original's, which `limits` has in dollars and seconds.",
        "decision_rule": "A program decides, written before: on_development() in "
        "backend/evals/src/distill_evals/rungs.py. If all conditions hold, the candidate sits the exam next, with a "
        "plan of its own, and nothing is trained before that. If not, the ladder goes on.",
    }


def rung_1(
    dataset: Mapping[str, Any], summary: Mapping[str, Any], original: Body, book: Sequence[Entry]
) -> tuple[str, Body]:
    """(kind of entry, entry). Skipping is a decision that rests on the lists alone; asking is an experiment."""
    body = _start(dataset, summary, book, EXISTING)
    if original["model"] != ORIGINAL or original["tokens"].get("thinking") is None:
        raise NotReady("original.json doesn't say how much of the original's replies nobody reads: measure it again")
    prices, was = _of(PRICES), _timed(original, dataset["id"])
    provider = prices_now()["original"]["provider"]
    found = existing(prices, _of(COMPANIES), APP, original["tokens"], (ORIGINAL, provider), RULE.cost)
    body |= {
        "original": was,
        "looked_at": [asdict(x) | {"in_the_way": list(x.in_the_way)} for x in found],
        "lists": {p: fingerprint(ROOT / p) for p in (PRICES, COMPANIES)},
    }
    if all(x.in_the_way for x in found):
        cheap = [f"{x.model} at {x.provider}" + (f" through {x.via}" if x.via else "") for x in found]
        cheap = [name for name, x in zip(cheap, found, strict=True) if x.cost <= RULE.cost]
        return "decision", body | {
            "outcome": SKIPPED,
            "decision": "Rung 1, an existing cheaper model, is skipped for DocuMind's rewriter: none was asked.",
            "why": f"Of {len(found)} offers on the price list, {len(cheap)} could cost at most {RULE.cost:.0%} of "
            f"today's model{': ' if cheap else ''}{', '.join(cheap)}. As things stand none of those may be asked: "
            "another company would see people's questions, or its terms were not read or leave something for the owner "
            "to vouch for. The reason for each is in `looked_at`, by the rule of ADR-0024. How good they are is not "
            "known. A yes from the owner opens the rung again.",
        }
    free = {(x.model, x.provider, x.via) for x in found if not x.in_the_way}
    rows = [p for p in (*prices["models"], *prices["offers"]) if (p["model"], p["provider"], p.get("via")) in free]
    names = ", ".join(f"{p['model']} at {p['provider']}" for p in rows)
    return "preregister", _planned(body, summary) | {
        "candidates": rows,
        "experiment": f"Can a cheaper model that already exists take over rewriting DocuMind's follow-ups: {names}?",
        "hypothesis": "One of them is less than 3 points behind gpt-oss-20b on finding the right part of the document, "
        "and less than 5 on the exact answer.",
        "data": f"Made-up conversations about public documents: the {dataset['rows']['dev']} development questions.",
    }


def rung_2(dataset: Mapping[str, Any], summary: Mapping[str, Any], book: Sequence[Entry]) -> Body:
    body = _start(dataset, summary, book, INSTRUCTIONS)
    rung_1 = [e.body for e in book if (e.body.get("rung"), e.body.get("slice")) == (EXISTING, SLICE)]
    was = next(b["original"] for b in reversed(rung_1) if b["on"]["dataset"] == dataset["id"])
    return _planned(body | {"original": was}, summary) | {
        "search": SEARCH,
        "experiment": "Do better instructions make the untrained Qwen3.5-2B good enough for DocuMind's follow-ups?",
        "hypothesis": "With other words before and after the conversation it is less than 3 points behind gpt-oss-20b "
        "on finding the right part of the document, and less than 5 on the exact answer.",
        "data": "Made-up conversations about public documents. The search learns from training questions only. For at "
        f"least {SEARCH['questions_with_notes']} of them gpt-oss-20b, which wrote the conversations, notes at the "
        "start of the job which words of the document answer the last question: the recording has that only for the "
        "questions that models are judged on. The "
        f"{dataset['rows']['dev']} development questions choose between its finalists and give the number. The goldens "
        "are not read.",
        "stops": f"After {SEARCH['questions_asked_at_most']} questions put to the small model, or "
        f"{SEARCH['minutes_at_most']} minutes into the job. Instructions with text "
        "copied from a conversation lose, whatever they score.",
    }


class Found:
    """The files in some folders. One that is there twice and differs, or isn't there, stops everything."""

    def __init__(self, folders: Sequence[Path]) -> None:
        self._folders = folders

    def path(self, name: str) -> Path:
        found = [f / name for f in self._folders if (f / name).is_file()]
        if len({p.read_bytes() for p in found}) != 1:
            raise NotReady(f"{name}: {'not there' if not found else 'two different ones'}")
        return found[0]

    def one(self, name: str) -> Body:
        return dict(json.loads(self.path(name).read_text(encoding="utf-8")))

    def many(self, name: str) -> list[Body]:
        return [json.loads(x) for x in self.path(name).read_text(encoding="utf-8").split("\n") if x]


def _belongs(files: Found, plan: Entry, rung: Body, summary: Body) -> None:
    """Plan -> answers -> scores: every file has to be about the same questions and the same candidates."""
    data = plan.body["on"]["dataset"]
    if rung.get("rehearsal") or rung["plan"] != plan.hash:
        raise NotReady(f"these candidates were not tried under entry {plan.seq}")
    if not rung["dataset"] == summary["dataset"] == data or summary["part"] != "dev":
        raise NotReady("the scores are about other questions")
    if summary["scores"] != fingerprint(files.path("dev-scores.jsonl")):
        raise NotReady("dev-scores.jsonl belongs to another summary")
    if plan.body["cases"] != fingerprint(ROOT / CASES):
        raise NotReady("the must-pass cases were changed after the plan was written")
    for name, c in rung["candidates"].items():
        if summary["answers"].get(name) != c["answers"]:
            raise NotReady(f"the scores of {name} are those of other answers")
        if fingerprint(files.path(f"must-pass-{name}.jsonl")) != c["must_pass"]:
            raise NotReady(f"must-pass-{name}.jsonl is that of another candidate")
    for name in ("notes", "tries") if plan.body["rung"] == INSTRUCTIONS else ():
        if fingerprint(files.path(f"{name}.jsonl")) != rung[name]:
            raise NotReady(f"{name}.jsonl is that of another search")


def _nothing_copied(files: Found, candidates: Mapping[str, Body]) -> None:
    """Looked at again here, because what comes out is published: everything that the improving model was shown."""
    if not any(c.get("words") for c in candidates.values()):
        return
    app, train = Frame(*frame(ROOT / CASES)), files.many("train.jsonl")
    talks = {d["id"]: Dialogue(**d) for name in ("dialogues.jsonl", "notes.jsonl") for d in files.many(name)}
    said = Said(seen_by_it(train, talks), given(app))
    show_again(said, files.many("tries.jsonl"), who_asked(train, talks))
    for name, c in candidates.items():
        if not c.get("words"):
            continue
        swap = Swap.load(c["words"])
        if swap.old != app:
            raise NotReady(f"{name} stands in for other words than DocuMind's")
        if wrong := faults(swap.new, said):
            raise NotReady(f"{name} breaks a rule and can't be a finalist: {wrong}")


def _cost_and_time(c: Mapping[str, Any], plan: Entry, original: Body, loads: Sequence[int] = ()) -> Body:
    """Against today's model. None when the job had no time left for all of its `loads`: which one is the busiest that
    is still quick enough, nobody knows then."""
    price, machine = plan.body["prices"]["original"], plan.body["prices"]["machine"]
    if hosted := c.get("hosted"):
        paid = next(
            p for p in plan.body["candidates"] if all(p.get(k) == c["model"][k] for k in ("model", "provider", "via"))
        )
        old, new = (
            (t["in"] * p["in"] + t["out"] * p["out"]) / 1e6
            for t, p in ((original["tokens"], price), (hosted["tokens"], paid))
        )
        return {"cost": new / old, "time": hosted["p95_s"] / original["p95_s"], "read_at": hosted}
    if [x["in_flight"] for x in c["loads"]] != list(loads):
        return {"cost": None, "time": None, "read_at": None}
    load = running_at(c["loads"], RULE.latency * original["p95_s"])
    usd = costs(load["questions_per_s"], original["tokens"], price, machine["usd_per_hour"])
    return {"cost": usd["ratio"], "time": load["p95_s"] / original["p95_s"], "read_at": load}


def judged(files: Found, plan: Entry) -> Body:
    """Everything measured on the development questions, without a word of any conversation."""
    dataset, original, rung, summary = (
        files.one(f) for f in ("dataset.json", "original.json", "rung.json", "dev-summary.json")
    )
    taught_by(dataset)
    learned_from(dataset)
    _belongs(files, plan, rung, summary)
    if _timed(original, dataset["id"]) != plan.body["original"]:
        raise NotReady("original.json is not the measurement of the original that the plan names")
    _nothing_copied(files, rung["candidates"])
    rows, k = files.many("dev-scores.jsonl"), plan.body["places"]
    if len(rows) != plan.body["on"]["questions"]:
        raise NotReady(f"{len(rows)} questions were scored, and the plan is for {plan.body['on']['questions']}")
    teacher, has_to = rates(rows, "teacher", k), sorted(blocking(ROOT / CASES))
    gates: dict[str, tuple[Gate, ...]] = {}
    shown = {}
    for name, c in rung["candidates"].items():
        said = {r["request_id"]: r["text"] for r in files.many(f"must-pass-{name}.jsonl")}
        wrong = failures(ROOT / CASES, said)
        mine, paid = rates(rows, name, k), _cost_and_time(c, plan, original, rung.get("loads_asked", ()))
        right = [case not in wrong for case in has_to]
        gates[name] = on_development(mine, teacher, right, paid["cost"], paid["time"], RULE, EXTRA_MARGIN)
        shown[name] = {
            "model": c["model"], "words": c.get("words"), "outcome": outcome(gates[name]), "rates": mine,
            "sees_opinions": sees_opinions(rows, name), "conditions": [asdict(g) for g in gates[name]],
            "must_pass_failed": wrong, **paid,
        }  # fmt: skip
    chosen = best(gates)
    return {
        "what": f"Rung {plan.body['rung']} of the ladder for DocuMind's follow-up rewriter, on the development "
        "questions. All questions are made up; none is a real person's.",
        "plan": plan.seq,
        "chosen": chosen,
        "outcome": outcome(gates[chosen]),
        "places": k,
        "original": {"rates": teacher, "sees_opinions": sees_opinions(rows, "teacher"), "measured": original},
        "candidates": shown,
        "search": rung.get("search"),
        "card_hours": round(rung["minutes"] / 60, 2) if "minutes" in rung else None,
        "dataset": dataset,
        "made_with": {"distill": summary.get("distill"), "documind": summary.get("documind")},
    }


def result(made: Body, plan: Entry, where: str) -> Body:
    c = made["candidates"][made["chosen"]]
    return {
        "of": plan.seq,
        "outcome": made["outcome"],
        "metrics": {
            "rung": plan.body["rung"],
            "chosen": made["chosen"],
            "conditions": c["conditions"],
            "original": made["original"]["rates"],
            "every candidate": {n: x["rates"] for n, x in made["candidates"].items()},
            "sees_opinions": {
                n: x["sees_opinions"] for n, x in ({"original": made["original"]} | made["candidates"]).items()
            },
            "search": made["search"],
            "card_hours": made["card_hours"],
        },
        "evidence": [where, BARS],
    }


def main(args: list[str]) -> None:
    write, (command, *rest) = "--write" in args, [a for a in args if a != "--write"]
    book = read(ROOT / "results" / "ledger.jsonl")
    if command == "result":
        files = Found([Path(x) for x in rest[1:]])
        plan = plan_of(book, SLICE, files.one("dataset.json")["id"], int(rest[0]))
        where = f"results/{datetime.now(UTC):%Y-%m-%d}-documind-rewrite-rung-{rest[0]}.json"
        measured = judged(files, plan)
        kind, body = "result", result(measured, plan, where)
        if write:
            save(ROOT / where, measured)
    elif command == "existing":
        kind, body = rung_1(_json(rest[0]), _json(rest[1]), _json(rest[2]), book)
    else:
        kind, body = "preregister", rung_2(_json(rest[0]), _json(rest[1]), book)
    print(json.dumps(body, indent=1, ensure_ascii=False))
    print(record(kind, body).line() if write else f"\nOnly shown. With --write this becomes a `{kind}` in the ledger.")


def _json(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main(sys.argv[1:])
