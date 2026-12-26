"""Does the arithmetic behind judges hold? Made-up judges and people whose truth is known, against the bars in
evals/bars/2026-12-26-phase2-p3-correction.json and the ones added after a review. It says nothing about a real judge.

    python tools/measure_judging.py practice <out.json> [samples]    as often as needed, while the intervals are chosen
    python tools/measure_judging.py score <out.json>                 once, and only the code named in
                                                                     evals/judging/chosen-2.json
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from distill_envs.judged import ITEMS, kappa
from distill_evals import agreement, corrected, tries
from distill_evals.corrected import A_DIFFERENCE, A_RATE, Array, Codes, Estimate, codes, counts_for, estimate

ROOT = Path(__file__).resolve().parents[2]
BARS = (
    "evals/bars/2026-12-26-phase2-p3-correction.json",
    "evals/bars/2026-12-26-phase2-p3-correction-added-1.json",
)
CHOSEN = ROOT / "evals" / "judging" / "chosen-2.json"
SEEDS = {"practice": 1, "score": 20261227}
SAMPLES = 4_000
TASKS = 1_000
LABELS = (50, 200, 500)
MARGIN = 0.03
ALIKE = 0.3  # correlation of success within a conversation
SHARED = 0.5  # of a judge's mistakes in one, in a world with conversations
# says yes to a good answer, to a bad one: about the student (or the only model), and about the original
GOOD = (0.95, 0.10)
JUDGES = {
    "good": (GOOD, GOOD),
    "biased": ((0.99, 0.50), GOOD),
    "useless": ((0.5, 0.5), (0.5, 0.5)),
    "always yes": ((1.0, 1.0), (1.0, 1.0)),
    "worse than chance": ((0.3, 0.7), (0.3, 0.7)),
}
LONG = 150  # tasks of the one long run, where the others stand alone
CANDIDATES = {"lenient": ((0.99, 0.40), 0.8), "middling": ((0.95, 0.25), 0.5)}  # says yes, and the rate they read
NAMES = ("rate", "kappa", "good", "alike", "wrong", "margin")  # numbers that say which cell it is
KAPPAS = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
GOOD_SHARES = (0.5, 0.8, 0.9, 0.97)
WAYS = ("corrected", "labels alone", "ppi", "as published", "judge alone", "corrected if biased")
RNG = np.random.Generator
Talks = bool | int | str  # every task alone, conversations of 1 to 8, so many of one size, or one long run


# the made-up world


def conversations(r: RNG, talks: Talks, tasks: int = TASKS) -> Codes:
    if not talks:
        return np.arange(tasks, dtype=np.intp)
    if talks == "one long run":
        return np.maximum(0, np.arange(tasks, dtype=np.intp) - LONG + 1)
    if talks is not True:
        return np.arange(tasks, dtype=np.intp) * int(talks) // tasks
    return np.repeat(np.arange(tasks), r.integers(1, 9, tasks))[:tasks].astype(np.intp)


def chance(r: RNG, talk: Codes, share: float) -> Array:
    """A number from 0 to 1 per task; with this chance it is the one of its conversation."""
    together: Array = r.random(int(talk.max()) + 1)[talk]
    return np.where(r.random(len(talk)) < share, together, r.random(len(talk)))


def read_by(r: RNG, good: Array, talk: Codes, says_yes: tuple[float, float], talks: Talks) -> Array:
    luck = chance(r, talk, SHARED if talks else 0.0)
    return (luck < np.where(good > 0, *says_yes)).astype(np.float64)


def world(
    r: RNG, judge: str, talks: Talks, rate: float, gap: float | None, alike: float = ALIKE, tasks: int = TASKS
) -> tuple[Array, Array, Codes, float]:
    """What is true and what the judge says per task, the conversations, and the rate or difference behind it. `gap`
    None: one model."""
    talk = conversations(r, talks, tasks)
    luck = chance(r, talk, math.sqrt(alike) if talks else 0.0)
    of_student, of_original = JUDGES[judge]
    if gap is None:
        good = (luck < rate).astype(np.float64)
        return good, read_by(r, good, talk, of_student, talks), talk, rate
    differ = 0.20 if rate == 0.5 else 0.05
    lost = (differ - gap) / 2  # by the student alone; the rest of `differ` it wins
    both = (luck >= differ) & (luck < differ + rate - lost)
    original = (both | (luck < lost)).astype(np.float64)
    student = (both | ((luck >= lost) & (luck < differ))).astype(np.float64)
    said = read_by(r, student, talk, of_student, talks) - read_by(r, original, talk, of_original, talks)
    return student - original, said, talk, gap


def as_published(people: Array, judge: Array, drawn: Any) -> Estimate:
    """PPI++ with the interval of the papers and of their package ppi_py: every task independent, a normal curve."""
    y, f, rest = people[drawn], judge[drawn], judge[~drawn]
    n, left = len(y), len(rest)
    both = float(((y - y.mean()) * (f - f.mean())).mean())
    trust = min(1.0, max(0.0, both / float(judge.var()) / (1 + n / left))) if judge.var() else 0.0
    off = y - trust * f
    mean = float(off.mean() + trust * rest.mean())
    reach = corrected.Z * math.sqrt(off.var() / n + trust**2 * rest.var() / left)
    return Estimate(mean, mean - reach, mean + reach, n)


# one cell each


def correction(cell: tuple[int, int, int, str, bool, float, float | None, int]) -> dict[str, Any]:
    seed, at, samples, judge, talks, rate, gap, labels = cell
    r = np.random.default_rng([seed, 1, at])
    made_up = A_RATE if gap is None else A_DIFFERENCE
    held, width, passed = (dict.fromkeys(WAYS, 0.0) for _ in range(3))
    trust = 0.0
    kinds = np.zeros(TASKS, dtype=np.intp)
    everything = np.ones(TASKS, dtype=bool)
    for _ in range(samples):
        good, said, talk, truth = world(r, judge, talks, rate, gap)
        drawn = np.zeros(TASKS, dtype=bool)
        drawn[r.choice(TASKS, labels, replace=False)] = True
        best = estimate(good, said, drawn, talk, kinds, made_up)
        judge_alone = estimate(said, said, everything, talk, kinds, made_up, 0.0).of
        bias = estimate(said - good, said, drawn, talk, kinds, A_DIFFERENCE, 0.0).of
        found = (
            best.of,
            estimate(good, said, drawn, talk, kinds, made_up, 0.0).of,
            estimate(good, said, drawn, talk, kinds, made_up, 1.0).of,
            as_published(good, said, drawn),
            judge_alone,
            best.of if bias.low > 0 or bias.high < 0 else judge_alone,
        )
        trust += best.trust
        for way, e in zip(WAYS, found, strict=True):
            held[way] += e.low <= truth + 1e-9 and e.high >= truth - 1e-9
            width[way] += e.high - e.low
            passed[way] += e.low > -MARGIN + 1e-9
    where = {"judge": judge, "conversations": talks, "rate": rate, "labels": labels}
    if gap is not None:
        where["student"] = "3 points worse" if gap else "as good"
    out: dict[str, Any] = {
        **where,
        "holds": {w: round(held[w] / samples, 4) for w in WAYS},
        "width": {w: round(width[w] / samples, 4) for w in WAYS},
        "trust": round(trust / samples, 3),
    }
    if gap is not None:
        out["let_through"] = {w: round(passed[w] / samples, 4) for w in WAYS}
    return out


def few(cell: tuple[int, int, int, str, Talks, float, float, float | None]) -> dict[str, Any]:
    """200 labels from few conversations, or many of them from one. "Before" is the interval as it was until the review:
    a made-up item weighed one task, however many tasks came from one conversation. The shares are of the samples that
    got an interval: a few have so many labels from the long run that they are refused."""
    seed, at, samples, judge, talks, alike, rate, gap = cell
    r = np.random.default_rng([seed, 4, at])
    made_up = A_RATE if gap is None else A_DIFFERENCE
    held, width, passed = (np.zeros(2) for _ in range(3))
    kinds, refused = np.zeros(TASKS, dtype=np.intp), 0
    for _ in range(samples):
        good, said, talk, truth = world(r, judge, talks, rate, gap, alike)
        drawn = np.zeros(TASKS, dtype=bool)
        drawn[r.choice(TASKS, ITEMS, replace=False)] = True
        if counts_for(talk[drawn]) < corrected.LEAST_CONVERSATIONS:
            refused += 1
            continue
        now = estimate(good, said, drawn, talk, kinds, made_up).of
        with mock.patch.object(corrected, "heavy", lambda _: 1.0):
            before = estimate(good, said, drawn, talk, kinds, made_up).of
        held += [e.low <= truth + 1e-9 and e.high >= truth - 1e-9 for e in (now, before)]
        width += [e.high - e.low for e in (now, before)]
        passed += [e.low > -MARGIN + 1e-9 for e in (now, before)]
    out = {"judge": judge, "conversations": talks, "alike": alike, "rate": rate, "student": "none"}
    if gap is not None:
        out["student"] = "3 points worse"
    for name, found in (("holds", held), ("width", width), ("let_through", passed)):
        if name != "let_through" or gap is not None:
            shares = np.round(found / (samples - refused), 4).tolist()
            out |= dict(zip((name, f"{name}_before"), shares, strict=True))
    return out | {"refused": round(refused / samples, 4)}


def mistakes(kappa: float, good: float) -> float:
    """How often a judge is wrong, on either side, to have this kappa when this share is good."""
    low, high = 0.0, 0.5
    for _ in range(60):
        e = (low + high) / 2
        yes = good * (1 - e) + (1 - good) * e
        by_chance = good * yes + (1 - good) * (1 - yes)
        low, high = (e, high) if (1 - e - by_chance) / (1 - by_chance) > kappa else (low, e)
    return (low + high) / 2


FINE = Estimate(0.0, -0.01, 0.01, 200)
TRIED = agreement.Calibration(
    judge="made up", model="made up", question="made up", tasks="made up", frame="", nth=1, listed=TASKS, drawn=0,
    items=0, conversations=0.0, unclear=0, too_late=0, second_label=0, judge_cant_tell=0, kappa=FINE, bias=FINE,
    people=None, order=FINE, padding=FINE, orders=FINE, at="",
)  # fmt: skip


def gate(people: Any, judge: Any, talk: Any) -> agreement.Calibration:
    """The real gate, for a judge that nothing but its mistakes can stop."""
    names = np.array(["no", "yes"])
    found = agreement.agreement(names[people].tolist(), names[judge].tolist(), talk.tolist())
    n = len(people)
    second = int(min(people.sum(), n - people.sum()))
    return replace(TRIED, drawn=n, items=n, conversations=counts_for(talk), second_label=second, kappa=found)


def gated(cell: tuple[int, int, int, float | None, float, Talks]) -> dict[str, Any]:
    """A judge with this true kappa (None: it says yes to everything) before the gate, with 200 labels, and tried
    again with 50 more until it passes or has 400. Also the best of five such judges on the same labels."""
    seed, at, samples, kappa, good, talks = cell
    r = np.random.default_rng([seed, 2, at])
    wrong = 0.0 if kappa is None else mistakes(kappa, good)
    held = through = again = one_of_five = unsure = 0
    retry = kappa in (0.60, 0.65) and good == 0.5
    for _ in range(samples):
        talk = conversations(r, talks)
        order = r.permutation(TASKS)
        truth = (chance(r, talk, math.sqrt(ALIKE) if talks else 0.0) < good).astype(np.intp)

        def judged(truth: Any = truth, talk: Codes = talk) -> Any:
            if kappa is None:
                return np.ones(TASKS, dtype=np.intp)
            return np.where(chance(r, talk, SHARED if talks else 0.0) < wrong, 1 - truth, truth)

        said, first = judged(), order[:ITEMS]
        found = gate(truth[first], said[first], talk[first])
        held += found.kappa.low <= (kappa or 0.0) <= found.kappa.high
        passes = found.answer == "may"
        through += passes
        unsure += found.answer == "cant_tell"
        if retry:
            more = (order[:n] for n in (250, 300, 350, 400))
            again += passes or any(gate(truth[m], said[m], talk[m]).answer == "may" for m in more)
            others = (judged() for _ in range(4))
            one_of_five += passes or any(gate(truth[first], o[first], talk[first]).answer == "may" for o in others)
    out = {
        "kappa": "always yes" if kappa is None else kappa,
        "good": good,
        "conversations": talks,
        "through": round(through / samples, 4),
        "cant_tell": round(unsure / samples, 4),
        "refused": round(1 - (through + unsure) / samples, 4),
        "kappa_interval_holds": round(held / samples, 4),
    }
    if retry:
        out |= {
            "through_when_tried_again": round(again / samples, 4),
            "one_of_five_through": round(one_of_five / samples, 4),
        }
    return out


def rare(cell: tuple[int, int, int, float, float]) -> dict[str, Any]:
    """A judge that is wrong this often before the gate, where nearly every answer is good."""
    seed, at, samples, good, wrong = cell
    r, answers = np.random.default_rng([seed, 5, at]), dict.fromkeys(("may", "refused", "cant_tell"), 0)
    for _ in range(samples):
        truth = (r.random(ITEMS) < good).astype(np.intp)
        said = np.where(r.random(ITEMS) < wrong, 1 - truth, truth)
        answers[gate(truth, said, np.arange(ITEMS)).answer] += 1
    return {"good": good, "wrong": wrong} | {name: round(n / samples, 4) for name, n in answers.items()}


def chosen(cell: tuple[int, int, int, str, int]) -> dict[str, Any]:
    """The best of so many judges on 200 labels, when the gate lets it through. Its rate is then corrected with 200
    other labels, the first ones left out of the list, and, to see what that is good for, with the same ones."""
    seed, at, samples, name, tried = cell
    says_yes, rate = CANDIDATES[name]
    r, passed, seen = np.random.default_rng([seed, 6, at]), 0, 0
    held, off = np.zeros(2), np.zeros(2)
    while passed < samples and seen < 10 * samples:
        seen += 1
        talk = conversations(r, True)
        good = (chance(r, talk, math.sqrt(ALIKE)) < rate).astype(np.float64)
        order = r.permutation(TASKS)
        first = order[:ITEMS]
        said = max(
            (read_by(r, good, talk, says_yes, True) for _ in range(tried)),
            key=lambda s: kappa(good[first].tolist(), s[first].tolist()),
        )
        if gate(good[first].astype(np.intp), said[first].astype(np.intp), talk[first]).answer != "may":
            continue
        passed += 1
        for n, left in enumerate((order[ITEMS:], order)):
            drawn = np.arange(len(left)) < ITEMS
            one_kind = np.zeros(len(left), dtype=np.intp)
            e = estimate(good[left], said[left], drawn, codes(talk[left].tolist()), one_kind, A_RATE).of
            held[n] += e.low <= rate <= e.high
            off[n] += e.mean - rate
    ways = ("", "_with_the_same_labels")
    return {
        "judge": name,
        "best_of": tried,
        "through": round(passed / seen, 4),
        "samples": passed,
        **{f"holds{w}": round(v / passed, 4) for w, v in zip(ways, held.tolist(), strict=True)},
        **{f"error{w}": round(v / passed, 4) for w, v in zip(ways, off.tolist(), strict=True)},
    }


def asked(cell: tuple[int, int, int, int, float, bool, float]) -> dict[str, Any]:
    """Two equal models and 200 labels: how many does it say it takes to show the margin, and do so many show it? They
    are tried out with 40 at least, which come from the 20 conversations an interval needs."""
    seed, at, samples, tasks, rate, talks, margin = cell
    r, named, shown = np.random.default_rng([seed, 7, at]), [], 0

    def found(labels: int) -> corrected.Found:
        good, said, talk, _ = world(r, "good", talks, rate, 0.0, tasks=tasks)
        drawn = np.zeros(tasks, dtype=bool)
        drawn[r.choice(tasks, labels, replace=False)] = True
        return estimate(good, said, drawn, talk, np.zeros(tasks, dtype=np.intp), A_DIFFERENCE)

    for _ in range(samples):
        if (n := found(ITEMS).spread.labels_for(margin, tasks)) is not None:
            named.append(n)
            shown += found(max(n, 40)).of.low > -margin
    return {
        "tasks": tasks,
        "rate": rate,
        "conversations": talks,
        "margin": margin,
        "names_a_number": round(len(named) / samples, 4),
        "labels": int(np.median(named)) if named else None,
        "shows_it": round(shown / len(named), 4) if named else None,
    }


def reliability(cell: tuple[int, int, int, str, int, int]) -> dict[str, Any]:
    seed, at, samples, model, tasks, made = cell
    a, b = {"middling": (4.0, 2.0), "very reliable": (30.0, 1.0)}[model]
    truth = math.prod((a + i) / (a + b + i) for i in range(4))
    r, held = np.random.default_rng([seed, 3, at]), 0
    for _ in range(samples):
        solved = r.random((tasks, made)) < r.beta(a, b, tasks)[:, None]
        e = tries.pass_k({str(n): row.tolist() for n, row in enumerate(solved)}, 4).share
        held += e is not None and e.low <= truth <= e.high
    return {"model": model, "tasks": tasks, "tries": made, "pass^4": round(truth, 3), "holds": round(held / samples, 4)}


# everything


def measure(seed: int, samples: int) -> dict[str, Any]:
    yes_no = (False, True)
    worlds = list(product(JUDGES, yes_no, (0.5, 0.97)))
    one = [(seed, n, samples, *w, None, k) for n, (w, k) in enumerate(product(worlds, LABELS))]
    two = [
        (seed, 1_000 + n, samples, *w, gap, k) for n, (w, gap, k) in enumerate(product(worlds, (0.0, -MARGIN), LABELS))
    ]
    gates: list[Any] = [(seed, n, samples, *c) for n, c in enumerate(product(KAPPAS, GOOD_SHARES, yes_no))]
    gates += [(seed, 1_000 + n, samples, None, 0.97, talks) for n, talks in enumerate(yes_no)]
    gates += [(seed, 2_000 + n, samples, *c) for n, c in enumerate(product((0.6, 0.8), (0.5, 0.8, 0.9), (70, 100)))]
    gates += [(seed, 3_000 + n, samples, 0.4, good, False) for n, good in enumerate((0.5, 0.8, 0.9))]
    spread = list(product(("good", "biased"), (30, 50, 100, "one long run"), (0.3, 0.6)))
    worlds_of_few: list[Any] = [(*w, rate, None) for w in spread for rate in (0.5, 0.8, 0.95)]
    worlds_of_few += [(*w, rate, -MARGIN) for w in spread for rate in (0.5, 0.95)]
    from_few = [(seed, n, samples, *w) for n, w in enumerate(worlds_of_few)]
    nearly_all = [(seed, n, samples, *c) for n, c in enumerate(product((0.99, 0.995, 1.0), (0.0, 0.01)))]
    best = [(seed, n, samples, *c) for n, c in enumerate(product(CANDIDATES, (1, 5, 20)))]
    more = [
        (seed, n, samples, *c) for n, c in enumerate(product((1_000, 3_000), (0.5, 0.97), yes_no, (0.05, 0.04, 0.03)))
    ]
    solving = [(seed, n, samples, *c) for n, c in enumerate(product(("middling", "very reliable"), (50, 200), (4, 8)))]
    with ProcessPoolExecutor(os.cpu_count()) as pool:

        def run(what: Callable[[Any], dict[str, Any]], cells: Sequence[Any]) -> list[dict[str, Any]]:
            return list(pool.map(what, cells))

        return {
            "one_model": run(correction, one),
            "two_models": run(correction, two),
            "gate": run(gated, gates),
            "tries": run(reliability, solving),
            "few_conversations": run(few, from_few),
            "nearly_all_good": run(rare, nearly_all),
            "chosen_judges": run(chosen, best),
            "labels_asked_for": run(asked, more),
        }


def against(bars: Mapping[str, Any], m: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every registered bar with what was measured, and the cell that came nearest to breaking it."""
    both, ours, alone = [*m["one_model"], *m["two_models"]], "corrected", "labels alone"
    first = [c for c in m["gate"] if isinstance(c["conversations"], bool)]  # as in the first file of bars
    kappas = [c for c in first if c["kappa"] not in ("always yes", 0.4)]
    seldom = [c for c in m["gate"] if not isinstance(c["conversations"], bool)]
    few_, best = m["few_conversations"], m["chosen_judges"]
    told = [c for c in m["labels_asked_for"] if c["names_a_number"] >= 0.9]

    def slips(kappa: float | str, shares: Sequence[float] = GOOD_SHARES) -> list[tuple[float, Any]]:
        return [(c["through"], c) for c in first if c["kappa"] == kappa and c["good"] in shares]

    centre = [c["holds"][ours] for c in both if c["rate"] == 0.5 and c["labels"] >= 200]
    wide = [(c["width"][ours] / c["width"][alone], c) for c in both]
    named: dict[str, Any] = {"judge": "good", "conversations": False, "rate": 0.5, "labels": 200}
    values: dict[str, list[tuple[float, Any]]] = {
        "P3.coverage": [(c["holds"][ours], c) for c in both],
        "P3.not_too_wide": [(sum(centre) / len(centre), {})],
        "P3.wrong_yes": [(c["let_through"][ours], c) for c in m["two_models"] if c["student"] != "as good"],
        "P3.shorter": [(w, c) for w, c in wide if "student" not in c and named.items() <= c.items()],
        "P3.never_wider": wide,
        "P3.gate_060": slips(0.60),
        "P3.gate_065": slips(0.65),
        "P3.gate_080": slips(0.80, (0.5,)),
        "P3.gate_always_yes": slips("always yes"),
        "P3.kappa_coverage": [(c["kappa_interval_holds"], c) for c in kappas if c["good"] <= 0.9],
        "P2.tries_coverage": [(c["holds"], c) for c in m["tries"]],
        "P3.few_coverage": [(c["holds"], c) for c in few_],
        "P3.few_wrong_yes": [(c["let_through"], c) for c in few_ if c["student"] != "none"],
        "P3.few_not_too_wide": [(c["width"] / c["width_before"], c) for c in few_ if c["rate"] == 0.5],
        "P3.few_kappa_coverage": [(c["kappa_interval_holds"], c) for c in seldom],
        "P3.few_gate_060": [(c["through"], c) for c in seldom if c["kappa"] == 0.6],
        "P3.rare_refused": [(c["refused"], c) for c in m["nearly_all_good"]],
        "P3.bad_refused": [(c["refused"], c) for c in first if c["kappa"] == 0.4],
        "P3.fresh_coverage": [(c["holds"], c) for c in best],
        "P3.fresh_error": [(abs(c["error"]), c) for c in best],
        "P3.asked_enough": [(c["shows_it"], c) for c in told],
        "P3.asked_not_too_many": [(c["shows_it"], c) for c in told],
    }
    out = []
    for bar in bars["bars"]:
        least = bar["op"] == ">="
        value, cell = (min if least else max)(values[bar["id"]], key=lambda v: v[0])
        met = value >= bar["value"] if least else value <= bar["value"]
        where = {k: v for k, v in cell.items() if not isinstance(v, dict | float) or k in NAMES}
        out.append(
            {"id": bar["id"], "bar": f"{bar['op']} {bar['value']}", "worst": round(value, 4), "met": met} | where
        )
    return out


def table(cells: Sequence[Mapping[str, Any]]) -> str:
    """One line per cell under one line of names, or the file would be mostly names."""
    names = max((list(c) for c in cells), key=len)
    lines = [names] + [[list(v.values()) if isinstance(v := c.get(n), dict) else v for n in names] for c in cells]
    return ",\n  ".join(json.dumps(line, separators=(",", ":")) for line in lines)


def code() -> str:
    """The files that decide what comes out, however a checkout ends its lines."""
    files = [Path(m.__file__ or "") for m in (corrected, agreement, tries)] + [Path(__file__)]
    return "sha256:" + hashlib.sha256(b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in files)).hexdigest()


def main(args: Sequence[str]) -> None:
    which, out = args[0], Path(args[1])
    samples = int(args[2]) if which == "practice" and len(args) > 2 else SAMPLES
    if which == "score" and json.loads(CHOSEN.read_text("utf-8"))["code"] != code():
        sys.exit(f"The code is not the chosen one any more. The score is not for it: {code()}")
    m = measure(SEEDS[which], samples)
    git = ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    bars = against({"bars": [b for f in BARS for b in json.loads((ROOT / f).read_text("utf-8"))["bars"]]}, m)
    head: dict[str, Any] = {
        "eval": "P3.judging",
        "date": datetime.now(UTC).date().isoformat(),
        "which": which,
        "what": "Corrected rates, the gate for judges and pass^k, on made-up judges and people whose truth is known. "
        "Nothing here is about a real judge.",
        "rule": BARS,
        "by": f"backend/tools/measure_judging.py {which}",
        "commit": subprocess.run(git, cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip(),
        "code": code(),
        "run": f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
        if "GITHUB_RUN_ID" in os.environ
        else None,
        "samples_per_cell": samples,
        "seed": SEEDS[which],
        "answer": "passed" if all(b["met"] for b in bars) else "missed",
        "bars": bars,
    }
    head["order of holds, width and let_through"] = WAYS
    parts = [f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in head.items() if k != "bars"]
    parts.append('"bars": [\n  ' + ",\n  ".join(json.dumps(bar, ensure_ascii=False) for bar in bars) + "\n ]")
    parts += [f"{json.dumps(k)}: [\n  {table(cells)}\n ]" for k, cells in m.items()]
    out.write_text("{\n " + ",\n ".join(parts) + "\n}\n", encoding="utf-8", newline="\n")
    print(json.dumps(bars, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
