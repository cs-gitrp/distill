"""Does the arithmetic behind judges hold? Made-up judges and people whose truth is known, against the bars in
evals/bars/2026-12-26-phase2-p3-correction.json. Run in GitHub Actions ("Judging"). It says nothing about a real judge.

    python tools/measure_judging.py practice <out.json> [samples]    as often as needed, while the intervals are chosen
    python tools/measure_judging.py score <out.json>                 once, and only the code named in
                                                                     evals/judging/chosen.json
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

import numpy as np
from distill_envs.judged import ITEMS
from distill_evals import agreement, corrected, tries
from distill_evals.corrected import A_DIFFERENCE, A_RATE, Array, Codes, Estimate, estimate

ROOT = Path(__file__).resolve().parents[2]
BARS = "evals/bars/2026-12-26-phase2-p3-correction.json"
CHOSEN = ROOT / "evals" / "judging" / "chosen.json"
SEEDS = {"practice": 1, "score": 20261226}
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
KAPPAS = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
GOOD_SHARES = (0.5, 0.8, 0.9, 0.97)
WAYS = ("corrected", "labels alone", "ppi", "as published", "judge alone", "corrected if biased")
RNG = np.random.Generator


# the made-up world


def conversations(r: RNG, talks: bool, tasks: int = TASKS) -> Codes:
    if not talks:
        return np.arange(tasks, dtype=np.intp)
    return np.repeat(np.arange(tasks), r.integers(1, 9, tasks))[:tasks].astype(np.intp)


def chance(r: RNG, talk: Codes, share: float) -> Array:
    """A number from 0 to 1 per task; with this chance it is the one of its conversation."""
    together: Array = r.random(int(talk.max()) + 1)[talk]
    return np.where(r.random(len(talk)) < share, together, r.random(len(talk)))


def read_by(r: RNG, good: Array, talk: Codes, says_yes: tuple[float, float], talks: bool) -> Array:
    luck = chance(r, talk, SHARED if talks else 0.0)
    return (luck < np.where(good > 0, *says_yes)).astype(np.float64)


def world(r: RNG, judge: str, talks: bool, rate: float, gap: float | None) -> tuple[Array, Array, Codes, float]:
    """What is true and what the judge says per task, the conversations, and the rate or difference behind it. `gap`
    None: one model."""
    talk = conversations(r, talks)
    luck = chance(r, talk, math.sqrt(ALIKE) if talks else 0.0)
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
    items=0, unclear=0, too_late=0, second_label=0, judge_cant_tell=0, kappa=FINE, bias=FINE, people=None, order=FINE,
    padding=FINE, orders=FINE, at="",
)  # fmt: skip


def gate(people: Any, judge: Any, talk: Any) -> agreement.Calibration:
    """The real gate, for a judge that nothing but its mistakes can stop."""
    names = np.array(["no", "yes"])
    found = agreement.agreement(names[people].tolist(), names[judge].tolist(), talk.tolist())
    n = len(people)
    return replace(TRIED, drawn=n, items=n, second_label=int(min(people.sum(), n - people.sum())), kappa=found)


def gated(cell: tuple[int, int, int, float | None, float, bool]) -> dict[str, Any]:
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
        "kappa_interval_holds": round(held / samples, 4),
    }
    if retry:
        out |= {
            "through_when_tried_again": round(again / samples, 4),
            "one_of_five_through": round(one_of_five / samples, 4),
        }
    return out


def reliability(cell: tuple[int, int, int, str, int, int]) -> dict[str, Any]:
    seed, at, samples, model, tasks, made = cell
    a, b = {"middling": (4.0, 2.0), "very reliable": (30.0, 1.0)}[model]
    truth = math.prod((a + i) / (a + b + i) for i in range(4))
    r, held = np.random.default_rng([seed, 3, at]), 0
    for _ in range(samples):
        solved = r.random((tasks, made)) < r.beta(a, b, tasks)[:, None]
        e = tries.pass_k({str(n): row.tolist() for n, row in enumerate(solved)}, 4).share
        held += e.low <= truth <= e.high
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
    solving = [(seed, n, samples, *c) for n, c in enumerate(product(("middling", "very reliable"), (50, 200), (4, 8)))]
    with ProcessPoolExecutor(os.cpu_count()) as pool:

        def run(what: Callable[[Any], dict[str, Any]], cells: Sequence[Any]) -> list[dict[str, Any]]:
            return list(pool.map(what, cells))

        return {
            "one_model": run(correction, one),
            "two_models": run(correction, two),
            "gate": run(gated, gates),
            "tries": run(reliability, solving),
        }


def against(bars: Mapping[str, Any], m: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every registered bar with what was measured, and the cell that came nearest to breaking it."""
    both, ours, alone = [*m["one_model"], *m["two_models"]], "corrected", "labels alone"
    kappas = [c for c in m["gate"] if c["kappa"] != "always yes"]

    def slips(kappa: float | str, shares: Sequence[float] = GOOD_SHARES) -> list[tuple[float, Any]]:
        return [(c["through"], c) for c in m["gate"] if c["kappa"] == kappa and c["good"] in shares]

    centre = [c["holds"][ours] for c in both if c["rate"] == 0.5 and c["labels"] >= 200]
    wide = [(c["width"][ours] / c["width"][alone], c) for c in both]
    named = {"judge": "good", "conversations": False, "rate": 0.5, "labels": 200}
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
    }
    out = []
    for bar in bars["bars"]:
        least = bar["op"] == ">="
        value, cell = (min if least else max)(values[bar["id"]], key=lambda v: v[0])
        met = value >= bar["value"] if least else value <= bar["value"]
        where = {k: v for k, v in cell.items() if not isinstance(v, dict | float) or k in ("rate", "kappa", "good")}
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
    bars = against(json.loads((ROOT / BARS).read_text("utf-8")), m)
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
