"""The two rungs before anything is trained (ADR-0006, ADR-0024): 1, an existing cheaper model; 2, better instructions
for the small model as it is.

Both are judged on the development questions, by differences as they are measured: a few hundred questions can't show a
3-point margin, and don't have to. A rung that passes here only earns its candidate the one look at the goldens, where
`decide` asks for proof. A rung that fails here is a recorded reason to climb on.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any, Literal

from distill_evals.decide import Gate, Rule
from distill_evals.exam import Closed
from distill_evals.ledger import Entry, problems

EXISTING, INSTRUCTIONS = 1, 2
SKIPPED = "skipped"
CONDITIONS = ("about", "exact", "opinion")


@dataclass(frozen=True, slots=True)
class Looked:
    """One existing model at one company, and what stands in the way of asking it."""

    model: str
    provider: str
    via: str | None
    cost: float  # the least it could be, against the current model
    in_the_way: tuple[str, ...]


def existing(
    prices: Mapping[str, Any],
    companies: Mapping[str, Any],
    app: str,
    tokens: Mapping[str, float],
    now: tuple[str, str],
    limit: float,
) -> list[Looked]:
    """Every listed model but the current one (`now`: model and company), before any of them is asked a thing.

    `tokens` are those of the current model on this slice: `in`, `out`, and `thinking`, the part of `out` that nobody
    reads. Another model may not think, so each is priced at the least it could cost: the same question and a reply as
    long as the visible one. What is refused for its price could not have passed. What is let through still has its own
    tokens counted."""
    mine = companies["apps"][app]
    rows = [*prices["models"], *prices["offers"]]
    current = next(p for p in rows if (p["model"], p["provider"]) == now)
    before = tokens["in"] * current["in"] + tokens["out"] * current["out"]
    out = []
    for p in rows:
        if p is current:
            continue
        cost = (tokens["in"] * p["in"] + (tokens["out"] - tokens["thinking"]) * p["out"]) / before
        why = [f"it costs at least {cost:.0%} of today's model, and {limit:.0%} is the limit"] if cost > limit else []
        out.append(
            Looked(
                p["model"],
                p["provider"],
                p.get("via"),
                round(cost, 4),
                (*why, *_not_allowed(p, companies["terms"], mine)),
            )
        )
    return out


def _not_allowed(p: Mapping[str, Any], terms: Sequence[Mapping[str, Any]], app: Mapping[str, Any]) -> list[str]:
    """Whoever runs the model sees the questions, and so does whoever passes them on. Both count."""
    who = (p["model"], p["provider"], p.get("via"))
    signed = next((a for a in app["allows"] if (a["model"], a["provider"], a.get("via")) == who), None)
    out = [] if not signed or signed["pays"] else ["it costs money, and the owner hasn't said yes to the bill"]
    for company in filter(None, (p["provider"], p.get("via"))):
        if company not in app["sends_questions_to"] and not signed:
            out.append(f"{company} would see people's questions, and the owner hasn't allowed that")
        said = [t for t in terms if t["company"] == company and any(fnmatchcase(p["model"], m) for m in t["models"])]
        if not said:
            out.append(f"nobody has read what {company}'s terms say about this model")
        elif any(t["use"] == "no" for t in said):
            out.append(f"{company}'s terms don't allow it")
        elif any(t["use"] != "yes" for t in said) and not signed:
            out.append(f"{company}'s terms leave something for the owner to vouch for")
    return out


def rates(rows: Sequence[Mapping[str, Any]], who: str, places: int) -> dict[str, tuple[float, int] | None]:
    """How often `who` does each of the slice's three things, and on how many questions, from rewrite_score's rows."""
    about = [bool(r["hit"][who]) for r in rows if r["scored"]]
    exact = [(r["rank"][who] or 99) <= places for r in rows if r["answerable"]]
    opinion = [r["opinion"][who] == (r["lean"] == "opinion") for r in rows]
    return {
        k: (sum(x) / len(x), len(x)) if x else None for k, x in zip(CONDITIONS, (about, exact, opinion), strict=True)
    }


def sees_opinions(rows: Sequence[Mapping[str, Any]], who: str) -> tuple[float, int] | None:
    """How often `who` sees that an opinion is asked, of the questions that do ask for one. Reported, without a bar: a
    model that never says so is right on every other question, and most are others."""
    asked = [bool(r["opinion"][who]) for r in rows if r["lean"] == "opinion"]
    return (sum(asked) / len(asked), len(asked)) if asked else None


def on_development(
    mine: Mapping[str, tuple[float, int] | None],
    original: Mapping[str, tuple[float, int] | None],
    must_pass: Sequence[bool],
    cost: float | None,
    time: float | None,
    rule: Rule,
    extra_margin: float,
) -> tuple[Gate, ...]:
    """The conditions of evals/bars/2026-12-26-phase4-rungs.json. `cost` and `time` are against today's model, read at
    one and the same load."""
    margins = dict(zip(CONDITIONS, (rule.margin, extra_margin, extra_margin), strict=True))
    out = []
    for name, margin in margins.items():
        a, b = mine[name], original[name]
        away = round(a[0] - b[0], 9) if a and b else None  # 0.46 - 0.49 is a hair above -0.03 for a computer
        ok = None if away is None else away > -margin
        out.append(Gate(name, away, f"less than {100 * margin:g} points behind", ok))
    share = sum(must_pass) / len(must_pass) if must_pass else None
    out.append(Gate("must-pass cases", share, "all", None if share is None else all(must_pass)))
    for name, value, limit in (("cost", cost, rule.cost), ("p95 time", time, rule.latency)):
        out.append(Gate(name, value, f"at most {limit:.4g}", None if value is None else value <= limit + 1e-9))
    return tuple(out)


Outcome = Literal["passed", "missed", "undecided"]


def outcome(gates: Sequence[Gate]) -> Outcome:
    found = {g.ok for g in gates}
    return "missed" if False in found else "undecided" if None in found else "passed"


def best(tried: Mapping[str, Sequence[Gate]]) -> str:
    """Which finalist stands for the rung: one that passes before one that doesn't, then the one that finds the exact
    answer most often, then the right part. Of two alike, the first: the search's own order. One that is undecided
    doesn't pass, and has no other place than one that missed: so it was registered."""

    def key(name: str) -> tuple[float, ...]:
        by = {g.name: g.value for g in tried[name]}
        nothing = float("-inf")
        worth = [by[k] if by[k] is not None else nothing for k in ("exact", "about")]
        return outcome(tried[name]) != "passed", *(-(w or 0.0) for w in worth)

    return min(tried, key=key)


def standing(ledger: Sequence[Entry], slice_: str, dataset: str) -> dict[int, str]:
    """What the ledger says of each rung for this data: `skipped`, `open`, or how it came out. The last word counts."""
    if found := problems(list(ledger)):
        raise Closed(f"the ledger is broken: {found[0]}")
    out: dict[int, str] = {}
    of: dict[int, int] = {}
    for e in ledger:
        if e.kind == "result" and e.body["of"] in of:
            out[of[e.body["of"]]] = e.body["outcome"]
        elif e.body.get("rung") and e.body.get("slice") == slice_ and e.body.get("on", {}).get("dataset") == dataset:
            out[e.body["rung"]] = "open" if e.kind == "preregister" else e.body["outcome"]
            if e.kind == "preregister":
                of[e.seq] = e.body["rung"]
    return out


def plan_of(ledger: Sequence[Entry], slice_: str, dataset: str, rung: int) -> Entry:
    """The open plan of this rung. The job that searches asks for it at its start, of the ledger as it is on GitHub."""
    if standing(ledger, slice_, dataset).get(rung) != "open":
        raise Closed(f"rung {rung} has no open plan in the ledger for {slice_} and this data")
    return next(e for e in reversed(ledger) if e.kind == "preregister" and e.body.get("rung") == rung
                and e.body["slice"] == slice_ and e.body["on"]["dataset"] == dataset)  # fmt: skip
