"""An exam for models that check claims: does the passage say so, or doesn't it? (ADR-0026)

Here the model that does the job today can't be the measure. It sits the exam like everybody else, because the truth is
known without it: a sentence copied from its passage is supported, the same sentence with another number isn't, and of
real claims people have said what the page supports (WiCE).

The app does one of two things with a claim: it lets it stand, or it marks or removes it. So there are two ways to be
wrong, and they are counted apart: letting through what isn't fully supported, and refusing what is.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

Truth = Literal["yes", "partial", "no"]
RESAMPLES = 10_000
WORDS = 180  # of a passage, about as many as in the app
PASSAGES = 8  # with one question, at most, as in the app
PER_CALL = 5  # passages with their statements, where each statement has a passage of its own
PARTS = ("certain", "people")
ORIGINAL, COUNTER = (
    "original",
    "counts words",
)  # the model that does the job today, and the one that is wrong on purpose
BEHIND = 0.03  # at most, and as much more that is let through (evals/bars/2026-12-28-phase2-verify.json)
MISSING = 0.05  # of the statements without an answer of the original, at most
_WORD = re.compile(r"\w+")
_NAMES: Mapping[str, Truth] = {"supported": "yes", "partially_supported": "partial", "not_supported": "no"}


@dataclass(frozen=True, slots=True)
class Statement:
    id: str
    text: str
    cites: tuple[int, ...]  # passages of its call, counted from 1
    truth: Truth
    kind: str  # how it came about: verbatim, number changed, claim ...
    group: str  # those with the same one aren't independent


@dataclass(frozen=True, slots=True)
class Call:
    """What an app asks at once: some passages, and what it said about them."""

    id: str
    part: str  # certain or people
    passages: tuple[str, ...]
    statements: tuple[Statement, ...]


def flat(text: str) -> str:
    return " ".join(text.split())


def from_pairs(rows: Sequence[Mapping[str, Any]], part: str, truth: str, kind: str, seed: int = 0) -> list[Call]:
    """From statements that have one passage each. Some passages of the same document make a call. A false statement
    never stands beside a passage that holds it word for word: then it would be true after all."""
    by_doc: dict[str, dict[str, list[tuple[int, Mapping[str, Any]]]]] = defaultdict(lambda: defaultdict(list))
    for n, r in enumerate(rows):
        by_doc[r["doc"]][flat(r["passage"])].append((n, r))
    out: list[Call] = []
    for doc, held in sorted(by_doc.items()):
        left = sorted(held)
        random.Random(f"{seed}{doc}").shuffle(left)  # noqa: S311
        while left:
            together: list[str] = []
            for p in left:
                if len(together) < PER_CALL and not _clash([*together, p], held, truth):
                    together.append(p)
            left = [p for p in left if p not in together]
            statements = [
                Statement(f"{part}-{n}", flat(r["claim"]), (at,), r[truth], r[kind], doc + flat(r["passage"])[:80])
                for at, p in enumerate(together, start=1)
                for n, r in held[p]
            ]
            out.append(Call(f"{part}-{doc}-{len(out)}", part, tuple(together), tuple(statements)))
    return out


def _clash(passages: Sequence[str], held: Mapping[str, Sequence[tuple[int, Mapping[str, Any]]]], truth: str) -> bool:
    false = {flat(r["claim"]).lower() for p in passages for _, r in held[p] if r[truth] != "yes"}
    return any(f in p.lower() for p in passages for f in false)


def from_wice(rows: Iterable[Mapping[str, Any]], kind: str) -> list[Call]:
    """Claims of Wikipedia about the page they cite, with what people said of them. A page is long, so a call gets the
    passages that share most words with the claims, and always those in which people found their evidence: how well
    somebody searches is not what is examined here. WiCE calls that "oracle retrieval"."""
    pages: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        pages[r["meta"]["id"].partition("-")[0]].append(r)
    out = []
    for page, claims in sorted(pages.items()):
        chunks = _chunks(claims[0]["evidence"])
        needed = {i for c in claims for s in c["supporting_sentences"][:1] for i in s}
        texts = [" ".join(claims[0]["evidence"][i] for i in chunk) for chunk in chunks]
        said = " ".join(c["claim"] for c in claims)
        must = [n for n, chunk in enumerate(chunks) if needed & set(chunk)]
        rest = sorted((n for n in range(len(chunks)) if n not in must), key=lambda n: (-overlap(said, [texts[n]]), n))
        taken = sorted([*must, *rest[: max(0, PASSAGES - len(must))]])
        passages = tuple(flat(texts[n]) for n in taken)
        cites = tuple(range(1, len(passages) + 1))
        statements = tuple(
            Statement(f"{kind}-{c['meta']['id']}", flat(c["claim"]), cites, _NAMES[c["label"]], kind, page)
            for c in claims
        )
        out.append(Call(f"{kind}-{page}", "people", passages, statements))
    return out


def _chunks(sentences: Sequence[str]) -> list[list[int]]:
    """Sentences one after the other, up to a passage's length. One that is longer stands alone."""
    out: list[list[int]] = [[]]
    size = 0
    for i, s in enumerate(sentences):
        n = len(s.split())
        if out[-1] and size + n > WORDS:
            out.append([])
            size = 0
        out[-1].append(i)
        size += n
    return out


def overlap(text: str, passages: Sequence[str]) -> float:
    """How many of the words stand in the passages: the checker that is wrong on purpose. It can't tell "is" from "is
    not", and an exam in which it does nearly as well as a real one tells nothing."""
    words = set(_WORD.findall(text.lower()))
    there = {w for p in passages for w in _WORD.findall(p.lower())}
    return len(words & there) / len(words) if words else 0.0


def cut(scores: Mapping[str, float], statements: Sequence[Statement]) -> float:
    """From which score on it means yes: where it is right most often, if true and false ones counted the same. It is
    chosen on statements that no exam uses."""
    true = np.array([scores[s.id] for s in statements if s.truth == "yes"])
    false = np.array([scores[s.id] for s in statements if s.truth != "yes"])
    grid = np.unique(np.concatenate([true, false]))
    at = [(float((true >= c).mean() + (false < c).mean()) / 2, float(c)) for c in grid]
    best = max(good for good, _ in at)
    middle = [c for good, c in at if good >= best - 1e-9]
    return middle[len(middle) // 2]


def sure(scores: Mapping[str, float], statements: Sequence[Statement], right: float = 0.97) -> float | None:
    """The lowest score from which on nearly every yes is right, so that nobody has to be asked again. None: never."""
    ranked = sorted(((scores[s.id], s.truth == "yes") for s in statements), reverse=True)
    good, low = 0, None
    for n, (score, true) in enumerate(ranked, start=1):
        good += true
        last_of_its_score = n == len(ranked) or ranked[n][0] < score
        if last_of_its_score and n >= 20 and good / n >= right:
            low = score
    return low


@dataclass(frozen=True, slots=True)
class Share:
    value: float
    low: float
    high: float
    n: int

    def body(self) -> dict[str, float]:
        return {"value": round(self.value, 4), "low": round(self.low, 4), "high": round(self.high, 4), "n": self.n}


Said = Mapping[str, str]  # what a checker said of a statement. One that isn't in here got no answer


def right(said: Said, s: Statement) -> float:
    """No answer is no right one, also when the statement is false."""
    return float(s.id in said and (said[s.id] == "yes") == (s.truth == "yes"))


def let_through(said: Said, s: Statement) -> float:
    return float(said.get(s.id) == "yes")


def shares(said: Said, statements: Sequence[Statement], other: Said | None = None) -> dict[str, dict[str, float]]:
    """How it did, or, next to `other`, by how much it did better (`right`) or let more through than that one."""

    def each(f: Any, of: Sequence[Statement]) -> Share:
        return by_group([f(said, s) - (f(other, s) if other is not None else 0.0) for s in of], [s.group for s in of])

    false, true = [s for s in statements if s.truth != "yes"], [s for s in statements if s.truth == "yes"]
    out = {"right": each(right, statements)}
    if false:
        out["lets_false_through"] = each(let_through, false)
    if true:
        out["accepts_true"] = each(right, true)
    return {k: v.body() for k, v in out.items()}


def by_group(values: Sequence[float], groups: Sequence[str], seed: int = 0) -> Share:
    """The mean, with a 95% interval that draws whole groups: five claims about one page are not five pages."""
    if not values:
        raise ValueError("nothing to count")
    names = {g: n for n, g in enumerate(dict.fromkeys(groups))}
    at = np.array([names[g] for g in groups])
    sums = np.bincount(at, weights=np.asarray(values, dtype=np.float64)).astype(np.float32)
    sizes = np.bincount(at).astype(np.float32)
    draws = _draws(len(names), seed)
    means = (draws @ sums) / (draws @ sizes)
    low, high = np.quantile(means, [0.025, 0.975])
    return Share(float(np.mean(values)), float(low), float(high), len(values))


@lru_cache(maxsize=2)
def _draws(groups: int, seed: int) -> NDArray[np.float32]:
    """How often each group is drawn. The same for every question about the same exam, so it is kept."""
    drawn = np.random.default_rng(seed).multinomial(groups, np.full(groups, 1 / groups), RESAMPLES)
    return drawn.astype(np.float32)


def first_then(first: Mapping[str, float], at: float | None, then: Said) -> dict[str, str]:
    """The small one is believed when it is sure of a yes, and the other one is asked about the rest."""
    sure_of = {i for i, score in first.items() if at is not None and score >= at}
    return {**then, **dict.fromkeys(sure_of, "yes")}


def calls_saved(first: Mapping[str, float], at: float | None, calls: Sequence[Call]) -> float:
    """The share of calls in which nothing is left to ask."""
    if at is None:
        return 0.0
    return sum(all(first.get(s.id, 0.0) >= at for s in c.statements) for c in calls) / len(calls)


def compare(said: Mapping[str, Said], calls: Sequence[Call]) -> dict[str, Any]:
    """Everybody on both parts: alone, next to the original and next to the one that only counts words."""
    out: dict[str, Any] = {}
    for name, mine in said.items():
        for part in PARTS:
            here = [s for c in calls if c.part == part for s in c.statements]
            kinds = sorted({(s.kind, s.truth) for s in here})
            out.setdefault(name, {})[part] = {
                "alone": shares(mine, here),
                "to_the_original": shares(mine, here, said[ORIGINAL]),
                "to_counting_words": shares(mine, here, said[COUNTER]),
                "right_by_kind": {
                    f"{kind} ({truth})": shares(mine, [s for s in here if (s.kind, s.truth) == (kind, truth)])["right"]
                    for kind, truth in kinds
                },
            }
    return out


def then(name: str) -> str:
    """The name of the pair: this one first, the original for what it isn't sure of."""
    return f"{name}, then the {ORIGINAL}"


def decide(
    who: Mapping[str, Any], small: Sequence[str], missing: float, never_sure: Collection[str] = ()
) -> dict[str, Any]:
    """The registered rule. `small` are the small models, each tried on its own and in front of the original.

    One that is `never_sure` leaves everything to the original. As a pair it is the original under another name, meets
    every bar and saves nothing, so it isn't a candidate (evals/bars/2026-12-29-phase2-verify-added-1.json)."""
    blind = [p for p in PARTS if who[ORIGINAL][p]["to_counting_words"]["right"]["low"] <= 0]
    if blind or missing > MISSING:
        why = [f"the original isn't surely better than counting words: {p}" for p in blind]
        why += [f"{missing:.1%} of the statements have no answer of the original"] if missing > MISSING else []
        return {"outcome": "undecided", "chosen": None, "why": why}
    idle = {then(one) for one in never_sure}
    checks = {name: _checks(who[name]) for one in small for name in (one, then(one)) if name not in idle}
    good = [name for name, found in checks.items() if all(c["ok"] for c in found)]
    # one that does it alone saves every call; then the one that lets the least through on real claims
    good.sort(key=lambda n: (n not in small, who[n]["people"]["alone"]["lets_false_through"]["value"], n))
    return {"outcome": "passed" if good else "missed", "chosen": good[0] if good else None, "checks": checks}


def _checks(mine: Mapping[str, Any]) -> list[dict[str, Any]]:
    out = []
    for part in PARTS:
        to_original, to_counter = mine[part]["to_the_original"], mine[part]["to_counting_words"]
        behind, more = to_original["right"]["value"], to_original["lets_false_through"]["value"]
        sure_better = to_counter["right"]["low"]
        out += [
            {"part": part, "is": "right as often, less 3 points at most", "value": behind, "ok": behind >= -BEHIND},
            {"part": part, "is": "lets 3 points more through at most", "value": more, "ok": more <= BEHIND},
            {"part": part, "is": "surely better than counting words", "value": sure_better, "ok": sure_better > 0},
        ]
    return out
