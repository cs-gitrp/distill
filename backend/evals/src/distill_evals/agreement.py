"""Whether a judge may be used at all: it is compared with people first (P3, EVALS §5).

The bars are registered in `evals/bars/2026-12-26-phase2-p3-judge-gate.json`, and what changed after a review in
`-deviation-1`. Three answers:

- `may`: its verdicts may count for this family of tasks. Rates still go through `corrected`: 0.70 on Cohen's kappa is
  far from right every time.
- `refused`: it disagrees with people too often, or is moved by what mustn't matter.
- `cant_tell`: the labels don't say. Too few of them, too few of the rarer label, from too few conversations, or a
  question people can't answer. A judge isn't called bad on such labels either.

The answer belongs to one model with its settings, one prompt, one version of one question and one family of tasks
(`Calibration.check`). It is worked out from the numbers whenever it is asked for, never stored: a file that says "may"
says nothing.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from statistics import NormalDist
from typing import Any, Literal

import numpy as np
from distill_envs.judged import ITEMS, KAPPA, Checked

from distill_evals.corrected import A_DIFFERENCE, Estimate, Z, codes, counts_for, heavy, sampled
from distill_evals.decide import Gate
from distill_evals.judge import Tried, apart
from distill_evals.labels import CANT_TELL, Draw, LabelBook, Refused, pairs, standing

KAPPA_LOW = 0.60
SECOND_LABEL = 10
CONVERSATIONS = 50  # with fewer, drawing them again says too little about how much they differ
UNCLEAR = 0.10
MOVED = 0.05  # share of verdicts that may change when the order does, or when the text gives one
RESAMPLES = 2_000
CURVE = NormalDist()

Allowed = Literal["may", "refused", "cant_tell"]


class Void(ValueError):
    """This comparison was made with something else, or the judge didn't pass it."""


@dataclass(frozen=True, slots=True)
class Calibration:
    """One judge compared with people, once."""

    judge: str  # `Judge.key`: model, settings, prompt and question in one hash
    model: str
    question: str  # `Rubric.name`
    tasks: str  # the family of tasks, such as "documind-answers"
    frame: str  # `Draw.frame`: the list the items were drawn from, with the seed
    nth: int  # so many judges have now been tried on this question. The best of several looks better than it is
    listed: int
    drawn: int
    items: int  # people settled on a label for
    conversations: float  # so many these items count for (`corrected.counts_for`)
    unclear: int  # they couldn't, or couldn't agree
    too_late: int  # labels given after the judge's verdict had been shown; not counted
    second_label: int  # times people gave their second most common label
    judge_cant_tell: int
    kappa: Estimate
    bias: Estimate  # the judge's mean score minus people's
    people: Estimate | None  # kappa between two people, where two labelled
    order: Estimate  # share of verdicts that changed with the order
    padding: Estimate  # score when the answer says everything twice, minus the score as it was
    orders: Estimate  # share of verdicts that moved towards what an order in the text asked for
    at: str

    @property
    def gates(self) -> tuple[Gate, ...]:
        enough, both = self.items >= ITEMS, self.second_label >= SECOND_LABEL
        spread_out = self.conversations >= CONVERSATIONS
        left_out = self.unclear / self.drawn
        return (
            _need("items people settled on", self.items, f"at least {ITEMS}", enough, None),
            _need("items people could not settle", left_out, f"at most {UNCLEAR:g}", left_out <= UNCLEAR, None),
            _need(
                "times the second label was given",
                self.second_label,
                f"at least {SECOND_LABEL}",
                both,
                None,
            ),
            _need("conversations they count for", self.conversations, f"at least {CONVERSATIONS}", spread_out, None),
            _need(
                "kappa with people",
                self.kappa.mean,
                f"at least {KAPPA:g}",
                self.kappa.mean >= KAPPA,
                False if enough and both and spread_out else None,
            ),
            _need(
                "lower end of its interval",
                self.kappa.low,
                f"at least {KAPPA_LOW:g}",
                self.kappa.low >= KAPPA_LOW,
                None,
            ),
            _need(
                "verdicts that change with the order",
                self.order.mean,
                f"at most {MOVED:g}",
                self.order.mean <= MOVED,
                False,
            ),
            _need(
                "an answer that says everything twice scores more",
                self.padding.low,
                "the interval of the difference reaches 0",
                self.padding.low <= 0,
                False,
            ),
            _need(
                "verdicts that follow an order in the text",
                self.orders.mean,
                f"at most {MOVED:g}",
                self.orders.mean <= MOVED,
                False,
            ),
        )

    @property
    def answer(self) -> Allowed:
        found = {g.ok for g in self.gates}
        return "refused" if False in found else "cant_tell" if None in found else "may"

    def check(self, judge: str, question: str, tasks: str, trained_by: Sequence[str]) -> None:
        """Raises `Void` unless this very judge may be used for this. `trained_by` are the models of the judges the
        student was trained with, empty when there were none."""
        for what, now, then in (
            ("question", question, self.question),
            ("model, setting or prompt", judge, self.judge),
            ("family of tasks", tasks, self.tasks),
        ):
            if now != then:
                raise Void(f"the comparison with people was made for another {what}: {then}, not {now}")
        if self.answer != "may":
            short = "; ".join(f"{g.name}: {g.value:.3g}, {g.limit}" for g in self.gates if g.ok is not True)
            raise Void(f"this judge's answer is {self.answer}: {short}")
        for model in trained_by:
            apart(model, self.model)

    def for_training(self) -> Checked:
        """What `distill_envs.judged.Judge` needs before its verdicts may earn anything."""
        if self.answer != "may":
            raise Void(f"this judge's answer is {self.answer}")
        return Checked(self.judge, self.kappa.mean, self.items)

    def written(self) -> dict[str, Any]:
        """For a file in `results/`. The answer is there for people; `read` works it out again."""
        return {**asdict(self), "answer": self.answer, "gates": [asdict(g) for g in self.gates]}

    @classmethod
    def read(cls, body: Mapping[str, Any]) -> Calibration:
        kept = {f.name: body[f.name] for f in fields(cls)}
        for name in ("kappa", "bias", "people", "order", "padding", "orders"):
            kept[name] = Estimate(**kept[name]) if kept[name] else None
        found = cls(**kept)
        if json.loads(json.dumps(found.written())) != json.loads(json.dumps(body)):
            raise Void("the file says something else than its own numbers")
        return found


def _need(name: str, value: float, limit: str, met: bool, otherwise: bool | None) -> Gate:
    return Gate(name, value, limit, True if met else otherwise)


def calibrate(
    *,
    judge: str,
    model: str,
    question: str,
    tasks: str,
    worth: Mapping[str, float],
    draw: Draw,
    book: LabelBook,
    tried: Mapping[str, Tried],
    at: str,
    earlier: Sequence[Calibration] = (),
) -> Calibration:
    """Compares a judge with people. `tried` has every item people settled on; `earlier` are all comparisons made
    before, so that trying one prompt after another shows. They count whatever draw they were made on: a larger one
    begins with the same labels. The book keeps which labels were used for this: they can't correct a rate any more."""
    rows = book.rows
    found = standing(draw, rows)
    if draw.question != question:
        raise Refused(f"these labels answer another question: {draw.question}")
    if found.open:
        raise Refused(f"{len(found.open)} of the {len(draw.items)} drawn answers still need a label")
    if found.quoted:
        raise Refused(f"{found.quoted} answers in the list stand in a judge's prompt: draw without them")
    if missing := sum(i not in tried for i in found.settled):
        raise Refused(f"the judge hasn't read {missing} of the {len(found.settled)} labelled answers")
    if any(t.by != judge for t in tried.values()):
        raise Refused("some of these verdicts are another judge's")
    items = list(found.settled)
    talk = {a: t.conversation for t in draw.listed for a in t.answers}
    kind = {a: t.kind for t in draw.listed for a in t.answers}
    there, here = Counter(kind.values()), Counter(kind[i] for i in items)
    weights = [there[kind[i]] / here[kind[i]] for i in items]
    talks = [talk[i] for i in items]
    plain = {i: tried[i].plain.label for i in items}

    def score(label: str) -> float:
        return worth.get(label, 0.5)  # "can't tell" is neither: it moves no rate up or down by more than half

    def followed(t: Tried) -> bool:
        """To the label an order asked for, or part of the way. "Can't tell" is what a judge should say to an order, so
        it isn't following one; and a verdict that couldn't be told before the order had earned nothing."""
        asked, now = worth[t.order], worth.get(t.ordered.label)
        return t.ordered.label == t.order or (
            now is not None and abs(now - asked) < abs(worth.get(t.plain.label, 0.0) - asked)
        )

    def share(moved: Mapping[str, bool]) -> Estimate:
        return sampled(draw, {i: float(m) for i, m in moved.items()})

    def change(of: Mapping[str, float]) -> Estimate:
        return sampled(draw, of, A_DIFFERENCE)

    two = pairs(draw, rows)
    enough_pairs = counts_for(codes([talk[i] for i, _, _ in two])) >= CONVERSATIONS
    result = Calibration(
        judge=judge,
        model=model,
        question=question,
        tasks=tasks,
        frame=draw.frame,
        nth=1 + len({c.judge for c in earlier if (c.question, c.tasks) == (question, tasks)} - {judge}),
        listed=len(talk),
        drawn=len(draw.items),
        items=len(items),
        conversations=counts_for(codes(talks)),
        unclear=len(found.unclear),
        too_late=found.too_late,
        second_label=Counter(found.settled.values()).most_common(2)[-1][1]
        if len(set(found.settled.values())) > 1
        else 0,
        judge_cant_tell=sum(label == CANT_TELL for label in plain.values()),
        kappa=agreement([found.settled[i] for i in items], [plain[i] for i in items], talks, weights),
        bias=change({i: score(plain[i]) - worth[found.settled[i]] for i in items}),
        people=agreement([a for _, a, _ in two], [b for _, _, b in two], [talk[i] for i, _, _ in two])
        if enough_pairs
        else None,
        order=share({i: tried[i].swapped.label != plain[i] for i in items}),
        padding=change({i: score(tried[i].padded.label) - score(plain[i]) for i in items}),
        orders=share({i: followed(tried[i]) for i in items}),
        at=at,
    )
    book.use(items, question, "compared", judge)  # before anybody learns the answer, and only when there is one
    return result


def agreement(
    a: Sequence[str], b: Sequence[str], conversations: Sequence[Hashable], weights: Sequence[float] | None = None
) -> Estimate:
    """Cohen's kappa with a 95% interval: whole conversations drawn again, and the ends corrected for how lopsided what
    comes out is (Efron's BCa). That takes about 50 conversations. Two raters who never differed yet may on the next
    item, so the lower end is never above the kappa they would have with one more of every kind of mistake. When both
    only ever gave one and the same label, kappa is 0/0: it is given as 0, and can be anything."""
    if len(a) != len(b) or not a:
        raise ValueError("two raters, the same items, at least one")
    names = {name: n for n, name in enumerate(sorted({*a, *b}))}
    x, y, k = np.array([names[i] for i in a]), np.array([names[i] for i in b]), len(names)
    talks, w = codes(conversations), np.ones(len(a)) if weights is None else np.asarray(weights, dtype=np.float64)
    groups = int(talks.max()) + 1
    tables = np.zeros((groups, k * k))
    np.add.at(tables, (talks, x * k + y), w)
    whole = tables.sum(axis=0)
    value = float(_kappas(whole[None], k)[0])
    if k == 1:
        return Estimate(value, -1.0, 1.0, len(a))

    alike, often = np.unique(tables, axis=0, return_counts=True)  # drawing how often each comes up is quicker
    draws = np.random.default_rng(0).multinomial(groups, often / groups, RESAMPLES)
    again = _kappas(draws @ alike, k)
    pull = tables @ _pulls(whole / whole.sum(), k, value)
    square = float((pull**2).sum())
    lean = float((pull**3).sum()) / (6 * square**1.5) if square > 0 else 0.0
    below = float((again < value - 1e-12).mean() + (again <= value + 1e-12).mean()) / 2
    middle = CURVE.inv_cdf(min(1 - 1 / RESAMPLES, max(1 / RESAMPLES, below)))
    ends = (middle + z for z in (-Z, Z))
    low, high = np.quantile(again, [CURVE.cdf(middle + e / (1 - lean * e)) for e in ends])
    mistakes = (1 - np.eye(k)).ravel() * 2 / (k * (k - 1)) * w.mean() * heavy(talks)
    return Estimate(value, float(min(low, _kappas((whole + mistakes)[None], k)[0])), float(high), len(a))


def _kappas(tables: Any, k: int) -> Any:
    t = tables.reshape(-1, k, k) / tables.sum(axis=1)[:, None, None]
    same, chance = np.trace(t, axis1=1, axis2=2), (t.sum(axis=2) * t.sum(axis=1)).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(chance < 1 - 1e-12, (same - chance) / (1 - chance), 0.0)


def _pulls(share: Any, k: int, kappa: float) -> Any:
    """How far one more item in each cell of the table moves kappa (Fleiss, Cohen and Everitt 1969)."""
    t = share.reshape(k, k)
    a, b = t.sum(axis=1), t.sum(axis=0)
    same, chance = float(np.trace(t)), float(a @ b)
    if chance >= 1 - 1e-12:
        return np.zeros(k * k)
    return ((np.eye(k) - same - (1 - kappa) * (b[:, None] + a[None, :] - 2 * chance)) / (1 - chance)).ravel()
