"""Takes a judge's mistakes out of a rate, with the labels people gave to a random draw (EVALS §5).

The judge reads every task and people a few. Where both looked, one sees by how much the judge is off, and that is taken
off what it says about the rest (prediction-powered inference, https://arxiv.org/abs/2301.09633). How much the judge
counts is worked out from how well it agrees (PPI++, https://arxiv.org/abs/2311.01453): one that agrees with nobody
counts for nothing, and what is left is the labels alone. So a bad judge costs precision and never the truth. That holds
for any judge, but only for labels drawn at random (`labels.Draw`).

The papers' interval is made for many independent labels. Ours differs in three things, compared in ADR-0020:

- **Whole conversations.** Tasks of one conversation succeed and fail together, so their errors are added up before
  they are squared, over what people labelled and what only the judge read.
- **What hasn't been seen yet.** Fifty good answers in a row don't prove there are no bad ones. One made-up item of each
  kind is counted in, as Agresti and Coull do for a share and `decide.py` for a difference.
- **Few failures.** Where they are rare, the estimate errs further to one side, and how far it errs is itself hardly
  known. So the end on that side moves out (Johnson 1978), and the interval is as wide as the few conversations that
  hold the failures allow (Satterthwaite's degrees of freedom).
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from distill_evals.decide import Difference
from distill_evals.labels import CANT_TELL, Draw, Refused, Standing

Array = NDArray[np.float64]
Codes = NDArray[np.intp]

Z = 1.959964
POWER = 0.8416  # added to Z: the interval ends inside the margin in 80% of tries
LEAST_CONVERSATIONS = 10  # with labels in fewer, nobody can say how much conversations differ
# made-up items, as (what people say, what the judge says)
A_RATE = ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0))
A_DIFFERENCE = ((-1.0, 0.0), (1.0, 0.0))


@dataclass(frozen=True, slots=True)
class Estimate:
    """A mean with its 95% interval."""

    mean: float
    low: float
    high: float
    n: int


@dataclass(frozen=True, slots=True)
class Corrected:
    """A rate, or the new model's rate minus the current one's."""

    best: Estimate  # people and judge together; `n` is the number of tasks the judge read
    people: Estimate  # the labels alone; `n` is their number
    judge: float  # the judge alone. Never to be used by itself: it is here to show how far off it is
    trust: float  # how much the judge counted, 0 to 1
    differ: float  # share of the labelled tasks where people told the two models apart (one model: where it failed)
    unclear: int  # answers people couldn't settle: the interval holds whatever they are
    judge_cant_tell: int
    _parts: tuple[float, float] = (0.0, 0.0)  # variance from the labels, and from the tasks only the judge read

    def as_difference(self) -> Difference:
        """For `decide`, whose margin and least number of tasks go for a judged slice too."""
        return Difference(self.best.n, self.best.mean, self.best.low, self.best.high, self.differ)

    def labels_for(self, margin: float) -> int | None:
        """About how many labels it takes to show, in 4 of 5 tries, that two equal models are within the margin. None:
        labels alone won't do, there are too few tasks."""
        labels, tasks = self._parts
        room = (margin / (Z + POWER)) ** 2 - tasks
        return math.ceil(self.people.n * labels / room) if room > 0 else None


def rate(draw: Draw, people: Standing, judge: Mapping[str, str], worth: Mapping[str, float]) -> Corrected:
    """`judge` is its label for every answer in the list, "can't tell" included. `worth` is `Rubric.labels`."""
    return _corrected(draw, people, judge, worth, A_RATE)


def difference(draw: Draw, people: Standing, judge: Mapping[str, str], worth: Mapping[str, float]) -> Corrected:
    """The new model minus the current one, both labelled on the same drawn tasks."""
    return _corrected(draw, people, judge, worth, A_DIFFERENCE)


def _corrected(
    draw: Draw,
    people: Standing,
    judge: Mapping[str, str],
    worth: Mapping[str, float],
    made_up: Sequence[tuple[float, float]],
) -> Corrected:
    answers = 1 if made_up is A_RATE else 2
    if any(len(t.answers) != answers for t in draw.listed):
        raise Refused(f"this needs {answers} answer{'s' * (answers > 1)} to every task")
    ids = [a for t in draw.listed for a in t.answers]
    if people.open:
        raise Refused(f"{len(people.open)} of the {len(draw.items)} drawn answers have no label yet")
    if set(draw.items) != {*people.settled, *people.unclear}:
        raise Refused("these labels belong to another draw")
    if missing := sum(i not in judge for i in ids):
        raise Refused(f"the judge hasn't read {missing} of the {len(ids)} answers in the list")

    def scores(said: Mapping[str, str], unknown: Sequence[float]) -> Array:
        """Per task. `unknown` is what an answer without a label counts, by its place in the task."""
        rows = [[worth.get(said.get(a, ""), u) for a, u in zip(t.answers, unknown, strict=True)] for t in draw.listed]
        table: Array = np.asarray(rows, dtype=np.float64)
        return table[:, 0] if answers == 1 else table[:, 0] - table[:, 1]

    judged = scores(judge, (0.5,) * answers)
    chosen = set(draw.drawn)
    drawn = np.array([t in chosen for t in draw.listed])
    talks, kinds = codes([t.conversation for t in draw.listed]), codes([t.kind for t in draw.listed])
    ends = (0.0, 1.0)[:answers], (1.0, 0.0)[:answers]  # at worst and at best for the first of the two
    found = [estimate(y, judged, drawn, talks, kinds, made_up) for y in (scores(people.settled, e) for e in ends)]
    alone = [estimate(y, judged, drawn, talks, kinds, made_up, 0.0) for y in (scores(people.settled, e) for e in ends)]
    return Corrected(
        _around([f.of for f in found], len(draw.listed)),
        _around([a.of for a in alone], int(drawn.sum())),
        float(judged.mean()),
        found[0].trust,
        float((scores(people.settled, ends[0])[drawn] != (1.0 if answers == 1 else 0.0)).mean()),
        len(people.unclear),
        sum(judge[i] == CANT_TELL for i in ids),
        found[0].parts,
    )


def _around(both: Sequence[Estimate], n: int) -> Estimate:
    low, high = both
    return Estimate((low.mean + high.mean) / 2, low.low, high.high, n)


def codes(names: Sequence[Hashable]) -> Codes:
    seen: dict[Hashable, int] = {}
    return np.array([seen.setdefault(n, len(seen)) for n in names], dtype=np.intp)


def sampled(draw: Draw, values: Mapping[str, float], made_up: Sequence[tuple[float, float]] = A_RATE) -> Estimate:
    """The mean over all listed answers of something known for the drawn ones."""
    listed = [(a, t) for t in draw.listed for a in t.answers]
    y = np.array([values.get(a, 0.0) for a, _ in listed])
    known = np.array([a in values for a, _ in listed])
    talks, kinds = codes([t.conversation for _, t in listed]), codes([t.kind for _, t in listed])
    return estimate(y, np.zeros(len(y)), known, talks, kinds, made_up, 0.0).of


def mean_95(
    values: Sequence[float], conversations: Sequence[Hashable], made_up: Sequence[tuple[float, float]] = A_RATE
) -> Estimate:
    """The mean of a sample and its interval, without a judge."""
    y = np.asarray(values, dtype=np.float64)
    everything, one_kind = np.ones(len(y), dtype=bool), np.zeros(len(y), dtype=np.intp)
    return estimate(y, np.zeros(len(y)), everything, codes(conversations), one_kind, made_up, 0.0).of


@dataclass(frozen=True, slots=True)
class Found:
    of: Estimate
    trust: float
    parts: tuple[float, float]


def estimate(
    people: Array,
    judge: Array,
    drawn: NDArray[np.bool_],
    talks: Codes,
    kinds: Codes,
    made_up: Sequence[tuple[float, float]],
    trust: float | None = None,
) -> Found:
    """All arrays have one place per listed task; `people` is only read where `drawn`. `trust` None: as much as it
    earns. It is worked out from the labels as they are; the made-up items only count in the interval."""
    y, f, rest = people[drawn], judge[drawn], ~drawn
    k, n_talks = int(kinds.max()) + 1, len(np.unique(talks[drawn]))
    if n_talks < LEAST_CONVERSATIONS:
        raise Refused(f"the labels come from {n_talks} conversations: it takes at least {LEAST_CONVERSATIONS}")
    mine, others = kinds[drawn], kinds[rest]
    n = np.bincount(mine, minlength=k).astype(np.float64)
    left = np.bincount(others, minlength=k).astype(np.float64)
    if not n.all():
        raise Refused("a kind of task has no label at all")
    share = (n + left) / len(judge)

    def mean(values: Array, of: Codes, count: Array) -> Array:
        total: Array = np.bincount(of, values, minlength=k)
        return total / np.maximum(count, 1)

    if trust is None:
        both = mean(y * f, mine, n) - mean(y, mine, n) * mean(f, mine, n)
        spread = mean(judge**2, kinds, n + left) - mean(judge, kinds, n + left) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            top = np.where(left > 0, share**2 * both / n, 0.0).sum()
            bottom = np.where(left > 0, share**2 * spread * (1 / n + 1 / left), 0.0).sum()
        trust = float(np.clip(top / bottom, 0.0, 1.0)) if bottom > 1e-12 else 0.0
    counts = np.where(left > 0, trust, 0.0)  # where every task has its label, the judge has nothing to add

    off = y - counts[mine] * f
    added = np.array([a - counts * b for a, b in made_up])  # one row per made-up item, one column per kind
    part = n / n.sum()  # each kind gets its share of them
    more = n + len(made_up) * part
    centre = (np.bincount(mine, off, minlength=k) + (added * part).sum(axis=0)) / more
    unseen = mean(judge[rest], others, left)

    pull = np.zeros(len(judge))
    pull[drawn] = (share / more)[mine] * (off - centre[mine])
    from_people = np.bincount(talks, pull)
    pull[rest] = (share * counts / np.maximum(left, 1))[others] * (judge[rest] - unseen[others])
    talk = np.bincount(talks, pull)
    from_made_up = (share / more) * (added - centre)
    made = part * from_made_up**2
    groups = int(talks.max()) + 1
    square = float((talk**2).sum() + made.sum())
    variance = square + float((talk**2).sum()) / (groups - 1)
    of_labels = float((from_people**2).sum()) * groups / (groups - 1) + float(made.sum())

    # A few conversations with failures in them say little about how much conversations differ, however many went well
    wobble = float((talk**4).sum() + (part * from_made_up**4).sum()) - square**2 / (groups + len(made_up))
    freedom = min(n_talks - k, 2 * square**2 / wobble) if wobble > 0 else n_talks - k
    error, reach = math.sqrt(variance), _t(max(5.0, freedom))
    lopsided = float((talk**3).sum() + (part * from_made_up**3).sum()) / error**3 if error else 0.0
    shift = lopsided * (2 * Z**2 + 1) / 6
    middle = float((share * (centre + counts * unseen)).sum())
    value = float((share * (mean(off, mine, n) + counts * unseen)).sum())
    low, high = middle - (reach - min(0.0, shift)) * error, middle + (reach + max(0.0, shift)) * error
    least, most = min(a for a, _ in made_up), max(a for a, _ in made_up)  # nothing is outside these
    value, low, high = (min(most, max(least, v)) for v in (value, low, high))
    of = Estimate(value, low, high, int(n.sum()))
    return Found(of, trust, (of_labels, max(0.0, variance - of_labels)))


def _t(freedom: float) -> float:
    """The 97.5% point of Student's t (Cornish and Fisher's series; right to 0.01 from 5 degrees of freedom on)."""
    first = (Z**3 + Z) / 4
    second = (5 * Z**5 + 16 * Z**3 + 3 * Z) / 96
    third = (3 * Z**7 + 19 * Z**5 + 17 * Z**3 - 15 * Z) / 384
    return Z + first / freedom + second / freedom**2 + third / freedom**3
