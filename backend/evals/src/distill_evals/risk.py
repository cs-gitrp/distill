"""Learns which answers of a small model should go to the original instead, and where to draw the line (ADR-0029).

**The promise.** Of all questions, at most so many in a hundred get a worse answer than before: the small model's was
given, and the original's would have been better. It is a share of all questions and not of the ones the small model
keeps, because that one only grows with the line and the other goes up and down. So the line can be read off once, from
the least doubtful answer upwards, and the exact bound for a share (Clopper-Pearson) still holds for the line it finds
(Bates et al. 2021, https://arxiv.org/abs/2101.02703).

**Every pair is used twice, and never for itself.** The table is learnt five times, each time without a fifth of the
pairs, and those are the ones it then judges. The line is drawn on these. The table that goes live has learnt from all
of them. Strictly, the proof wants pairs that no table has learnt from, which leaves too few to say anything; that the
promise holds this way too is measured, not proven.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from distill_core.risk import NUMBERS, PLACES, Marks, Risk, evened, marks
from numpy.typing import NDArray

from distill_evals.cache_score import most

PROMISE, SURE = 0.03, 0.95
FOLDS = 5
PULL = 1.0  # how strongly every weight is drawn to nought
FIRST = 25.0  # and how little the first one is
MOST = 4000  # pairs, the newest: beyond that this takes minutes and gigabytes

Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Try:
    question: str
    answer: str  # the small model's
    written: int
    worse: bool  # than the original's to the same question
    who: str  # the conversation it is from: several of one are not several proofs


@dataclass(frozen=True, slots=True)
class Learnt:
    risk: Risk
    pairs: int
    counted: int  # of them for the line: one of each conversation
    worse: int  # among the counted
    may_be_worse: int  # among the counted and kept, so that the promise holds
    keeps: float  # share of the counted that the small model would keep
    a_draw_keeps: float  # share that could be kept with the same promise if one only drew lots


@lru_cache(4096)
def may_be_worse(n: int, promise: float = PROMISE, sure: float = SURE) -> int:
    """The most worse answers among n that still prove the promise. -1: too few answers to prove it with none."""
    k = -1
    while k + 1 < n and most(k + 1, n, sure) <= promise:
        k += 1
    return k


def learn(tries: Sequence[Try], unread: int = 0, promise: float = PROMISE, sure: float = SURE) -> Learnt:
    """`unread`: how many more there were whose answer the app could not have read. The original gives those anyway."""
    some = list(tries)[-MOST:]
    seen = [marks(t.question, t.answer, t.written) for t in some]
    worse = np.array([t.worse for t in some], dtype=float)
    return learn_from(table(seen), numbers(seen), worse, [t.who for t in some], unread, promise, sure)


def table(seen: Sequence[Marks]) -> NDArray[np.float32]:
    out = np.zeros((len(seen), 2 * PLACES), dtype=np.float32)
    for row, m in enumerate(seen):
        out[row, list(m.words)] = list(m.words.values())
    return out


def numbers(seen: Sequence[Marks]) -> Array:
    return np.array([m.numbers for m in seen], dtype=float).reshape(len(seen), NUMBERS)


def learn_from(
    words: NDArray[np.float32],
    counts: Array,
    worse: Array,
    who: Sequence[str],
    unread: int = 0,
    promise: float = PROMISE,
    sure: float = SURE,
) -> Learnt:
    n = len(worse)
    if not n:
        raise ValueError("no pairs to learn from")
    alike: Array = (words @ words.T).astype(float)
    names = sorted(set(who))
    random.Random(0).shuffle(names)  # noqa: S311 - a draw, no secret
    fold_of = {name: i % FOLDS for i, name in enumerate(names)}
    folds = np.array([fold_of[w] for w in who])
    doubt = np.zeros(n)
    for fold in range(FOLDS):
        rest, out = np.nonzero(folds != fold)[0], np.nonzero(folds == fold)[0]
        if not len(out) or not len(rest):
            continue
        usual, spread = _usual(counts[rest])
        a, b = _evened(counts[rest], usual, spread), _evened(counts[out], usual, spread)
        pull = _fit(alike[np.ix_(rest, rest)] + a @ a.T, worse[rest])
        doubt[out] = (alike[np.ix_(out, rest)] + b @ a.T + FIRST) @ pull

    one_each = _one_each(who)
    counted, bad = len(one_each) + unread, int(worse[one_each].sum())
    allowed = may_be_worse(counted, promise, sure)
    limit = line(doubt[one_each], worse[one_each], allowed)

    usual, spread = _usual(counts)
    even = _evened(counts, usual, spread)
    pull = _fit(alike + even @ even.T, worse)
    risk = Risk(
        tuple((words.T @ pull).tolist()),
        tuple((even.T @ pull).tolist()),
        FIRST * float(pull.sum()),
        tuple(usual.tolist()),
        tuple(spread.tolist()),
        limit,
    )
    lots = 0.0 if allowed < 0 else 1.0 if bad <= allowed else (allowed + 1) / (bad + 1)
    kept = float((doubt[one_each] < limit).sum())
    return Learnt(risk, n, counted, bad, allowed, kept / counted, lots * len(one_each) / counted)


def line(doubt: Array, worse: Array, allowed: int) -> float:
    """The doubt of the first answer that would be one worse answer too many. It and all above it are passed on."""
    if allowed < 0:
        return -math.inf
    bad = np.sort(doubt[worse > 0])
    return float(bad[allowed]) if len(bad) > allowed else math.inf


def _one_each(who: Sequence[str]) -> NDArray[np.int64]:
    order = list(range(len(who)))
    random.Random(1).shuffle(order)  # noqa: S311
    first: dict[str, int] = {}
    for i in order:
        first.setdefault(who[i], i)
    return np.array(sorted(first.values()), dtype=np.int64)


def _usual(counts: Array) -> tuple[Array, Array]:
    return counts.mean(0), np.maximum(counts.std(0), 1e-6)


def _evened(counts: Array, usual: Array, spread: Array) -> Array:
    return np.array([evened(row, usual.tolist(), spread.tolist()) for row in counts.tolist()], dtype=float)


def _fit(alike: Array, worse: Array) -> Array:
    """Logistic regression with every weight drawn to nought, solved by pairs instead of by words: there are fewer."""
    k: Array = alike / PULL + FIRST
    f = np.zeros(len(worse))
    pull = f
    for _ in range(25):
        p = 1 / (1 + np.exp(-np.clip(f, -30, 30)))
        w = np.maximum(p * (1 - p), 1e-4)
        pull = np.linalg.solve(k + np.diag(1 / w), f + (worse - p) / w)
        new = k @ pull
        done = float(np.max(np.abs(new - f))) < 1e-4
        f = new
        if done:
            break
    return pull
