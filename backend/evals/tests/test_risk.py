from __future__ import annotations

import random

import numpy as np
import pytest
from distill_core.risk import marks
from distill_evals.cache_score import most
from distill_evals.risk import PROMISE, Try, learn, line, may_be_worse


def some(n: int, bad_words: float = 0.5, seed: int = 0, talk: int = 1) -> list[Try]:
    """Questions about money, which the small model gets wrong so often, and others that it never does."""
    draw = random.Random(seed)
    out = []
    for i in range(n):
        money = draw.random() < 0.3
        question = f"What does {draw.choice(['this', 'that', 'it'])} cost in {i}?" if money else f"Where is number {i}?"
        out.append(
            Try(question, f"It is {draw.randrange(90)}.", 5, money and draw.random() < bad_words, str(i // talk))
        )
    return out


def test_so_many_worse_answers_still_prove_the_promise() -> None:
    assert may_be_worse(98) == -1
    assert may_be_worse(99) == 0
    for n in (99, 157, 700, 2000):
        k = may_be_worse(n)
        assert most(k, n) <= PROMISE < most(k + 1, n)


def test_the_line_lets_through_as_many_worse_ones_as_allowed_and_not_one_more() -> None:
    doubt, worse = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    for allowed, kept in ((-1, 0), (0, 1), (1, 3), (2, 5), (3, 6)):
        assert (doubt < line(doubt, worse, allowed)).sum() == kept


def test_answers_that_look_the_same_as_one_too_many_are_passed_on_together() -> None:
    doubt, worse = np.array([0.1, 0.5, 0.5, 0.5]), np.array([0.0, 0.0, 1.0, 0.0])
    assert (doubt < line(doubt, worse, 0)).sum() == 1


def test_it_finds_what_the_small_model_is_bad_at() -> None:
    got = learn(some(600))
    assert got.keeps > 0.65  # 70 in 100 are never worse
    assert got.a_draw_keeps < 0.25
    new = some(400, seed=1)
    kept = [t for t in new if got.risk.keeps(t.question, t.answer, t.written)]
    assert sum(t.worse for t in kept) / len(new) <= PROMISE
    assert len(kept) / len(new) > 0.65


def test_with_nothing_to_go_by_it_keeps_no_more_than_the_promise_allows() -> None:
    draw = random.Random(3)
    tries = [Try(f"Number {draw.randrange(10**6)}?", "Yes.", 2, draw.random() < 0.2, str(i)) for i in range(1500)]
    got = learn(tries[:700])
    worse = sum(t.worse for t in tries[700:] if got.risk.keeps(t.question, t.answer, t.written))
    assert worse / 800 <= PROMISE


def test_too_few_conversations_keep_nothing_however_many_questions_they_have() -> None:
    assert learn(some(98)).keeps == 0
    got = learn(some(900, talk=10))
    assert (got.counted, got.may_be_worse, got.keeps) == (90, -1, 0)
    assert not got.risk.keeps("Where is number 5?", "It is 5.", 5)


def test_a_model_that_is_hardly_ever_worse_keeps_everything() -> None:
    got = learn(some(400, bad_words=0.0))
    assert (got.worse, got.keeps, got.a_draw_keeps) == (0, 1.0, 1.0)
    assert got.risk.keeps("Anything at all, however strange?", "", 10**6)


def test_answers_the_app_could_not_read_count_as_questions_but_not_as_kept() -> None:
    got = learn(some(400, bad_words=0.0), unread=100)
    assert (got.counted, got.keeps, got.a_draw_keeps) == (500, 0.8, 0.8)


def test_the_same_pairs_give_the_same_table() -> None:
    assert learn(some(200)) == learn(some(200))


def test_no_pairs_is_said_and_not_guessed() -> None:
    with pytest.raises(ValueError, match="no pairs"):
        learn([])


def test_what_it_learnt_can_not_be_read_as_words() -> None:
    seen = marks("My name is Asha Rao", "Noted.", 3)
    assert all(isinstance(place, int) for place in seen.words)
