from __future__ import annotations

import json
import math
import time

import pytest
from distill_core.risk import NUMBERS, PLACES, Risk, evened, marks


def table(limit: float = 0.0, **places: float) -> Risk:
    words = [0.0] * (2 * PLACES)
    for word, weight in places.items():
        (place,) = [p for p in marks("", word, 0).words if p >= PLACES]
        words[place] = weight
    return Risk(tuple(words), (0.0,) * (NUMBERS + 1), 0.0, (0.0,) * NUMBERS, (1.0,) * NUMBERS, limit)


def test_an_answer_that_looks_doubtful_is_passed_on() -> None:
    risk = table(sorry=1.0)
    assert not risk.keeps("Where is my parcel?", "sorry", 1)
    assert table(limit=0.1, sorry=-1.0).keeps("Where is my parcel?", "sorry", 1)


def test_at_the_limit_it_is_passed_on() -> None:
    risk = table(limit=0.0)
    assert risk.of("a", "b", 1) == 0.0
    assert not risk.keeps("a", "b", 1)


def test_the_same_word_counts_apart_in_question_and_answer() -> None:
    risk = table(refund=1.0)
    assert risk.of("refund", "yes", 1) == 0.0
    assert risk.of("yes", "refund", 1) == 1.0


def test_only_the_end_of_a_long_question_is_read_but_its_length_counts() -> None:
    short, long = marks("why " * 700, "yes", 3), marks("Some other words. " * 5000 + "why " * 2000, "yes", 3)
    assert short.words == long.words
    assert short.numbers[0] < long.numbers[0]


def test_words_are_the_same_in_capitals_and_in_hindi_too() -> None:
    assert marks("Parcel", "", 0).words == marks("PARCEL", "", 0).words
    assert len(marks("पार्सल कहाँ है", "", 0).words) > 3


def test_each_half_has_length_one_however_much_is_said() -> None:
    for question in ("one", "one two three four five", "x y " * 400):
        words = marks(question, "fine then", 2).words
        for first in (0, PLACES):
            assert math.isclose(sum(v * v for p, v in words.items() if first <= p < first + PLACES), 1.0)


def test_nothing_at_all_can_be_asked_and_answered() -> None:
    seen = marks("", "", 0)
    assert not seen.words
    assert all(math.isfinite(n) for n in seen.numbers)
    assert math.isfinite(table().of("", "", -5))


def test_one_number_far_out_does_not_decide_alone() -> None:
    far = evened([1e9] * NUMBERS, [0.0] * NUMBERS, [1.0] * NUMBERS)
    assert max(far) <= 7.5


@pytest.mark.parametrize("limit", [0.25, math.inf, -math.inf])
def test_a_table_comes_back_from_its_file_as_it_was(limit: float) -> None:
    risk = table(limit=limit, sorry=0.5, however=-1.25)
    again = Risk.read(json.loads(json.dumps(risk.record(), allow_nan=False)))
    assert again == risk


def test_a_table_that_is_broken_or_newer_is_not_used() -> None:
    record = table().record()
    for wrong in (
        {"version": 2},
        {"numbers": [0.0]},
        {"spread": [0.0] * NUMBERS},
        {"first": math.nan},
        {"words": {"3": math.inf}},
    ):
        with pytest.raises(ValueError, match="risk table"):
            Risk.read({**record, **wrong})


def test_it_is_quick_enough_to_do_while_a_person_waits() -> None:
    risk, question = table(), "Why did it stop at 40 %? " * 4000
    risk.keeps(question, "Because of the valve.", 20)
    took = []
    for _ in range(20):
        start = time.perf_counter()
        risk.keeps(question, "Because of the valve.", 20)
        took.append(time.perf_counter() - start)
    assert min(took) < 0.02  # a wide limit for a busy machine: the measured number is in results/
