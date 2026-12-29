import json
import random

import pytest
from distill_core.alike import Usual, alike, usual

READS = {"question": {"text": [3, 400]}, "asks_for_opinion": "yes_or_no"}


def says(question, opinion=False):
    return json.dumps({"question": question, "asks_for_opinion": opinion})


@pytest.mark.parametrize(
    ("one", "other", "question", "opinion"),
    [
        (says("How much is it?"), "Sure:\n" + says("how much IS it"), 1.0, 1.0),
        (says("How much is the pet deposit?"), says("How much is the rent?", True), 0.73, 0.0),
        (says("यह कितना है?"), says("यह कितना है"), 1.0, 1.0),
        (says("Why?"), says("Who asked?"), 0.0, 1.0),
        (says("Why?"), "no JSON at all", 0.0, 0.0),
        (says("???"), says("!!!"), 1.0, 1.0),
    ],
    ids=["same words", "some", "hindi", "none", "unreadable", "no words"],
)
def test_replies_are_compared_field_by_field(one, other, question, opinion):
    assert alike(one, other, READS) == {"question": question, "asks_for_opinion": opinion} == alike(other, one, READS)


def test_an_answers_place_is_among_those_of_the_exam():
    exam = usual(
        [{"question": q, "asks_for_opinion": o} for q, o in ((0.2, 1.0), (0.6, 1.0), (0.6, 0.0), (1.0, 1.0))], READS
    )
    assert [exam["question"].place(v) for v in (0.0, 0.2, 0.6, 0.9, 1.0)] == [0.0, 0.125, 0.5, 0.75, 0.875]
    assert [exam["asks_for_opinion"].place(v) for v in (0.0, 1.0)] == [0.125, 0.625]
    assert usual([], READS) == {}


def test_answers_like_those_of_the_exam_stand_in_its_middle_and_others_dont():
    r = random.Random(3)
    exam = Usual(tuple(sorted(round(r.random() ** 0.5, 2) for _ in range(500))))
    like = [exam.place(round(r.random() ** 0.5, 2)) for _ in range(200)]
    assert abs(sum(like) / 200 - 0.5) < 0.06 and exam.lower_by(like) < 3
    worse = [exam.place(round(r.random() ** 2, 2)) for _ in range(200)]
    assert exam.lower_by(worse) > 6 > exam.lower_by(worse[:4]) == 0.0
    assert exam.lower_by([exam.place(1.0)] * 200) < 0  # more alike is no reason for anything


def test_the_smaller_the_exam_the_less_it_can_say():
    places = [0.4] * 100
    small, large = Usual((0.5,) * 60), Usual((0.5,) * 600)
    assert 0 < small.lower_by(places) < large.lower_by(places)


def test_the_card_says_it_in_counts_and_a_broken_one_is_refused():
    exam = Usual((0.0, 0.5, 0.5, 1.0))
    assert exam.counted() == [[0.0, 1], [0.5, 2], [1.0, 1]] and Usual.load(exam.counted()) == exam
    for broken in ([], [[0.5, 0]], [[1.0, 1], [0.5, 1]], [[1.5, 3]], [["a", 1]]):
        with pytest.raises((ValueError, TypeError)):
            Usual.load(broken)
