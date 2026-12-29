import json

import pytest
from distill_core.alike import Far, alike, from_exam

READS = {"question": {"text": [3, 400]}, "asks_for_opinion": "yes_or_no"}


def says(question, opinion=False):
    return json.dumps({"question": question, "asks_for_opinion": opinion})


@pytest.mark.parametrize(
    ("one", "other", "question", "opinion"),
    [
        (says("How much is it?"), "Sure:\n" + says("how much IS it"), 1.0, 1.0),
        (says("How much is the pet deposit?"), says("How much is the rent?", True), pytest.approx(8 / 11), 0.0),
        (says("यह कितना है?"), says("यह कितना है"), 1.0, 1.0),
        (says("Why?"), says("Who asked?"), 0.0, 1.0),
        (says("Why?"), "no JSON at all", 0.0, 0.0),
        (says("???"), says("!!!"), 1.0, 1.0),
    ],
    ids=["same words", "some", "hindi", "none", "unreadable", "no words"],
)  # fmt: skip
def test_replies_are_compared_field_by_field(one, other, question, opinion):
    assert alike(one, other, READS) == {"question": question, "asks_for_opinion": opinion} == alike(other, one, READS)


def exam(questions, opinions=(1.0,)):
    return [{"question": q, "asks_for_opinion": opinions[i % len(opinions)]} for i, q in enumerate(questions)]


def test_far_is_the_least_alike_tenth_of_the_exam_and_twice_that_is_allowed():
    far = from_exam(exam([n / 100 for n in range(1, 101)], (0.0, *[1.0] * 9)), READS)
    assert far == {"question": Far(0.1, 0.22), "asks_for_opinion": Far(0.0, 0.22)}
    assert far["question"](0.1) and not far["question"](0.11)


def test_an_answer_in_the_same_words_is_never_far():
    far = from_exam(exam([1.0] * 95 + [0.6] * 5), READS)
    assert far["question"] == Far(0.6, 0.12) and not far["question"](1.0)
    assert from_exam(exam([1.0] * 50), READS)["question"] == Far(0.0, 0.05)


def test_a_field_in_which_the_two_never_agree_tells_nothing_and_no_exam_says_nothing():
    assert from_exam(exam([0.0] * 30 + [1.0] * 70, (1.0,)), READS).keys() == {"asks_for_opinion"}
    assert from_exam([], READS) == {}
