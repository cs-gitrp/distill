import json

import pytest
from distill_learning.dialogues import POINTING, Dialogue, endings, plan
from distill_learning.lessons import Lesson, choose, filled_in
from distill_learning.traffic import Source

TURNS = (
    ("user", "What does the guide say about carpet with mold?"),
    ("assistant", "Throw porous materials such as carpet away when mold is found."),
    ("user", "Is that reasonable, or should I clean it?"),
)
MEANT = "Is it reasonable to throw porous carpet away when mold is found, or should I clean it?"
D = Dialogue("d2-7-1", "mold", "...", "p", "English", ("opinion",), TURNS, MEANT, "throw them away")


def says(question, opinion=True):
    return json.dumps({"question": question, "asks_for_opinion": opinion})


COPY, FULL, HALF = (
    says(TURNS[-1][1]),
    says("Should porous carpet with mold be cleaned?"),
    says("Should carpet be cleaned?"),
)


@pytest.mark.parametrize(
    ("replies", "places", "by"),
    [
        ({"teacher": COPY, "try-1": FULL}, {"teacher": 2, "try-1": 1}, "try-1"),
        ({"teacher": COPY, "try-1": FULL}, {"teacher": 1, "try-1": 2}, "teacher"),
        ({"teacher": COPY, "try-1": HALF, "try-2": FULL}, {"teacher": 1, "try-1": 1, "try-2": 1}, "try-2"),
        ({"try-1": FULL, "teacher": FULL}, {"teacher": 1, "try-1": 1}, "teacher"),
        ({"teacher": COPY, "try-1": FULL}, {"teacher": 5, "try-1": None}, "teacher"),
        ({"teacher": "no JSON", "try-1": COPY}, {"teacher": 1, "try-1": 3}, "try-1"),
    ],
    ids=["higher", "the search has the last word", "fills in more", "its own", "only one finds it", "unreadable"],
)
def test_the_search_decides_and_then_what_was_filled_in(replies, places, by):
    lesson = choose(D, replies, places)
    assert lesson.by == by and json.loads(lesson.reply)["question"] == json.loads(replies[by])["question"]


def test_a_question_nobody_finds_the_answer_to_teaches_nothing():
    assert choose(D, {"teacher": COPY, "try-1": FULL}, {"teacher": None, "try-1": None}) is None
    assert choose(D, {}, {}) is None


def test_whether_an_opinion_is_asked_is_what_most_replies_say_and_the_note_has_no_vote():
    replies = {"teacher": says("a b c", False), "try-1": says("a b c"), "try-2": says("a b c")}
    note = json.dumps({"question": MEANT})
    places = {"meant": 1, "teacher": 2, "try-1": 2, "try-2": 2}
    lesson = choose(D, replies | {"meant": note}, places)
    assert lesson == Lesson("meant", json.dumps({"question": MEANT, "asks_for_opinion": True}), 1)


def test_only_what_was_said_before_and_not_typed_counts_as_filled_in():
    assert filled_in(D, TURNS[-1][1]) == 0
    assert filled_in(D, MEANT) > filled_in(D, "Should carpet be cleaned?") == 1
    assert filled_in(D, "Is asbestos dangerous?") == 0  # nobody said that


def test_each_follow_up_ends_a_conversation_of_its_own():
    turns = tuple((("user", "assistant")[i % 2], f"turn {i}") for i in range(5))
    d = Dialogue("d2-7", "s", "text", "p", "English", ("short", "back"), turns, "all of it", "words")
    one, two = endings(d)
    assert (one.id, one.turns, one.leans, one.meant, one.answer) == ("d2-7-1", turns[:3], ("short",), "", "")
    assert (two.id, two.turns, two.leans) == ("d2-7-2", turns, ("short", "back"))


def test_lessons_point_back_more_often_and_the_exam_does_not():
    sources = [Source(f"s{i}", f"Title {i}", ("text",)) for i in range(4)]
    plain, both = plan(sources, 2000, seed=5), plan(sources, 2000, seed=5, lessons=1000)

    def alone(plans):
        leans = [k for p in plans for k in p.leans]
        return sum(k in ("whole", "deeper") for k in leans) / len(leans)

    assert alone(both[:1000]) < 0.7 * alone(both[1000:])
    assert alone(both[1000:]) == pytest.approx(alone(plain[1000:]), abs=0.05)
    assert set(POINTING) == {k for p in plain for k in p.leans}
