import json
from dataclasses import replace

import pytest
from distill_learning.dialogues import POINTING, Dialogue, endings, plan
from distill_learning.lessons import Lesson, choose, filled_in, made_up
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
    lesson = choose(D, replies | {"meant": note}, {"meant": 1})
    assert lesson == Lesson("meant", json.dumps({"question": MEANT, "asks_for_opinion": True}), 1)


def test_the_note_is_a_lesson_only_when_the_teacher_finds_nothing_and_only_with_words_that_were_said():
    note = json.dumps({"question": MEANT})
    replies = {"teacher": COPY, "meant": note}
    assert choose(D, replies, {"teacher": 5, "meant": 1}).by == "teacher"
    assert choose(D, replies, {"teacher": None, "meant": 1}).by == "meant"
    # its writer had read the page
    knows = json.dumps({"question": "Should porous carpet with more than 10 square feet of mold be thrown away?"})
    assert choose(D, replies | {"meant": knows}, {"teacher": None, "meant": 1}) is None
    hindi = replace(D, language="Hinglish")
    assert choose(hindi, replies, {"teacher": None, "meant": 1}) is None


def test_what_a_reply_makes_up_counts_against_it():
    assert made_up(D, "Is throwing away carpets with mold reasonable?") == 0  # other forms of what was said
    assert made_up(D, "Should carpet over 10 square feet be cleaned?") == 3
    guess = says("Should porous carpet with mold over 10 square feet be cleaned by professionals?")
    places = {"teacher": 1, "try-1": 1, "try-2": 1}
    assert choose(D, {"teacher": COPY, "try-1": guess, "try-2": HALF}, places).by == "try-2"


def test_a_not_that_was_lost_is_no_lesson_however_well_it_searches():
    said = (("user", "Which costs are deductible?"), ("assistant", "Repairs are. Improvements are not."))
    d = replace(D, turns=(*said, ("user", "And which aren't?")), meant="Which costs are not deductible?")
    lost, kept = says("Which costs are deductible?", False), says("Which costs aren't deductible?", False)
    assert choose(d, {"teacher": lost, "try-1": kept}, {"teacher": 1, "try-1": 2}).by == "try-1"
    # a question that only sounds like a no may lose it
    tag = replace(D, turns=(*TURNS[:2], ("user", "Isn't that a lot of carpet?")), meant="Is that a lot of carpet?")
    assert choose(tag, {"teacher": says("Is it a lot of carpet?")}, {"teacher": 1}).by == "teacher"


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
