import json

import pytest
from distill_core.shapes import Shape

REWRITE = Shape((("question", "text"), ("asks_for_opinion", "yes_or_no")))
SAID = '{"question": "How long is the notice period?", "asks_for_opinion": false}'


def test_only_the_values_are_left_and_the_wrapping_comes_back():
    short = REWRITE.shorten(SAID)
    assert short == "How long is the notice period?\nfalse"
    assert REWRITE.expand(short) == SAID


@pytest.mark.parametrize(
    "question",
    [
        'Is "net 30" the rule?',
        "one\ntwo",
        r"C:\new\table",
        "किराया कितना है?",
        "a {b} [c]: d, e",
        "\\",
        "\\n",
        "ends with \\",
    ],
)
def test_every_text_comes_back_as_it_was(question):
    reply = json.dumps({"question": question, "asks_for_opinion": True}, ensure_ascii=False)
    short = REWRITE.shorten(reply)
    assert short is not None and len(short.split("\n")) == 2
    assert json.loads(REWRITE.expand(short)) == json.loads(reply)


def test_what_stands_around_the_answer_is_dropped_as_the_app_does():
    assert REWRITE.shorten(f"Here you go:\n```json\n{SAID}\n```") == REWRITE.shorten(SAID)
    assert REWRITE.expand("What is it?\nfalse\n") == REWRITE.expand("What is it?\nfalse")


@pytest.mark.parametrize(
    "reply",
    [
        "no JSON at all",
        '{"question": "only one"}',
        '{"question": "one more", "asks_for_opinion": true, "why": "because"}',
        '{"question": "a word for yes", "asks_for_opinion": "true"}',
        '{"question": 3, "asks_for_opinion": true}',
        '{"question": null, "asks_for_opinion": true}',
        '{"question": "", "asks_for_opinion": true}',  # an empty first line would be lost on the way
        '{"question": " a space first", "asks_for_opinion": true}',
    ],
)
def test_a_reply_that_would_not_come_back_exactly_is_not_taught(reply):
    assert REWRITE.shorten(reply) is None


@pytest.mark.parametrize(
    "text",
    [
        "",
        "What is it?",
        "What is it?\nmaybe",
        "What is it?\nTrue",
        "a\nb\nfalse",
        "a\\x\nfalse",
        "a\\\nfalse",
        SAID,
        "false\nWhat?",
    ],
)
def test_a_text_in_another_shape_stays_as_it_is(text):
    assert REWRITE.expand(text) == text


def test_the_shape_is_learnt_from_replies():
    other_order = '{"asks_for_opinion": true, "question": "Why?"}'
    assert Shape.of([SAID, other_order]) == REWRITE
    assert REWRITE.shorten(other_order) == "Why?\ntrue"
    assert Shape.of([]) is None
    assert Shape.of([SAID, '{"question": "Why?"}']) is None
    assert Shape.of([SAID, "Why?"]) is None
    assert Shape.of(['{"parts": ["a", "b"]}']) is None  # lists aren't covered yet


def test_a_changed_shape_is_refused():
    assert Shape.load(json.loads(json.dumps(REWRITE.body()))) == REWRITE
    with pytest.raises(ValueError, match="changed"):
        Shape.load(REWRITE.body() | {"fields": [["asks_for_opinion", "yes_or_no"], ["question", "text"]]})
    for fields in ((), (("a", "text"), ("a", "text")), (("a", "number"),)):
        with pytest.raises(ValueError):
            Shape(fields)
