import pytest
from distill_envs.arguments import closeness, misfit, nearness, normal, read_arguments, read_json, same, words_alike

ORDER = {
    "type": "object",
    "properties": {
        "order_id": {"type": "string", "pattern": "^C-[0-9]+$"},
        "amount": {"type": "number"},
        "reason": {"type": "string", "default": "returned"},
        "note": {"type": "string"},
    },
    "required": ["order_id"],
}


@pytest.mark.parametrize(
    "text",
    [
        "{",
        "[1]",
        '"text"',
        "null",
        '{"a": NaN}',
        '{"a": 1e999}',
        '{"a": 1, "a": 2}',
        "[" * 5000,
        '{"a":' * 60 + "}" * 60,
    ],
)
def test_what_no_tool_could_be_called_with_is_none(text):
    assert read_arguments(text) is None


def test_no_arguments_at_all_are_empty_ones():
    assert read_arguments("") == read_arguments("  ") == read_arguments("{}") == {}


def test_a_value_nested_too_deep_is_refused():
    with pytest.raises(ValueError):
        read_json("[" * 41 + "1" + "]" * 41)


def test_only_what_json_alone_can_tell_apart_is_the_same_call():
    base = normal({"order_id": "C-1", "amount": 5}, ORDER)
    assert normal({"amount": 5.0, "order_id": "C-1"}, ORDER) == base
    assert normal({"order_id": "C-1", "amount": 5, "reason": "returned", "note": None}, ORDER) == base
    for other in ({"amount": "5"}, {"amount": True}, {"reason": "broken"}, {"order_id": "c-1"}, {"order_id": "C-1 "}):
        assert normal({"order_id": "C-1", "amount": 5, **other}, ORDER) != base


def test_a_required_field_that_is_null_stays():
    assert normal({"order_id": None}, ORDER) == '{"order_id":null}'


@pytest.mark.parametrize(
    ("a", "b", "alike"),
    [
        (5, 5.0, True), (5, "5", False), (1, True, False), (0, False, False), ("", None, False), ("A  b", "a B", True),
        ("1.5", "15", False), ("2026-12-05", "2026-1-205", False), ([1, 2], [2, 1], False),
        ({"a": 1}, {"a": 1.0}, True),
    ],
)  # fmt: skip
def test_two_values_are_the_same_only_if_they_are_the_same_kind_of_thing(a, b, alike):
    assert same(a, b) is alike
    assert same(b, a) is alike


def test_what_is_wrong_is_said_in_a_sentence():
    assert misfit({"order_id": "C-1"}, ORDER) is None
    assert "amount" in misfit({"order_id": "C-1", "amount": "5"}, ORDER)
    assert "order_id" in misfit({}, ORDER)


def test_a_broken_schema_or_one_that_points_outside_forbids_nothing():
    assert misfit({"a": 1}, {"type": "nonsense"}) is None
    assert misfit({"a": 1}, {"$ref": "https://example.com/schema.json"}) is None


def test_near_means_every_field_but_free_text_is_the_same():
    asked = {"order_id": "C-1", "note": "please send the lamp back"}
    assert nearness(asked, {"order_id": "C-1", "note": "send the lamp back please"}, ORDER) == 1
    assert nearness(asked, {"order_id": "C-2", "note": "please send the lamp back"}, ORDER) == 0
    assert nearness(asked, {"order_id": "C-1"}, ORDER) == 0
    assert 0 < nearness(asked, {"order_id": "C-1", "note": "please send the kettle back"}, ORDER) < 1


def test_texts_with_other_numbers_are_not_alike_however_much_the_rest_is():
    assert words_alike("the refund for order 1001 please", "the refund for order 1002 please") == 0
    assert words_alike("shipping below 499", "Shipping below 499?") == 1


@pytest.mark.parametrize(
    ("given", "score"),
    [
        ({"order_id": "C-1", "amount": 5}, 1.0),
        ({"order_id": "C-1", "amount": 5, "reason": "returned"}, 1.0),
        ({"order_id": "C-1", "amount": "5"}, 0.5),
        ({"order_id": "C-1", "amount": 6}, 0.5),
        ({"order_id": "C-1"}, 0.5),
        ({"order_id": "C-1", "amount": 5, "note": "x"}, 2 / 3),
        ({}, 0.0),
    ],
)
def test_a_call_is_right_by_the_share_of_its_fields(given, score):
    assert closeness(given, {"order_id": "C-1", "amount": 5}, ORDER) == pytest.approx(score)
