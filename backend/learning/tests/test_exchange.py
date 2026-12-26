import json

import pytest
from distill_learning.exchange import Unreadable, read_reply, read_request


def stream(*choices):
    return "".join(f"data: {json.dumps({'choices': [c]})}\n\n" for c in choices).encode() + b"data: [DONE]\n\n"


def pieces(*calls, together=False):
    """A streamed reply that brings these pieces of tool calls, in one chunk or one after another."""
    groups = [list(calls)] if together else [[c] for c in calls]
    return stream(*({"delta": {"tool_calls": g}} for g in groups), {"delta": {}, "finish_reason": "tool_calls"})


def made(reply):
    calls = read_reply(reply)["choices"][0]["message"]["tool_calls"]
    return [(c["function"]["name"], c["function"]["arguments"]) for c in calls]


RENT, DATE = ({"name": "get_rent", "arguments": '{"x":1}'}, {"name": "get_date", "arguments": '{"y":2}'})
BOTH = [("get_rent", '{"x":1}'), ("get_date", '{"y":2}')]


@pytest.mark.parametrize("together", [True, False])
@pytest.mark.parametrize(
    "calls",
    [
        [{"id": "a", "function": RENT}, {"id": "b", "function": DATE}],
        [{"index": 0, "id": "a", "function": RENT}, {"index": 0, "id": "b", "function": DATE}],
        [{"function": RENT}, {"function": DATE}],
        [{"index": 0, "id": "a", "function": RENT}, {"index": 1, "id": "b", "function": DATE}],
    ],
    ids=["no index", "the same index", "neither index nor id", "as documented"],
)
def test_two_calls_made_at_once_stay_two(calls, together):
    assert made(pieces(*calls, together=together)) == BOTH


def test_pieces_of_calls_that_arrive_mixed_find_their_own():
    a, b = {"index": 0, "id": "a"}, {"index": 1, "id": "b"}
    begin = [a | {"function": {"name": "get_rent", "arguments": ""}}, b | {"function": {"name": "get_date"}}]
    rest = [(1, '{"y"'), (0, '{"x":'), (1, ":2}"), (0, "1}")]
    assert made(pieces(*begin, *({"index": i, "function": {"arguments": t}} for i, t in rest))) == BOTH


def test_a_call_whose_later_pieces_have_no_id_is_one_call():
    first = {"id": "a", "function": {"name": "get_rent", "arguments": '{"x"'}}
    assert made(pieces(first, {"function": {"arguments": ":1}"}})) == BOTH[:1]
    renamed = {"index": 0, "id": "other", "function": {"arguments": ":1}"}}  # some servers make up an id per piece
    assert made(pieces(first | {"index": 0}, renamed)) == BOTH[:1]


def test_a_tool_that_takes_nothing_may_get_nothing():
    assert made(pieces({"id": "a", "function": {"name": "now"}})) == [("now", "")]


WHOLE = {"finish_reason": "stop"}
BROKEN_CALL = {"function": {"name": "f", "arguments": '{"x":1}{"y":2}'}}


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"\xff\xfe",
        'data: {"choices": [{"delta": {"content": "न'.encode()[:-1],
        json.dumps({"choices": [WHOLE]}).encode(),
        json.dumps({"choices": [WHOLE | {"message": None}]}).encode(),
        json.dumps({"choices": [WHOLE | {"message": "hi"}]}).encode(),
        json.dumps({"choices": [WHOLE | {"message": {"tool_calls": 5}}]}).encode(),
        json.dumps({"choices": [WHOLE | {"message": {"tool_calls": [BROKEN_CALL]}}]}).encode(),
        json.dumps({"choices": 5}).encode(),
        b'{"choices": ' + b"[" * 200_000,
        stream(None),
        stream({"delta": "text"}),
        stream({"delta": {"tool_calls": ["x"]}}),
        stream(
            {"index": "a", "delta": {}, "finish_reason": "stop"}, {"index": 0, "delta": {}, "finish_reason": "stop"}
        ),
        stream({"delta": {"content": "cut"}}),
        pieces(BROKEN_CALL),
        pieces({"index": 0, "function": {"arguments": "{}"}}),
        b"data: 5\n\n",
    ],
)
def test_a_reply_that_makes_no_sense_is_unreadable_and_nothing_else(body):
    with pytest.raises(Unreadable):
        read_reply(body)


@pytest.mark.parametrize(
    "body",
    [
        b"\xff",
        b"[]",
        b'{"messages": [' + b"[" * 200_000,
        b'{"messages": [5]}',
        b'{"messages": [{"role": "assistant", "tool_calls": 5}]}',
        b'{"messages": [{"role": "assistant", "tool_calls": [{"function": 5}]}]}',
    ],
)
def test_a_request_that_makes_no_sense_is_unreadable_and_nothing_else(body):
    with pytest.raises(Unreadable):
        read_request(body)


def test_a_line_separator_inside_the_text_does_not_break_a_stream():
    text = "one\u2028two\x85three"
    body = json.dumps({"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]}, ensure_ascii=False)
    assert read_reply(f"data: {body}\r\n\r\n".encode())["choices"][0]["message"]["content"] == text


def test_an_earlier_broken_call_in_the_conversation_does_not_cost_the_request():
    body = {"messages": [{"role": "assistant", "tool_calls": [BROKEN_CALL]}, {"role": "user", "content": "hi"}]}
    assert len(read_request(json.dumps(body).encode())["messages"]) == 2


@pytest.mark.parametrize("model", ["gemini-3.5-flash-lite:tool_stream", "openai/gpt-oss-20b:tool_stream"])
def test_recorded_streams_with_a_tool_call_are_read(model):
    import pathlib

    file = pathlib.Path(__file__).parents[3] / "evals/conformance/recorded.jsonl"
    rows = map(json.loads, file.read_text(encoding="utf-8").splitlines())
    body = next(r["reply"]["body"] for r in rows if r["id"] == model)
    [(name, arguments)] = made(body.encode())
    assert name == "get_weather" and json.loads(arguments) == {"city": "Pune"}
