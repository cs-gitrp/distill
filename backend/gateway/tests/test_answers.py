"""An answer goes into the cache in one form and comes out in the other without losing a word."""

import json

import pytest
from distill_gateway.answers import Unfit, as_json, as_stream, counts, read

CALL = {"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}}


def sse(*chunks, end=True):
    lines = [f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks]
    return ("".join(lines) + ("data: [DONE]\n\n" if end else "")).encode()


def delta(finish=None, index=0, **said):
    return {
        "id": "x",
        "model": "m",
        "created": 1,
        "choices": [{"index": index, "delta": said, "finish_reason": finish}],
    }


def whole(finish="stop", **said):
    message = {"role": "assistant", "content": None} | said
    return json.dumps({"id": "x", "choices": [{"index": 0, "message": message, "finish_reason": finish}]}).encode()


def keep(raw, streamed=False, readable=bool, in_json=False):
    return read(raw, streamed, readable, in_json)


def message(raw):
    return json.loads(raw)["choices"][0]["message"]


def test_a_whole_call_is_kept():
    assert message(keep(whole("tool_calls", tool_calls=[CALL])))["tool_calls"] == [CALL]


def test_every_recorded_answer_survives_both_ways(recorded):
    """Each provider's own bytes, streamed or not: into the cache, out as a stream, back in, out as JSON."""
    kept = 0
    for r in recorded:
        streamed = "event-stream" in r["reply"]["headers"].get("content-type", "")
        if r["reply"]["status"] != 200:
            continue
        try:
            first = keep(r["reply"]["body"].encode(), streamed)
        except Unfit as e:
            assert '"finish_reason":"length"' in r["reply"]["body"] or "can't read" in str(e), r["id"]
            continue
        again = keep(as_stream(first, usage=counts(first) is not None), streamed=True)
        a, b = json.loads(first), json.loads(as_json(again))
        assert a["choices"][0]["finish_reason"] == b["choices"][0]["finish_reason"]
        assert {k: v for k, v in message(first).items() if v} == {k: v for k, v in message(again).items() if v}, r["id"]
        assert counts(first) == counts(again)
        if not streamed or "include_usage" in r["request"]:
            assert counts(first)["completion_tokens"], r["id"]
        kept += 1
    assert kept >= 50


@pytest.mark.parametrize(
    "raw",
    [
        whole("length", content="and then the"),
        whole("content_filter", content="I"),
        whole(content=""),
        whole(content="  \n"),
        whole(content=None),
        whole(content=["text"]),
        whole(content="No.", refusal="I can't help with that."),
        whole(content="It is 31 degrees.", annotations=[{"type": "url_citation"}]),
        whole("tool_calls", tool_calls=[CALL | {"function": {"name": "f", "arguments": '{"a": '}}]),
        whole("tool_calls", tool_calls=[CALL | {"function": {"name": "f", "arguments": "[1]"}}]),
        whole("tool_calls", tool_calls=[CALL | {"function": {"name": "", "arguments": "{}"}}]),
        whole("tool_calls", tool_calls=[CALL | {"id": None}]),  # nobody could say what its result belongs to
        whole("tool_calls", tool_calls=[CALL | {"type": "custom"}]),
        json.dumps({"error": {"message": "overloaded"}}).encode(),
        json.dumps({"choices": []}).encode(),
        json.dumps({"choices": [1, 2]}).encode(),
        whole(content="Yes")[:-9],
        b"<html>busy</html>",
        b"\xff\xfe",
        b"[" * 100_000,
        b"",
    ],
)
def test_a_poor_answer_is_not_kept(raw):
    with pytest.raises(Unfit):
        keep(raw)


@pytest.mark.parametrize(
    "raw",
    [
        sse(delta(content="Yes"), delta("stop"), end=False),  # the provider hung up
        sse(delta(content="Yes")),  # never said that it was finished
        sse(delta(content="Yes"), {"error": {"message": "overloaded"}}, delta("stop")),
        sse(delta(content="Yes"), delta(content="No", index=1), delta("stop")),
        sse(delta(content="Yes"), delta(mood="calm"), delta(mood="cross"), delta("stop")),
        sse(delta(tool_calls=[{"index": 0, "function": {"arguments": "{}"}}]), delta("tool_calls")),
        sse(*(delta(tool_calls=[{"index": 0, "id": i, "function": {"name": "f"}}]) for i in "ab"), delta("tool_calls")),
        sse(delta(content="Yes"), "text", delta("stop")),
    ],
)
def test_a_stream_that_can_not_be_put_together_for_certain_is_not_kept(raw):
    with pytest.raises(Unfit):
        keep(raw, streamed=True)


def test_a_tool_call_in_pieces_becomes_one_and_goes_out_numbered():
    def part(**more):
        return delta(tool_calls=[more])

    raw = sse(
        part(index=0, id="c1", type="function", function={"name": "look", "arguments": ""}),
        part(index=0, function={"arguments": '{"q": "a'}),
        part(index=1, id="c2", type="function", function={"name": "send", "arguments": "{}"}),
        part(index=0, function={"arguments": 'b"}'}),
        delta("tool_calls"),
    )
    kept = keep(raw, streamed=True)
    calls = message(as_json(kept))["tool_calls"]
    assert [(c["id"], c["function"]) for c in calls] == [
        ("c1", {"name": "look", "arguments": '{"q": "ab"}'}),
        ("c2", {"name": "send", "arguments": "{}"}),
    ]
    assert all("index" not in c for c in calls)
    first = json.loads(as_stream(kept, usage=False).split(b"\n")[0][6:])
    assert [c["index"] for c in first["choices"][0]["delta"]["tool_calls"]] == [0, 1]


def test_what_the_app_can_not_read_is_not_kept():
    assert keep(whole(content='{"a": 1}'), in_json=True)
    for text, more in (("Sure! {", {"in_json": True}), ("fine", {"readable": lambda text: "question" in text})):
        with pytest.raises(Unfit):
            keep(whole(content=text), **more)


def test_every_copy_has_an_id_and_a_time_of_its_own():
    kept = keep(whole(content="Yes"))
    a, b = json.loads(as_json(kept)), json.loads(as_json(kept))
    assert len({a["id"], b["id"], "x"}) == 3 and a["created"] > 1_700_000_000


def test_a_line_separator_and_half_a_letter_inside_a_text_survive():
    for text in ("one\u2028two\x85three", "half \ud83d"):
        raw = f"data: {json.dumps(delta(content=text))}\r\n\r\n".encode() + sse(delta("stop"))
        assert message(as_json(keep(raw, streamed=True)))["content"] == text
