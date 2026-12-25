import json

import pytest
from distill_core.events import Keep
from distill_learning.recorded import event
from distill_learning.rewrite import OPENING, Judge, example, is_rewrite, latest_message, question_of

PROMPT = OPENING + " ...\n\nConversation:\nuser: a\n\nLatest message: why is\nthat?\n\nReturn ONLY JSON: {...}"
REQUEST = json.dumps({"messages": [{"role": "user", "content": PROMPT}]})


def reply(text):
    message = {"role": "assistant", "content": text, "reasoning_content": "hidden thoughts"}
    return json.dumps({"choices": [{"message": message, "finish_reason": "stop"}]})


def test_only_the_follow_up_prompt_is_this_slice():
    assert is_rewrite(REQUEST)
    assert not is_rewrite(json.dumps({"messages": [{"role": "user", "content": "Translate this"}]}))


def test_the_message_comes_back_out_of_the_prompt():
    assert latest_message(REQUEST) == "why is\nthat?"


@pytest.mark.parametrize(
    ("text", "question"),
    [
        ('{"question": " Why is the limit 5? ", "asks_for_opinion": false}', "Why is the limit 5?"),
        ('```json\n{"question": "Why so?"}\n```', "Why so?"),
        ('{"question": "Why so?"}}', "Why so?"),
        ('{"question": "no"}', None),
        ('{"question": 5}', None),
        ('["question"]', None),
        ("{broken", None),
        ("", None),
        (json.dumps({"question": "x" * 401}), None),
    ],
)
def test_a_reply_is_read_the_way_documind_reads_it(text, question):
    assert question_of(text) == question


def test_an_example_never_holds_the_teachers_hidden_reasoning():
    row = {"request_id": "r", "run_id": "d1-2-1", "request": REQUEST, "reply": reply('{"question": "Why is it 5?"}')}
    made = example(row)
    assert made and "hidden" not in json.dumps(made)
    assert example(row | {"reply": reply("sorry")}) is None


def test_a_result_counts_when_half_of_it_is_from_the_right_part():
    words = [f"w{i}" for i in range(200)]
    judge = Judge(" ".join(words[:100]))
    inside, across, outside = (" ".join(words[a:b]) for a, b in ((10, 40), (85, 125), (120, 160)))
    assert judge.right(inside) and not judge.right(across) and not judge.right(outside) and not judge.right("two words")
    assert judge.hit([outside, inside]) and not judge.hit([outside]) and not judge.hit([])
    assert not judge.possible([outside, across])


def test_only_the_words_that_answer_this_question_count_as_its_answer():
    words = [f"w{i}" for i in range(200)]
    judge = Judge(" ".join(words[:100]), answer=" ".join(words[60:72]))
    same_subject, answers = " ".join(words[:40]), " ".join(words[50:90])
    assert judge.hit([same_subject]) and judge.rank([same_subject]) is None
    assert judge.rank([same_subject, answers]) == 2
    assert judge.answerable([same_subject, answers]) and not judge.answerable([same_subject])
    assert not Judge("text").answerable(["text"]) and Judge("text").rank(["text"]) is None


def test_a_recorded_call_is_read_back_whole():
    row = {
        "request_id": "a", "tenant": "t", "app": "x", "at": 1.0, "endpoint": "chat", "model": "m", "route": "default",
        "status": 200, "streamed": False, "completed": True, "total_ms": 1.0, "upstream_ms": 1.0, "overhead_ms": 0.1,
        "first_byte_ms": None, "keep": "content", "run_id": "r", "task": "rewrite", "request_body": "क",
        "response_body": "{}", "usage_tail": None, "links": {"user": "u", "conversation": None, "sources": ["s"]},
    }  # fmt: skip
    e = event(row)
    assert e.keep is Keep.CONTENT and e.request_body == "क".encode() and e.usage_tail == b""
    assert e.links.user == "u" and e.links.sources == ("s",)
