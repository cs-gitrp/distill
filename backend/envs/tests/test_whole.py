import json
import re

import pytest
from distill_envs.whole import DROPS_THINKING, NOTHING, append_only, dataset_row, labelled, lesson, listen, solved
from distill_evals.teachers import Refused, Teachers, Terms

TOOLS = [{"type": "function", "function": {"name": "look", "parameters": {"type": "object"}}}]
SYSTEM = {"role": "system", "content": "Help the customer."}
HELLO = {"role": "assistant", "content": "Hi! How can I help you today?"}  # the app writes this one itself


def user(text):
    return {"role": "user", "content": text}


def says(text):
    return {"role": "assistant", "content": text}


def looks(n=1, arguments='{"id": "L1001"}'):
    call = {"id": f"c{n}", "type": "function", "function": {"name": "look", "arguments": arguments}}
    return {"role": "assistant", "content": None, "tool_calls": [call]}


def found(text, n=1):
    return {"role": "tool", "content": text, "tool_call_id": f"c{n}"}


class Run:
    """Records calls the way the store gives them back."""

    def __init__(self, run_id="r1", model="gpt-oss-20b"):
        self.run_id, self.model, self.rows = run_id, model, []

    def call(self, messages, reply, why="stop", **more):
        about = {"model": self.model, "source": "synthetic", "host": "h", "user_code": "u", "conversation_code": None}
        request = {"messages": messages, "tools": TOOLS} | more
        self.rows.append(
            about
            | {
                "request_id": f"{self.run_id}-{len(self.rows)}",
                "run_id": self.run_id,
                "at": float(len(self.rows)),
                "request": json.dumps(request),
                "reply": json.dumps({"choices": [{"message": reply, "finish_reason": why}]}),
            }
        )
        return [*messages, reply]


def conversation(run=None, end="Glad it works."):
    run = run or Run()
    so_far = run.call([SYSTEM, HELLO, user("No signal")], looks(), "tool_calls")
    so_far = run.call([*so_far, found("active")], says("Turn off airplane mode."))
    run.call([*so_far, user("Done, thanks")], says(end))
    return run


def contents(talk):
    return [talk.messages[i].get("content") for i in talk.mine]


def test_a_run_is_one_lesson_with_every_turn_the_model_wrote_marked_and_nothing_else():
    (talk,) = listen(conversation().rows).talks
    assert talk.mine == (3, 5, 7) and talk.request_ids == ("r1-0", "r1-1", "r1-2")
    assert contents(talk) == [None, "Turn off airplane mode.", "Glad it works."]
    assert [m["role"] for i, m in enumerate(talk.messages) if i not in talk.mine] == [
        "system", "assistant", "user", "tool", "user",
    ]  # fmt: skip


def test_the_order_in_which_the_calls_arrive_changes_nothing():
    rows = conversation().rows
    assert listen(rows[::-1]).talks == listen(rows).talks


def test_a_turn_whose_call_was_not_recorded_is_read_but_not_learned():
    (talk,) = listen(conversation().rows[1:]).talks
    assert talk.mine == (5, 7)


def test_a_turn_the_app_changed_is_not_the_models_own():
    run = Run()
    so_far = run.call([SYSTEM, user("No signal")], says("Reboot it."))
    run.call([*so_far[:-1], says("Please reboot it, dear customer."), user("Done")], says("Good."))
    whole, first = listen(run.rows).talks
    assert contents(whole) == ["Good."] and contents(first) == ["Reboot it."]


def test_a_reply_that_was_asked_for_again_teaches_only_as_the_one_that_was_used():
    run = Run()
    ask = [SYSTEM, user("No signal")]
    run.call(ask, says("Hm."))
    so_far = run.call(ask, says("Reboot it."))
    run.call([*so_far, user("Done")], says("Good."))
    heard = listen(run.rows)
    assert [contents(t) for t in heard.talks] == [["Reboot it.", "Good."]]
    assert heard.left_out == {"it was asked again, and another reply was used": 1}


def test_a_last_reply_that_was_asked_for_twice_is_the_later_one():
    run = Run()
    for text in ("Hm.", "Reboot it."):
        run.call([SYSTEM, user("No signal")], says(text))
    assert [contents(t) for t in listen(run.rows).talks] == [["Reboot it."]]


@pytest.mark.parametrize(
    ("reply", "why"),
    [
        (says("Turn off airpl"), "length"),
        (says("  "), "stop"),
        (looks(2, '{"id": '), "tool_calls"),
        (looks(2, '["L1001"]'), "tool_calls"),
    ],
)
def test_an_end_that_is_no_use_is_left_away_and_the_turns_before_it_stay(reply, why):
    run = Run()
    so_far = run.call([SYSTEM, user("No signal")], says("Reboot it."))
    run.call([*so_far, user("Still nothing")], reply, why)
    (talk,) = listen(run.rows).talks
    assert contents(talk) == ["Reboot it."] and len(talk.messages) == 3  # not the question nobody answered either


def test_where_a_conversation_splits_the_shared_part_is_taught_once():
    run = Run()
    so_far = run.call([SYSTEM, user("No signal")], says("Reboot it."))
    longer = run.call([*so_far, user("Done")], says("Does it work?"))
    run.call([*so_far, user("I can't")], says("Hold the button."))
    run.call([*longer, user("Yes")], says("Good."))
    first, second = listen(run.rows).talks
    assert contents(first) == ["Reboot it.", "Does it work?", "Good."]
    assert contents(second) == ["Hold the button."] and second.messages[2] == says("Reboot it.")


def test_a_turn_with_other_tools_than_the_lesson_shows_is_not_taught():
    run = Run()
    so_far = run.call([SYSTEM, user("No signal")], says("Reboot it."), tools=[])
    run.call([*so_far, user("Done")], says("Good."))
    heard = listen(run.rows)
    assert contents(heard.talks[0]) == ["Good."]
    assert heard.left_out["it had other tools than the end of its conversation"] == 1


def test_calls_without_a_run_and_calls_nobody_can_read_are_counted():
    rows = conversation().rows
    lost, broken = {**rows[0], "run_id": None}, {**conversation(Run("r2")).rows[0], "reply": "<html>"}
    heard = listen([lost, broken, *rows])
    assert len(heard.talks) == 1
    assert heard.left_out == {
        "it isn't known which run the call belongs to": 1,
        "a call of the run can't be read": 1,
    }


def test_only_a_conversation_that_is_known_to_have_gone_well_may_be_followed():
    rows = [r for name in "abc" for r in conversation(Run(name)).rows]
    talks = listen(rows, {"a": 1.0, "b": 0.0}).talks
    assert [t.run_id for t in solved(talks)] == ["a"]


def test_every_model_that_wrote_a_turn_has_to_be_one_that_may_teach():
    run = Run()
    so_far = run.call([SYSTEM, user("No signal")], says("Reboot it."))
    run.model = "secret-model"
    run.call([*so_far, user("Done")], says("Good."))
    (talk,) = listen(run.rows).talks
    assert talk.models == ("gpt-oss-20b", "secret-model")
    terms = Terms("self-hosted", ("gpt-oss-20b",), "Apache-2.0", "yes", "", "", "", "2026-12-26")
    with pytest.raises(Refused):
        Teachers([terms], "synthetic", "self-hosted").check([dataset_row(talk)])


# tokens


def rendered(keeps_thinking=True):
    """A chat template like Qwen's. As it is, only turns after the last question keep their (empty) thinking part."""

    def render(messages, tools, add):
        last = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=0)
        text = ""
        for i, m in enumerate(messages):
            part = "<think>\n\n</think>\n\n" if m["role"] == "assistant" and (keeps_thinking or i > last) else ""
            calls = [c["function"] for c in m.get("tool_calls") or ()]
            said = [
                f"<call>{c['name']} {' '.join(f'{k}={v}' for k, v in c['arguments'].items())}</call>" for c in calls
            ]
            text += f"<s>{m['role']}\n{part}{m.get('content') or ''}{''.join(said)}<e>\n"
        return text + ("<s>assistant\n<think>\n\n</think>\n\n" if add else "")

    return render


def by_word(text):
    """A tokenizer: words, line ends and signs. Its tokens are numbered as they come."""
    found = [m.span() for m in re.finditer(r"</?\w+>|\n+|\w+|[^\w\n]", text)]
    return list(range(1, len(found) + 1)), found


def test_the_model_learns_its_own_turns_with_their_ends_and_no_other_word():
    render = rendered()
    row = lesson(listen(conversation().rows).talks[0])
    ids, labels = labelled(row, render, by_word)
    text, spans = render(row["messages"], row["tools"], False), by_word(render(row["messages"], [], False))[1]
    learnt = "".join(text[a:b] for (a, b), y in zip(spans, labels, strict=True) if y != NOTHING)
    assert learnt == "<call>look id=L1001</call><e>Turn off airplane mode.<e>Glad it works.<e>"
    assert all(y in (NOTHING, x) for x, y in zip(ids, labels, strict=True))


def test_a_template_that_rewrites_earlier_turns_is_refused():
    row = lesson(listen(conversation().rows).talks[0])
    with pytest.raises(ValueError, match="would not be asked for with the words"):
        labelled(row, rendered(keeps_thinking=False), by_word)


def test_a_token_that_holds_the_question_and_the_answer_is_refused():
    row = lesson(listen(conversation().rows).talks[0])
    with pytest.raises(ValueError, match="half question"):
        labelled(row, rendered(), lambda text: ([1], [(0, len(text))]))


def test_the_templates_rule_for_earlier_turns_is_taken_out_and_no_other_template_is_touched():
    assert append_only("a" + DROPS_THINKING + "b") == "a{%- if true %}b"
    for other in ("{{ messages }}", DROPS_THINKING * 2):
        with pytest.raises(ValueError, match="isn't one we know"):
            append_only(other)
