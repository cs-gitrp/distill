import json
import re
from pathlib import Path

import pytest
from distill_core.events import CaptureEvent, Keep, Links
from distill_core.store import TraceStore
from distill_envs import made_up
from distill_envs.episodes import dataset_row, how_it_went, load, read, save, still_allowed
from distill_evals import datasets
from distill_evals.contamination import Guard, Registered
from distill_evals.teachers import Refused, Teachers, Terms
from distill_evals.teachers import load as load_terms
from distill_learning.scrub import Scrubber

TOOLS = [{"type": "function", "function": {"name": n, "parameters": {"type": "object"}}} for n in ("look", "pay")]
ASK = [
    {"role": "system", "content": "You serve customers of a shop."},
    {"role": "user", "content": "Where is my order?"},
]


def calling(*calls, ids=True, said=None):
    made = [
        {"id": f"c{i}" if ids else "", "type": "function", "function": {"name": n, "arguments": a}}
        for i, (n, a) in enumerate(calls)
    ]
    return {"role": "assistant", "content": said, "tool_calls": made}


def told(text, n=0):
    return {"role": "tool", "tool_call_id": f"c{n}", "content": text}


def said(text):
    return {"role": "assistant", "content": text}


class Run:
    """Rows as the store gives them, one request after another."""

    def __init__(self, run="run1", **about):
        self.rows, self.about = [], {"run_id": run, "task": "t", "model": "m", "source": "synthetic", **about}

    def add(self, messages, reply, why=None, tools=TOOLS, **more):
        n = len(self.rows) + 1
        request = {"messages": messages, **({"tools": tools} if tools else {}), **more}
        why = why or ("tool_calls" if reply.get("tool_calls") else "stop")
        row = {
            "request_id": f"{self.about['run_id']}-{n}",
            "at": 100.0 + n,
            "user_code": "u",
            "conversation_code": "c",
            "request": json.dumps(request),
            "reply": json.dumps({"choices": [{"message": reply, "finish_reason": why}]}),
        }
        self.rows.append(row | self.about)
        return self


RULES = Terms("ours", ("rules",), "our own code", "yes", "", "", "", "2026-12-26")
OURS = Teachers((RULES,), "made-up", "ours")
TERMS = load_terms(Path(__file__).resolve().parents[3] / "config" / "teachers.json")
LOOK = calling(("look", '{"id": 1}'))


def whole(run="run1", **about):
    """Look, look and pay at the same time, answer."""
    both = calling(("look", '{"id": 2}'), ("pay", '{"id": 2}'))
    first = [*ASK, LOOK, told("on its way")]
    second = [*first, both, told("paid", 1), told("lost", 0)]
    return Run(run, **about).add(ASK, LOOK).add(first, both).add(second, said("It is lost, so I paid it back."))


def why(run, **kw):
    found = read(run.rows, **kw)
    assert not found.episodes
    ((reason, n),) = found.left_out.items()
    assert n == 1
    return reason


def test_a_run_becomes_its_question_its_steps_and_its_answer():
    found = read(whole().rows, outcomes={"run1": 1.0})
    (e,) = found.episodes
    assert not found.left_out
    assert list(e.opening) == ASK
    assert [[c.name for c in s.calls] for s in e.steps] == [["look"], ["look", "pay"]]
    assert e.answer == "It is lost, so I paid it back."
    assert (e.outcome, e.person, e.conversation, e.request_ids) == (1.0, "u", "c", ("run1-1", "run1-2", "run1-3"))


def test_results_of_calls_made_together_go_by_their_ids_not_by_their_order():
    assert read(whole().rows).episodes[0].steps[1].results == ("lost", "paid")


def test_results_without_ids_go_by_their_order():
    both = calling(("look", "{}"), ("pay", "{}"), ids=False)
    back = [{"role": "tool", "content": "first"}, {"role": "tool", "content": "second"}]
    (e,) = read(Run().add(ASK, both).add([*ASK, both, *back], said("done")).rows).episodes
    assert e.steps[0].results == ("first", "second")


def test_the_order_in_which_rows_arrive_and_equal_times_change_nothing():
    rows = [{**r, "at": 100.0} for r in whole().rows]
    assert [e.steps for e in read(rows[::-1]).episodes] == [e.steps for e in read(whole().rows).episodes]


def test_a_request_that_was_sent_twice_is_one_step():
    run = whole()
    other = calling(("look", '{"id": 9}'))
    run.add(ASK, other)  # the first try came back late, with another reply, and nobody used it
    (e,) = read(run.rows).episodes
    assert e.steps == read(whole().rows).episodes[0].steps
    assert len(e.request_ids) == 4


def test_calls_beside_the_loop_are_counted_and_left_alone():
    run = whole().add([{"role": "user", "content": "Give this chat a title"}], said("An order"), tools=None)
    found = read(run.rows)
    assert len(found.episodes) == found.beside == 1


def test_two_agents_side_by_side_in_one_run_are_two_episodes():
    ask = [ASK[0], {"role": "user", "content": "Where is my other order?"}]
    run = Run().add(ASK, LOOK).add(ask, LOOK)
    run.add([*ask, LOOK, told("lost")], said("lost")).add([*ASK, LOOK, told("here")], said("here"))
    assert [(e.id, e.steps[0].results, e.answer) for e in read(run.rows).episodes] == [
        ("run1#0", ("here",), "here"),
        ("run1#1", ("lost",), "lost"),
    ]


def test_a_later_question_in_the_same_run_starts_from_everything_before():
    first = [*ASK, LOOK, told("on its way")]
    again = [*first, said("On its way."), {"role": "user", "content": "And now?"}]
    run = Run().add(ASK, LOOK).add(first, said("On its way."))
    run.add(again, LOOK).add([*again, LOOK, told("here")], said("Here."))
    one, two = read(run.rows).episodes
    assert (one.answer, two.answer) == ("On its way.", "Here.")
    assert [m["role"] for m in two.opening] == [m["role"] for m in again]


def test_a_run_without_a_single_call_is_an_episode_too():
    (e,) = read(Run().add(ASK, said("Which order?")).rows).episodes
    assert (e.steps, e.answer) == ((), "Which order?")


def scrubbed(scrubber, messages, reply):
    body = {"messages": messages, "tools": TOOLS}
    why = "tool_calls" if reply.get("tool_calls") else "stop"
    answered = {"choices": [{"message": reply, "finish_reason": why}]}
    asked, answer = scrubber("run1", json.dumps(body).encode(), json.dumps(answered).encode())
    return json.loads(asked.train)["messages"], json.loads(answer.train)["choices"][0]["message"]


@pytest.mark.parametrize(
    ("finds", "restarted"), [("Asha Verma|Verma", True), ("Asha Verma", False)], ids=["forgot", "missed"]
)
def test_a_name_with_two_stand_ins_is_one_name_and_an_episode_holds_the_last(finds, restarted):
    """The scrubber takes Verma alone for a given name, and after a restart it doesn't know that it did. Or it finds
    nobody in the first request, and somebody in the second."""

    def scrubber():
        return Scrubber(lambda text: [m.span() for m in re.finditer(finds, text)], b"key")

    ask = [ASK[0], {"role": "user", "content": "Where are the 2 orders of Verma?"}]
    look, first = calling(("look", '{"query": "orders of Verma", "most": 2}')), scrubber()
    one = scrubbed(first, ask, look)
    second = scrubber() if restarted else first
    two = scrubbed(second, [*ask, look, told("Asha Verma has 2 orders")], said("Verma has 2 orders."))
    assert one[0][1] != two[0][1]  # the same question, twice, with another name in it
    (e,) = read(Run().add(*one).add(*two).rows).episodes
    (name,) = {t.split()[-1].strip("?") for t in (e.opening[1]["content"], json.loads(e.calls[0].arguments)["query"])}
    assert name in e.steps[0].results[0]
    assert name in e.answer
    assert "Verma" not in json.dumps([e.opening, e.steps[0].results, e.answer, e.calls[0].arguments])


def test_a_time_of_day_in_the_system_prompt_may_move_on():
    def at(clock):
        return [{"role": "system", "content": f"You serve a shop. It is 2026-12-26 {clock}."}, ASK[1]]

    run = Run().add(at("10:59:58"), LOOK).add([*at("11:00:01"), LOOK, told("lost")], said("Lost."))
    assert len(read(run.rows).episodes) == 1


@pytest.mark.parametrize("missing", [0, 1])
def test_a_run_with_a_gap_is_no_episode(missing):
    run = whole()
    del run.rows[missing]
    assert why(run) == ("the run was recorded from the middle on", "a call of the run is missing")[missing]


def test_a_run_cut_in_half_is_no_episode():
    run = whole()
    del run.rows[2]
    assert why(run) == "the run stops before an answer"


@pytest.mark.parametrize(
    ("text", "ended"), [("It is", "length"), ("", "stop"), ("  ", "stop"), ("No", "content_filter")]
)
def test_an_answer_that_was_cut_off_is_no_answer(text, ended):
    assert why(Run().add(ASK, said(text), why=ended)) == "the answer was cut off or empty"


def test_a_result_that_never_came_is_no_episode():
    both = calling(("look", "{}"), ("pay", "{}"))
    assert why(Run().add(ASK, both).add([*ASK, both, told("lost")], said("done"))) == "a tool's result is missing"


def test_an_app_that_went_on_with_something_else_is_no_episode():
    run = Run().add(ASK, LOOK).add([*ASK, calling(("pay", '{"id": 1}')), told("paid")], said("done"))
    assert why(run) == "the app went on with another reply than the recorded one"


@pytest.mark.parametrize(
    ("recorded", "used"),
    [
        ('{"order": "C-1", "amount": 100}', '{"order": "C-1", "amount": 9999}'),
        ('{"order": "C-1", "amount": 100}', '{"order": "C-2", "amount": 100}'),
        ('{"order": "C-1", "amount": 100}', '{"order": "C-1", "amount": "100"}'),
        ('{"order": "C-1", "amount": 100}', '{"order": "C-1", "amount": 100, "twice": true}'),
        ('{"orders": [{"id": 1}, {"id": 2}]}', '{"orders": [{"id": 1}, {"id": 3}]}'),
        ('{"order": "C-1", "do": "approve the refund"}', '{"order": "C-1", "do": "refuse the refund"}'),
        ('{"order": 1', '{"order": 2'),
    ],
)
def test_a_step_with_arguments_nobody_recorded_is_a_gap(recorded, used):
    """The request was sent twice, and the app went on with the reply that isn't in the recording."""
    run = Run().add(ASK, calling(("pay", recorded)))
    run.add([*ASK, calling(("pay", used)), told("paid")], said("I paid it back."))
    assert why(run) == "the app went on with another reply than the recorded one"


def test_what_was_said_beside_a_call_may_be_dropped_by_the_app_and_not_exchanged():
    talking = {**LOOK, "content": "Let me look at order 1."}
    for sent_on, whole_one in ((LOOK, True), ({**LOOK, "content": "Let me look at order 2."}, False)):
        run = Run().add(ASK, talking).add([*ASK, sent_on, told("lost")], said("Lost."))
        assert bool(read(run.rows).episodes) is whole_one


def test_an_earlier_call_that_was_rewritten_later_is_a_gap():
    pay, other = (calling(("pay", json.dumps({"amount": n}))) for n in (100, 9999))
    first = [*ASK, pay, told("paid")]
    run = Run().add(ASK, pay).add(first, LOOK)
    run.add([*ASK, other, told("paid"), LOOK, told("lost")], said("Paid."))
    assert "the run was recorded from the middle on" in read(run.rows).left_out
    assert read(run.rows).episodes == []


def test_a_helper_whose_first_step_came_from_the_cache_is_a_gap_and_its_sibling_is_whole():
    """Two helpers of one run, asked nearly the same. The first step of the second came from the cache, so it isn't
    among the training rows. Its next request is no step of the first helper."""

    def asked(n):
        return [ASK[0], {"role": "user", "content": f"Summarise the open orders of customer number {n} please"}]

    def event(n, route, messages, reply):
        why = "tool_calls" if reply.get("tool_calls") else "stop"
        return CaptureEvent(
            request_id=f"r{n}", tenant="t", app="a", at=100.0 + n, endpoint="chat/completions", model="rules",
            route=route, status=200, streamed=False, completed=True, total_ms=1.0, upstream_ms=1.0, overhead_ms=0.0,
            first_byte_ms=1.0, keep=Keep.CONTENT, run_id="run1", links=Links("u", "c"),
            request_body=json.dumps({"model": "rules", "messages": messages, "tools": TOOLS}).encode(),
            response_body=json.dumps({"choices": [{"message": reply, "finish_reason": why}]}).encode(),
        )  # fmt: skip

    look = calling(("look", "{}"))
    events = [
        event(1, "original", asked(17), look),
        event(2, "cache", asked(18), look),
        event(3, "original", [*asked(18), look, told("2 orders")], said("Customer 18 has 2.")),
        event(4, "original", [*asked(17), look, told("5 orders")], said("Customer 17 has 5.")),
    ]
    found = made_up.unscrubbed(events)
    assert [(e.opening[-1], e.request_ids) for e in found.episodes] == [(asked(17)[-1], ("r1", "r4"))]
    assert found.left_out == {"the run was recorded from the middle on": 1}


def test_tools_that_change_on_the_way_are_no_episode():
    run = Run().add(ASK, LOOK).add([*ASK, LOOK, told("lost")], said("done"), tools=TOOLS[:1])
    assert why(run) == "the tools changed on the way"


def test_a_call_that_cannot_be_read_costs_its_run_and_no_other():
    broken = whole()
    broken.rows[1]["request"] = '{"messages": "?"}'
    found = read([*broken.rows, *whole("run2").rows, *whole(None).rows])
    assert [e.run_id for e in found.episodes] == ["run2"]
    assert found.left_out == {
        "a call of the run can't be read": 1,
        "it isn't known which run the call belongs to": 3,
    }


def test_arguments_that_are_no_json_are_kept_as_the_model_wrote_them():
    bad = calling(("look", '{"id": '))
    (e,) = read(Run().add(ASK, bad).add([*ASK, bad, told("invalid arguments")], said("Sorry.")).rows).episodes
    assert e.calls[0].arguments == '{"id": '


def test_hidden_reasoning_is_not_handed_on():
    thinking = {**LOOK, "reasoning_content": "the customer is angry"}
    (e,) = read(Run().add(ASK, thinking).add([*ASK, thinking, told("lost")], said("Lost.")).rows).episodes
    assert "angry" not in json.dumps([e.opening, e.answer, [s.said for s in e.steps]])


def test_made_up_traffic_streamed_and_retried_comes_out_whole():
    found = made_up.unscrubbed(made_up.runs(35))
    assert (len(found.episodes), dict(found.left_out)) == (35, {})
    assert found.beside == 7


@pytest.mark.parametrize(
    ("said", "went"),
    [
        ({}, None),
        ({"event": '"moved_to_a_person"'}, None),
        ({"success": "true"}, 1.0),
        ({"success": "true", "score": "0.4"}, 0.4),
        ({"success": "true", "score": "0.9", "thumbs": '"down"'}, 0.0),
    ],
)
def test_what_the_app_told_of_a_run_becomes_one_number(said, went):
    store = TraceStore(":memory:", clock=lambda: 200.0)
    try:
        store.note_outcome("t", "shop", "run1", said)
        outcomes = {"run1": how_it_went(store.outcome("t", "shop", "run1"))}
    finally:
        store.close()
    assert outcomes["run1"] == went
    (e,) = read(whole().rows, outcomes).episodes
    assert e.outcome == went


def test_saved_episodes_come_back_the_same(tmp_path):
    kept = made_up.unscrubbed(made_up.runs(7)).episodes
    save(kept, tmp_path / "e.jsonl")
    assert load(tmp_path / "e.jsonl") == kept


def test_an_episode_goes_when_any_of_its_records_was_deleted():
    kept = read([*whole().rows, *whole("run2").rows]).episodes
    assert [e.run_id for e in still_allowed(kept, lambda ids: {"run1-2"} & set(ids))] == ["run2"]


def test_episodes_can_be_split_by_time_and_person_like_any_dataset():
    kept = made_up.unscrubbed(made_up.runs(70)).episodes
    (known,) = (e for e in kept if e.run_id == "run3")  # its question is in a public test set
    guard = Guard([Registered.of("exam", "made up", [known.opening[-1]["content"]])])
    split = datasets.build([dataset_row(e) for e in kept], guard, OURS, datasets.Settings(user_cap=1.0))
    parts = {name: {r["request_id"] for r in getattr(split, name)} for name in ("train", "dev", "golden")}
    assert set().union(*parts.values()) < {e.id for e in kept}
    people = {name: {e.person for e in kept if e.id in ids} for name, ids in parts.items()}
    assert parts["train"] and not people["train"] & people["golden"]


def test_a_run_that_another_model_helped_with_is_no_training_data_without_its_terms():
    guard = Guard([Registered.of("exam", "made up", ["How many bridges does the frozen exam say were painted?"])])
    rows = whole(model="rules").rows
    rows[1]["model"] = "somebody-elses"
    (e,) = read(rows).episodes
    assert e.models == ("rules", "somebody-elses")
    with pytest.raises(Refused, match="somebody-elses"):
        datasets.build([dataset_row(e)], guard, OURS)
    (nameless,) = read(whole(model=None).rows).episodes
    with pytest.raises(Refused, match="a model without a name"):
        datasets.build([dataset_row(nameless)], guard, OURS)


@pytest.mark.parametrize(
    ("provider", "allowed", "other", "really"),
    [
        ("self-hosted", "openai/gpt-oss-20b", "anthropic/claude-sonnet-5", {}),
        ("self-hosted", "openai/gpt-oss-20b", "google/gemini-3.5-flash", {}),
        ("self-hosted", "openai/gpt-oss-20b", "a-fallback", {"a-fallback": "claude-sonnet-5"}),
        ("mistral", "mistral-small-2506", "open-mixtral-8x22b", {}),
    ],
)
def test_the_allowed_model_does_not_speak_for_the_forbidden_one_beside_it(provider, allowed, other, really):
    guard = Guard([Registered.of("exam", "made up", ["How many bridges does the frozen exam say were painted?"])])
    rows = whole(model=allowed).rows
    rows[1]["model"] = other
    (e,) = read(rows).episodes
    with pytest.raises(Refused):
        datasets.build([dataset_row(e)], guard, Teachers(TERMS, "acme", provider, really))
