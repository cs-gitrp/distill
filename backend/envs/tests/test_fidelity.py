import json
from dataclasses import replace
from pathlib import Path

import pytest
from distill_envs import made_up
from distill_envs.episodes import Call, Episode, Step
from distill_envs.fidelity import Bar, Ways, allowed, compare, measure, read_bars, written
from distill_envs.live import Live
from distill_envs.replay import Kind
from distill_envs.session import Level
from distill_envs.simulate import Simulator

BARS = read_bars(
    json.loads((Path(__file__).parents[3] / "evals/bars/2026-12-26-phase3-env-fidelity.json").read_text("utf-8"))
)
LOOSE = Bar(fields=0.95, text=0.95, whole=0.9, calls=5, runs=5)
FAQ = {"type": "object", "properties": {"query": {"type": "string"}, "page": {"type": "integer"}}}


def one(run, result, query="how do I return an item", conversation=None, tool="faq", schema=FAQ):
    step = Step((Call(tool, json.dumps({"query": query})),), (result,))
    declared = {"type": "function", "function": {"name": tool, "parameters": schema}}
    return Episode(run, run, (run,), 1.0, "synthetic", None, conversation, ("m",), (), (declared,), (step,), "ok")


@pytest.mark.parametrize(
    ("truth", "answer", "counts"),
    [
        ('{"a": 1, "b": "x"}', '{"b": "X", "a": 1.0}', (2, 2, 0, 0)),
        ('{"a": 1, "b": "x"}', '{"a": 1}', (2, 1, 0, 0)),
        ('{"a": 1}', '{"a": 1, "c": 2}', (2, 1, 0, 0)),
        ('{"a": "1"}', '{"a": 1}', (1, 0, 0, 0)),
        ("[1, 2]", "[1, 2, 3]", (3, 2, 0, 0)),
        ("sent", "sent", (1, 1, 0, 0)),
        ("sent", '{"a": 1}', (1, 0, 0, 0)),
        ('{"a": "the parcel will arrive on monday"}', '{"a": "it comes on monday then ok"}', (0, 0, 1, 0)),
        ("", "", (1, 1, 0, 0)),
    ],
)  # fmt: skip
def test_two_answers_are_compared_value_by_value(truth, answer, counts):
    a = compare(truth, answer)
    assert (a.fields, a.same_fields, a.texts, a.same_texts) == counts
    assert a.whole == (counts[0] == counts[1] and counts[2] == counts[3])


def test_a_judge_only_decides_on_prose():
    judge = lambda a, b: True  # noqa: E731
    assert compare('{"n": 1}', '{"n": 2}', judge).same_fields == 0
    assert compare("the parcel will arrive on monday", "on monday it will be there", judge).same_texts == 1


def test_what_a_held_out_run_was_told_never_answers_for_it():
    """Every run asks the same and is told something else. Were its own answer in the pool, all would agree."""
    runs = [one(f"run{n}", f'{{"n": {n}}}') for n in range(10)]
    m = measure(runs, {"faq": Kind.READ})["faq"][Level.EXACT]
    assert (m.asked, m.answered, m.fields) == (10, 10, 0.0)


def test_nor_does_a_run_of_the_same_conversation():
    runs = [one(f"run{n}", f'{{"n": {n // 2}}}', conversation=f"c{n // 2}") for n in range(10)]
    m = measure(runs, {"faq": Kind.READ})["faq"][Level.EXACT]
    assert (m.answered, m.fields) == (10, 0.0)  # with the other half of each conversation it would be 1.0


def test_the_simulator_is_not_shown_what_it_is_asked_for():
    seen = []

    def complete(prompt):
        seen.append(prompt)
        return '{"n": 0}'

    runs = [one(f"run{n}", f'{{"n": {1000 + n}}}', query=f"question number {n}") for n in range(10)]
    m = measure(runs, {"faq": Kind.READ}, Ways(simulator=Simulator(complete)))["faq"][Level.SIMULATED]
    assert m.fields == 0.0
    for n, prompt in enumerate(seen):
        assert f"question number {n}" in prompt.rsplit("The call to answer", 1)[1]
        assert str(1000 + n) not in prompt


def test_nearly_the_same_is_not_measured_on_calls_that_have_an_exact_recording():
    runs = [one(f"run{n}", '{"n": 1}') for n in range(10)]
    m = measure(runs, {"faq": Kind.READ})["faq"][Level.NEAR]
    assert 0 < m.asked < 20  # only rewordings, and not those that differ by nothing a tool would see
    assert m.fields == 1.0


def test_a_tool_that_changes_something_is_not_measured_and_never_opened():
    runs = [one(f"run{n}", "paid") for n in range(10)]
    assert measure(runs, {"faq": Kind.WRITE}) == measure(runs, {}) == {}


def test_a_tool_that_reads_what_the_run_changed_can_only_be_simulated():
    runs = [one(f"run{n}", '{"n": 1}') for n in range(10)]
    assert list(measure(runs, {"faq": Kind.STATE}, Ways(simulator=Simulator(lambda _: '{"n": 1}')))["faq"]) == [
        Level.SIMULATED
    ]


def test_too_few_calls_to_tell_is_closed():
    runs = [one(f"run{n}", '{"n": 1}') for n in range(10)]
    report = measure(runs, {"faq": Kind.READ})
    assert report["faq"][Level.EXACT].fields == 1.0
    assert Level.EXACT not in allowed(report, BARS)["faq"]
    assert Level.EXACT in allowed(report, dict.fromkeys(Level, LOOSE))["faq"]


def test_the_one_wrong_field_that_matters_does_not_hide_behind_twenty_right_ones():
    def result(n):
        return json.dumps({**{f"f{i}": i for i in range(24)}, "price": n})

    report = measure([one(f"run{n}", result(n)) for n in range(40)], {"faq": Kind.READ})
    m = report["faq"][Level.EXACT]
    assert m.fields == pytest.approx(0.96)
    assert m.whole == 0.0
    assert not m.passes(BARS[Level.EXACT])


def test_an_interval_is_drawn_from_whole_runs():
    """One run with fifty right calls beside nine with a wrong one each: the calls are 85% right, the runs 10%."""
    many = one("run0", '{"n": 1}')
    many = replace(many, steps=many.steps * 50)
    others = [one(f"run{n}", '{"n": 2}', query=f"other {n} thing") for n in range(1, 10)]
    said = Simulator(lambda _: '{"n": 1}')
    m = measure([many, *others], {"faq": Kind.READ}, Ways(simulator=said))["faq"][Level.SIMULATED]
    assert m.fields == pytest.approx(50 / 59)
    low, high = m.fields_95
    assert low < 0.3
    assert high > 0.9


def test_in_the_made_up_shop_only_what_holds_is_opened():
    found = made_up.unscrubbed(made_up.runs(280)).episodes
    report = measure(found, made_up.KINDS, Ways(live=lambda: Live("distill_envs.made_up:shop", made_up.start_of(0))))
    assert set(report) == {"search_help", "convert", "stock", "get_order"}
    opened = allowed(report, BARS)
    assert Level.LIVE in opened["search_help"]
    assert not opened["stock"]  # declared to depend on nothing but its arguments, and it doesn't hold
    assert report["stock"][Level.LIVE].steady
    assert not opened["get_order"]
    assert json.loads(json.dumps(written(report, BARS)))["stock"]["F1"]["open"] is False


def test_a_live_tool_that_says_something_else_each_time_is_closed():
    class Moody:
        n = 0

        def call(self, *_):
            Moody.n += 1
            return '{"n": 1}' if Moody.n % 40 else '{"n": 2}'

        def close(self):
            pass

    m = measure([one(f"run{n}", '{"n": 1}') for n in range(50)], {"faq": Kind.READ}, Ways(live=Moody))
    live = m["faq"][Level.LIVE]
    assert live.fields >= 0.95
    assert live.steady is False
    assert not live.passes(BARS[Level.LIVE])
