from itertools import combinations

import pytest
from distill_envs import made_up
from distill_envs.episodes import Call
from distill_envs.play import play, teacher
from distill_envs.session import Tools
from distill_evals.decide import Measured, Rule, decide
from distill_evals.tries import StepAgreement, all_of, paired, pass_k, step_agreement, steps

FOUND = made_up.unscrubbed(made_up.runs(30)).episodes
TOOLS = Tools(made_up.KINDS)


def test_the_estimate_is_the_share_of_ways_to_pick_k_tries_that_are_all_solved():
    for solved in ([1, 1, 1, 0, 1, 1], [1, 1, 1, 1], [0, 0, 1, 0], [1, 0, 1, 0, 1]):
        ways = list(combinations(solved, 3))
        assert all_of([bool(s) for s in solved], 3) == pytest.approx(sum(map(all, ways)) / len(ways))
    assert all_of([True] * 3, 4) is None
    assert all_of([True, None, True, True, True], 4) == 1


def test_a_model_that_solves_nine_in_ten_is_less_reliable_than_it_looks():
    tries = {f"t{n}": [n % 10 != t for t in range(10)] for n in range(100)}
    once, four = pass_k(tries, 1).share, pass_k(tries, 4).share
    assert once.mean == pytest.approx(0.9) and four.mean == pytest.approx(0.6)
    assert four.low < 0.6 < four.high


def test_tries_nobody_could_grade_are_counted():
    tries = {f"t{n}": [True] * 4 for n in range(20)} | {"lost": [True, True, None, True]}
    found = pass_k(tries, 4)
    assert (found.share.n, found.left_out, found.ungraded) == (20, 1, 1)
    assert found.share.mean == 1 and found.share.low < 0.95  # twenty tasks prove little


def test_too_few_to_say_how_sure_is_no_number_and_no_crash():
    nothing = pass_k({"a": [None, True], "b": [True]}, 4)
    assert (nothing.share, nothing.left_out, nothing.ungraded) == (None, 2, 1)
    assert pass_k({}, 4).share is None
    assert pass_k({f"t{n}": [True] * 4 for n in range(19)}, 4).share is None
    assert step_agreement([]) == StepAgreement(0, None, None, None, None, 0)
    few = step_agreement([(e, play(e, TOOLS, teacher(e))) for e in FOUND[:9]])
    assert (few.runs, few.tool, few.exact) == (9, None, None)


def test_tasks_of_one_conversation_widen_the_interval():
    tries = {f"t{n}": [n // 4 % 2 == 0] * 4 for n in range(160)}
    alone = pass_k(tries, 4).share
    together = pass_k(tries, 4, {t: str(int(t[1:]) // 4) for t in tries}).share
    assert together.high - together.low > 1.7 * (alone.high - alone.low)


def test_two_models_are_paired_for_the_decision():
    good = {f"t{n}": [True] * 4 for n in range(600)}
    worse = good | {f"t{n}": [True, True, True, False] for n in range(60)}
    s, t, left_out = paired(worse, good | {"t599": [True] * 3}, 4)
    assert (len(s), left_out) == (599, 1)
    m = Measured([1.0] * 599, [1.0] * 599, [True], 0.1, 0.9, s, t, [True], [True])
    gate = next(g for g in decide(m, Rule(agent=True)).gates if g.name == "solved in every try")
    assert gate.ok is False and gate.value < -0.08
    with pytest.raises(ValueError):
        paired(good, {}, 4)


def test_the_original_model_takes_all_the_right_steps():
    found = step_agreement([(e, play(e, TOOLS, teacher(e))) for e in FOUND])
    assert found.runs == 30 and found.tool and found.exact
    assert found.tool.mean == found.arguments.mean == found.needed.mean == found.exact.mean == 1
    assert 0.7 < found.tool.low < 1 == found.tool.high  # 26 runs prove little


def test_each_call_is_graded_and_what_is_missing_named():
    e = next(e for e in FOUND if len(e.calls) == 1 and "C-1000" in e.calls[0].arguments)
    (call,) = e.calls
    other = Call(call.name, call.arguments.replace("C-1000", "C-1007"))

    def model(calls):
        turns = iter([calls])

        def reply(messages, _):
            made = [
                {"id": str(n), "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for n, c in enumerate(next(turns, []))
            ]
            return {"role": "assistant", "content": "" if made else e.answer, **({"tool_calls": made} if made else {})}

        return reply

    twice = steps(e, play(e, TOOLS, model([call, call])))
    assert [c.needed for c in twice.calls].count(True) == 1 and twice.missed == ()
    assert (twice.tool, twice.needed) == (1, 0.5)
    wrong = steps(e, play(e, TOOLS, model([other])))
    assert wrong.tool == 1 and wrong.arguments < 1 and wrong.calls[0].like == call
    nothing = steps(e, play(e, TOOLS, model([])))
    assert nothing.calls == () and nothing.missed == (call,) and nothing.tool == 0
    found = step_agreement([(e, play(e, TOOLS, teacher(e))) for e in FOUND[:29]] + [(e, play(e, TOOLS, model([])))])
    assert found.exact.mean == pytest.approx(1 - 1 / found.exact.n)
