from __future__ import annotations

import random

import measure_router
import numpy as np
from distill_core.risk import marks
from distill_evals.risk import Try, learn, numbers, table


def job(n: int = 300) -> dict[str, object]:
    draw = random.Random(0)
    questions = [f"{draw.choice(['What costs', 'Where is'])} number {i}?" for i in range(n)]
    big = [[1.0, 0.01, 500, "Answer: A", True] for _ in questions]
    small = [
        [float("costs" not in q or draw.random() < 0.5), 0.001, 50, "Answer: A", i % 50 > 0]
        for i, q in enumerate(questions)
    ]
    return {"questions": questions, "models": {"big": big, "small": small, "openrouter": big, "as long": big}}


def test_many_at_once_are_judged_as_one_by_one() -> None:
    tries = [Try(f"What is {i} plus {i * 7}?", f"It is {i}", i % 40, i % 9 == 0, str(i)) for i in range(150)]
    risk = learn(tries).risk
    seen = [marks(t.question, t.answer, t.written) for t in tries]
    many = measure_router._doubt(risk, table(seen), numbers(seen))
    one = [risk.of(t.question, t.answer, t.written) for t in tries]
    assert np.allclose(many, one, atol=1e-4)


def test_a_job_is_tried_with_the_right_models_and_by_the_same_rules_for_both() -> None:
    got = measure_router.tried(job(), seed=0)
    assert (got["original"], [p["small"] for p in got["pairs"]]) == ("as long", ["small"])
    (pair,) = got["pairs"]
    assert pair["could_not_be_read"] == 0.02
    assert pair["keeps"] > pair["a_draw_keeps"]
    assert pair["keeps_by_the_question_alone"] > pair["a_draw_keeps"]  # the questions give it away here
    assert max(pair["keeps"], pair["a_draw_keeps"]) <= 0.98 + 0.02
    assert pair["cost_saved"] > 0


def test_what_was_practised_on_is_left_out_and_nothing_counts_twice() -> None:
    all_of_it = {"questions": ["A b?", "c", "a  B", "d"], "models": {"m": [1, 2, 3, 4]}}
    got = measure_router.new_ones(all_of_it, {measure_router.plain("C!")})
    assert got == {"questions": ["A b?", "d"], "models": {"m": [1, 4]}, "left_out": 2}


def test_surely_more_than_promised_needs_more_than_bad_luck() -> None:
    assert not measure_router._surely_more(3, 100)
    assert not measure_router._surely_more(6, 100)
    assert measure_router._surely_more(8, 100)


def test_a_small_model_nobody_can_read_leaves_everything_to_the_original() -> None:
    unread = job()
    models: dict[str, list[list[object]]] = unread["models"]  # type: ignore[assignment]
    models["small"] = [[0.0, 0.001, 50, "", False] for _ in models["small"]]
    (pair,) = measure_router.tried(unread, seed=0)["pairs"]
    assert (pair["could_not_be_read"], pair["keeps"], pair["a_draw_keeps"], pair["worse"]) == (1.0, 0.0, 0.0, 0.0)


def test_a_job_in_which_nobody_writes_little_counts_as_no_better_than_a_draw() -> None:
    all_long = job()
    models = {m: r for m, r in all_long["models"].items() if m != "small"}  # type: ignore[attr-defined]
    none = measure_router.tried({**all_long, "models": models}, seed=0)
    assert none["pairs"] == []
    some = measure_router.tried(job(), seed=0)
    both = measure_router.together([none, some])
    assert (both["jobs"], both["jobs_without_a_pair"], both["jobs_better_than_a_draw"]) == (2, 1, 1)
    assert both["most_worse_in_a_job"] == some["worse"]
