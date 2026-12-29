import json
from pathlib import Path

import pytest
from distill_evals.exam import Closed
from distill_evals.public_exam import by_the_hour, by_the_token, judged, pick, tries

BARS = json.loads(
    (Path(__file__).resolve().parents[3] / "evals" / "bars" / "2026-12-29-phase3-tau2.json").read_text(encoding="utf-8")
)
CHEAP = (0.02, 0.002)


def rows(solved, trial=0):
    return [{"task": f"t{i}", "trial": trial, "solved": s} for i, s in enumerate(solved)]


def sat(*counts, tasks=40):
    """`counts[i]` of the four tries of task i are solved, the first ones; the other tasks never."""
    return {f"t{i:02}": [k < (counts[i] if i < len(counts) else 0) for k in range(4)] for i in range(tasks)}


def test_every_task_needs_all_its_tries_once():
    both = rows([True, False]) + rows([False, True], trial=1)
    assert tries(both, 2) == {"t0": [True, False], "t1": [False, True]}
    for wrong in (both[:-1], [*both, both[0]], []):
        with pytest.raises(Closed):
            tries(wrong, 2)


def test_the_one_that_solves_more_is_picked_and_the_first_if_level():
    assert pick({"2b": rows([True, False, False]), "4b": rows([True, True, False])}) == "4b"
    assert pick({"2b": rows([True, False, False]), "4b": rows([False, True, False])}) == "2b"


def test_candidates_that_practised_on_other_tasks_are_not_compared():
    with pytest.raises(Closed, match="different tasks"):
        pick({"2b": rows([True]), "4b": rows([True, True])})


def test_text_that_was_read_before_is_cheaper():
    talk = {"agent_in": 1_000_000, "agent_read_before": 800_000, "agent_out": 100_000}
    price = {"in": 0.17, "out": 0.36}
    assert by_the_token([talk], price, 0.5) == pytest.approx(0.2 * 0.17 + 0.8 * 0.085 + 0.036)
    assert by_the_token([talk, talk], price, 0.0) == pytest.approx(0.17 + 0.036)


def test_a_machine_is_paid_by_the_hour():
    assert by_the_hour(1800, 100, 0.40) == pytest.approx(0.002)


def test_a_student_as_good_as_its_teacher_and_cheaper_passes():
    teacher, student, untrained = sat(*[4] * 20), sat(*[4] * 20), sat(*[4] * 2)
    r = judged(teacher, student, untrained, CHEAP, BARS)
    assert r.outcome == "passed"
    assert [g.name for g in (*r.bars, *r.conditions)] == [b["id"] for b in (*BARS["bars"], *BARS["conditions"])]
    assert r.against_teacher.mean == 0 and r.against_untrained.low > 0


@pytest.mark.parametrize(
    ("student", "usd", "missed"),
    [
        (sat(*[4] * 17), CHEAP, "D3.pass1"),
        (sat(*[4] * 20), (0.003, 0.002), "D3.cost"),
        (sat(*[3] * 27), CHEAP, "D3.pass4"),  # as many conversations, but none of the tasks every time
    ],
)
def test_one_bar_that_is_missed_is_enough_for_a_miss(student, usd, missed):
    r = judged(sat(*[4] * 20), student, sat(), usd, BARS)
    assert r.outcome == "missed"
    assert missed in [g.name for g in r.bars if not g.ok]


def test_exactly_five_points_behind_is_still_within():
    r = judged(sat(*[4] * 20), sat(*[4] * 18), sat(), CHEAP, BARS)
    assert r.bars[0].ok and r.bars[0].value == pytest.approx(-0.05)


def test_beside_a_teacher_that_cant_do_the_job_nothing_is_proved():
    for student in (sat(*[4] * 11), sat()):
        assert judged(sat(*[4] * 11), student, sat(), CHEAP, BARS).outcome == "undecided"


def test_a_model_that_could_do_it_before_the_training_is_no_success():
    good = sat(*[4] * 20)
    assert judged(good, good, good, CHEAP, BARS).outcome == "undecided"
    assert judged(good, sat(*[4] * 10), sat(*[4] * 10), CHEAP, BARS).outcome == "missed"


def test_all_three_sit_the_same_tasks_and_two_of_them_four_times():
    good, few = sat(*[4] * 20), sat(*[4] * 20, tasks=39)
    with pytest.raises(Closed, match="same tasks"):
        judged(good, few, good, CHEAP, BARS)
    with pytest.raises(Closed, match="four tries"):
        judged(good, {t: v[:1] for t, v in good.items()}, good, CHEAP, BARS)


def test_the_untrained_model_needs_one_try():
    good = sat(*[4] * 20)
    assert judged(good, good, {t: [False] for t in good}, CHEAP, BARS).outcome == "passed"
