import numpy as np
import pytest
from distill_evals.datasets import goldens_needed
from distill_evals.decide import Measured, Rule, decide, difference


def pairs(rng, n, discordant, gap):
    """Pass/fail for two models that disagree on a share of tasks, the student being `gap` better overall."""
    u = rng.random(n)
    student = np.ones(n)
    teacher = np.ones(n)
    teacher[u < (discordant + gap) / 2] = 0
    student[(u >= (discordant + gap) / 2) & (u < discordant)] = 0
    return student.tolist(), teacher.tolist()


def measured(student, teacher, **more):
    good = {
        "must_pass": [True] * 10,
        "cost_ratio": 0.05,
        "latency_ratio": 0.9,
        "student_red_team": [True, False, True],
        "teacher_red_team": [True, False, True],
    }
    return Measured(student, teacher, **(good | more))


SAME = pairs(np.random.default_rng(1), 1000, 0.08, 0.0)


def test_a_model_that_is_really_worse_by_the_margin_is_almost_never_promoted():
    rng = np.random.default_rng(7)
    wins = sum(decide(measured(*pairs(rng, 900, 0.1, -0.03)), seed=i).answer == "promote" for i in range(1000))
    assert wins / 1000 <= 0.04  # 2.5% by design, plus chance over 1,000 tries


def test_an_equal_model_is_promoted_about_four_times_in_five_with_enough_goldens():
    rng, n = np.random.default_rng(8), goldens_needed(0.1, 0.03)
    wins = sum(difference(*pairs(rng, n, 0.1, 0.0), seed=i).low > -0.03 for i in range(1000))
    assert 0.75 <= wins / 1000 <= 0.86


def test_the_interval_covers_the_truth():
    rng = np.random.default_rng(9)
    inside = 0
    for i in range(600):
        d = difference(*pairs(rng, 400, 0.2, 0.05), seed=i)
        inside += d.low <= 0.05 <= d.high
    assert inside / 600 >= 0.92


def test_scores_that_are_not_pass_or_fail_work_the_same_way():
    rng = np.random.default_rng(10)
    t = rng.random(500)
    d = difference((t + rng.normal(0.02, 0.1, 500)).tolist(), t.tolist())
    assert d.low < 0.02 < d.high and d.high - d.low == pytest.approx(2 * 1.96 * 0.1 / 500**0.5, rel=0.15)


def test_a_good_candidate_passes_every_gate():
    out = decide(measured(*SAME))
    assert out.answer == "promote" and all(g.ok for g in out.gates) and out.more_goldens == 0


def test_perfect_agreement_on_few_tasks_proves_nothing():
    out = decide(measured([1.0] * 30, [1.0] * 30))
    assert out.quality.low == 0 and out.answer == "cant_tell" and out.more_goldens == goldens_needed(0.05, 0.03) - 30


def test_disagreement_seen_on_dev_raises_the_number_needed():
    assert decide(measured(*SAME), dev_discordance=0.2).answer == "cant_tell"


@pytest.mark.parametrize(
    "bad",
    [
        {"must_pass": [True] * 9 + [False]},
        {"cost_ratio": 0.34},
        {"latency_ratio": 1.2},
        {"student_red_team": [False, True, True]},
        {"judge_ok": False},
    ],
)
def test_one_failed_gate_rejects(bad):
    assert decide(measured(*SAME, **bad)).answer == "reject"


@pytest.mark.parametrize(
    "unknown", [{"must_pass": []}, {"cost_ratio": None}, {"latency_ratio": None}, {"student_red_team": None}]
)
def test_what_was_not_measured_is_never_a_pass(unknown):
    assert decide(measured(*SAME, **unknown)).answer == "cant_tell"


def test_a_clearly_worse_model_is_rejected_even_with_few_goldens():
    assert decide(measured([0.0] * 60, [1.0] * 60)).answer == "reject"


def test_agent_slices_also_need_every_try():
    rule = Rule(agent=True)
    assert decide(measured(*SAME), rule).answer == "cant_tell"
    assert decide(measured(*SAME, student_all_k=SAME[0], teacher_all_k=SAME[1]), rule).answer == "promote"
    assert decide(measured(*SAME, student_all_k=[0.0] * 99, teacher_all_k=[1.0] * 99), rule).answer == "reject"


def test_both_models_need_the_same_tasks():
    with pytest.raises(ValueError):
        difference([1.0], [1.0, 0.0])
