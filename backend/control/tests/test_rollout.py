import random

import pytest
from distill_control.rollout import STEPS, Limits, Rollout, Seen, Stage, WrongCard
from distill_control.watched import at_least
from distill_core.alike import Usual

CARD = "sha256:card"


def started(**limits):
    r = Rollout("rewrite", "student-1", CARD, Limits(**limits))
    r.start(0.0, CARD)
    return r


def feed(r, n, seed=0, gap=5.0, start=0.0, **chances):
    """Send n results, each going wrong with the given chances. Returns how many it took to roll back, or None."""
    rng = random.Random(seed)
    for i in range(n):
        wrong = {name: rng.random() < p for name, p in chances.items()}
        r.saw(
            Seen(
                start + i * gap,
                readable=not wrong.get("unreadable", False),
                error=wrong.get("error", False),
                escalated=wrong.get("escalated", False),
                seconds=9.0 if wrong.get("slow") else 0.4,
            )
        )
        if r.stage is Stage.ROLLED_BACK:
            return i + 1
    return None


def test_a_healthy_student_climbs_every_step_to_production():
    r = started()
    assert feed(r, 200 * len(STEPS)) is None and r.stage is Stage.PRODUCTION
    assert [e.share for e in r.history] == [*STEPS, 1.0]


def test_a_step_needs_both_enough_requests_and_enough_time():
    fast = started()
    feed(fast, 500, gap=0.1)
    assert fast.share == STEPS[0]
    slow = started()
    feed(slow, 150, gap=60)
    assert slow.share == STEPS[0]


@pytest.mark.parametrize("rate", [0.05, 0.10, 0.20])
def test_every_planted_regression_is_caught(rate):
    took = [feed(started(least_s=1e9), 2_000, seed=s, unreadable=rate) for s in range(200)]
    assert None not in took
    assert sorted(took)[100] <= 5 / rate  # typically within the first few failures


def test_a_healthy_student_is_rarely_sent_back():
    # it fails half as often as allowed, on every rule at once
    odds = {"unreadable": 0.0025, "error": 0.005, "escalated": 0.05, "slow": 0.025}
    back = sum(feed(started(), 1_500, seed=s, **odds) is not None for s in range(300))
    assert back / 300 <= 0.05


@pytest.mark.parametrize("what", ["error", "escalated", "slow"])
def test_the_other_rules_also_fire(what):
    r = started()
    assert feed(r, 400, **{what: 0.5}) is not None and r.share == 0 and "allowed" in r.history[-1].why


def test_one_broken_must_pass_case_is_enough():
    r = started()
    r.cases_asked(1.0, {"pets-1": "lacks pets"})
    assert r.stage is Stage.ROLLED_BACK and not any(r.takes(str(i)) for i in range(1000))
    assert r.history[-1].why == "must-pass case pets-1 was broken"


def test_no_step_is_left_before_the_live_model_answered_the_cases():
    r = started()
    r.has_cases = True
    feed(r, 400)
    assert r.share == STEPS[0] and r.waits_for(2_000.0) == ["the must-pass cases"]
    r.cases_asked(2_000.0, {})
    feed(r, 1, start=2_001.0)
    assert r.share == STEPS[1] and r.checked is None  # and again on the next step
    feed(r, 400, start=2_010.0)
    assert r.share == STEPS[1]


@pytest.mark.parametrize("what", ["unreadable", "error", "slow"])
def test_a_model_that_is_somewhat_too_bad_does_not_climb(what):
    # three times as often as allowed: hard to be certain of within the first steps
    allowed = {"unreadable": 0.005, "error": 0.01, "slow": 0.05}[what]
    climbed = 0
    for seed in range(40):
        r = started()
        feed(r, 2_500, seed=seed, **{what: 3 * allowed})
        climbed += r.stage is Stage.PRODUCTION
    assert climbed <= 1


def test_what_went_wrong_on_one_step_is_still_known_on_the_next():
    r = started(windows=(50, 200))
    feed(r, 199)
    r.saw(Seen(1_000.0, readable=False))  # 1 in 200 is allowed, and the step held
    assert r.share == STEPS[1]
    r.saw(Seen(1_001.0, readable=False))
    r.saw(Seen(1_002.0, readable=False))
    assert r.stage is Stage.CANARY
    r.saw(Seen(1_003.0, readable=False))
    assert r.stage is Stage.ROLLED_BACK and "4 of the last 50" in r.history[-1].why


def test_a_regression_in_production_is_caught_despite_a_good_past():
    took = []
    for seed in range(100):
        r = started()
        feed(r, 2_100)  # more than the longest window
        assert r.stage is Stage.PRODUCTION
        took.append(feed(r, 1_000, seed=seed, start=30_000.0, unreadable=0.2))
    assert None not in took and sorted(took)[50] <= 5 / 0.2


def test_after_a_rollback_nothing_brings_it_back():
    r = started()
    r.roll_back(5.0, "asked by a person")
    feed(r, 2_000)
    assert r.stage is Stage.ROLLED_BACK and len(r.history) == 2
    with pytest.raises(ValueError):
        r.start(9.0, CARD)


def test_only_the_approved_card_starts_it():
    for approval, card in ((None, CARD), (CARD, "sha256:other"), ("", "")):
        r = Rollout("rewrite", "student-1", approval)
        with pytest.raises(WrongCard):
            r.start(0.0, card)
        assert r.share == 0


def test_a_conversation_stays_on_its_side_as_the_share_grows():
    r = started()
    before = {str(i) for i in range(20_000) if r.takes(str(i))}
    assert 0.007 <= len(before) / 20_000 <= 0.013
    feed(r, 200)
    after = {str(i) for i in range(20_000) if r.takes(str(i))}
    assert r.share == 0.05 and before < after


def test_someone_is_told_about_every_move():
    told = []
    r = Rollout("rewrite", "student-1", CARD, tell=told.append)
    r.start(0.0, CARD)
    r.cases_asked(1.0, {"a": "x", "b": "y"})
    assert "case a was broken, and 1 more" in told[-1].why
    assert [e.stage for e in told] == [Stage.CANARY, Stage.ROLLED_BACK] and told[-1].share == 0


def test_the_binomial_tail():
    assert at_least(0, 10, 0.1) == 1 and at_least(1, 10, 0.1) == pytest.approx(1 - 0.9**10)
    assert at_least(10, 10, 0.5) == pytest.approx(0.5**10, rel=1e-3)


EXAM = random.Random(5)
SECOND = {
    "question": Usual(tuple(sorted(round(EXAM.random() ** 0.5, 2) for _ in range(500)))),
    "asks_for_opinion": Usual((0.0,) * 30 + (1.0,) * 470),
}


def looked_at(stage=None, **limits):
    r = Rollout("rewrite", "student-1", CARD, Limits(**limits), second=SECOND)
    r.start(0.0, CARD)
    r.stage = stage or r.stage
    return r


def answer(rng, wrong=0.0):
    question = 0.05 if rng.random() < wrong else round(rng.random() ** 0.5, 2)
    return {"question": question, "asks_for_opinion": float(rng.random() > 0.06)}


def looks_until_it_goes(r, rng, most, wrong):
    for n in range(1, most + 1):
        r.looked(float(n), answer(rng, wrong))
        if r.stage is Stage.ROLLED_BACK:
            return n
    return None


def test_answers_that_read_well_and_are_wrong_send_a_model_back():
    r = looked_at()
    for n in range(10):
        r.saw(Seen(float(n)))  # nothing is wrong with them as far as anybody can see
        r.looked(float(n), answer(random.Random(n), wrong=1.0))
    assert r.stage is Stage.ROLLED_BACK and len(r.history) == 2
    assert r.history[-1].why.startswith(
        "answers less like the original's in “question” than before it went live: the last "
    )
    assert r.waits_for(9.0) == [] and not r._looks


@pytest.mark.parametrize(("stage", "most"), [(Stage.CANARY, 200), (Stage.PRODUCTION, 600)])
def test_every_third_wrong_answer_is_noticed_too(stage, most):
    took = [looks_until_it_goes(looked_at(stage), random.Random(seed), most, wrong=1 / 3) for seed in range(60)]
    assert sum(t is not None for t in took) >= 57


@pytest.mark.parametrize(("stage", "looks"), [(Stage.CANARY, 500), (Stage.PRODUCTION, 2_000)])
def test_a_model_that_answers_as_in_its_exam_stays(stage, looks):
    gone = [looks_until_it_goes(looked_at(stage), random.Random(seed), looks, wrong=0.0) for seed in range(40)]
    assert sum(t is not None for t in gone) <= 1


def test_a_step_waits_for_its_second_looks_and_while_they_leave_a_doubt():
    r = looked_at(least_requests=10, least_s=0.0)
    feed(r, 10)
    assert r.share == STEPS[0] and r.waits_for(50.0) == ["20 more second looks"]
    for n in range(20):
        r.looked(float(n), {"question": 0.65 if n % 2 else 0.4, "asks_for_opinion": 1.0})
    (doubt,) = r.waits_for(50.0)
    assert "“question”" in doubt and "the last 20 stand at 30 of 100" in doubt and r.stage is Stage.CANARY
    for n in range(40):
        r.looked(float(n), {"question": 0.9, "asks_for_opinion": 1.0})
    feed(r, 1, start=60.0)
    assert r.share == STEPS[1] and "20 more second looks" in r.waits_for(61.0)  # the new step wants its own
    assert len(r._looks) == 60  # and the newest from before still count


def test_a_model_without_an_exam_to_compare_with_gets_no_second_looks():
    r = started()
    for n in range(50):
        r.looked(float(n), {"question": 0.0})
    assert r.stage is Stage.CANARY and not any("second" in w for w in r.waits_for(0.0))
