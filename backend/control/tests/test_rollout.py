import random

import pytest
from distill_control.rollout import STEPS, Limits, Rollout, Seen, Stage, at_least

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
    r.saw(Seen(1.0, must_pass_broken=True))
    assert r.stage is Stage.ROLLED_BACK and not any(r.takes(str(i)) for i in range(1000))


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
        with pytest.raises(PermissionError):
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
    r.saw(Seen(1.0, must_pass_broken=True))
    assert [e.stage for e in told] == [Stage.CANARY, Stage.ROLLED_BACK] and told[-1].share == 0


def test_the_binomial_tail():
    assert at_least(0, 10, 0.1) == 1 and at_least(1, 10, 0.1) == pytest.approx(1 - 0.9**10)
    assert at_least(10, 10, 0.5) == pytest.approx(0.5**10, rel=1e-3)
