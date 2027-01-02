"""One wrong answer in twenty after a model went live: seen against its time in shadow, over thousands of looks."""

import random
import threading

import pytest
from distill_control.rollout import Event, Rollout, Stage
from distill_control.watched import BLOCK, LEAST, MOST, Notes, Strange, Watched
from distill_core.alike import Usual

CARD = "sha256:card"
FIELD = "question"


def answer(rng, wrong=0.0):
    """Like a good small model: every third answer is the same as the original's, few are far off."""
    if rng.random() < wrong:
        return {FIELD: round(rng.random() * 0.4, 2)}
    return {FIELD: 1.0 if rng.random() < 0.35 else round(rng.random() ** 0.4, 2)}


def exam(seed=1, n=500):
    rng = random.Random(seed)
    return {FIELD: Usual(tuple(sorted(answer(rng)[FIELD] for _ in range(n))))}


def live(copies=MOST, seed=0, stage=Stage.PRODUCTION, wrong_in_shadow=0.0):
    r, rng = Rollout("rewrite", "student-1", CARD, second=exam()), random.Random(seed)
    for _ in range(copies):
        r.copied(answer(rng, wrong_in_shadow))
    r.start(0.0, CARD)
    r.stage = stage
    return r


def looks_until_it_goes(r, rng, most, wrong):
    for n in range(1, most + 1):
        r.looked(float(n), answer(rng, wrong))
        if r.stage is Stage.ROLLED_BACK:
            return n
    return None


def test_one_wrong_answer_in_twenty_is_noticed_after_a_time_in_shadow():
    took = [looks_until_it_goes(live(seed=s), random.Random(100 + s), 10_000, 1 / 20) for s in range(6)]
    assert all(took), took
    r = live()
    looks_until_it_goes(r, random.Random(7), 10_000, 1 / 20)
    assert r.history[-1].why.startswith(
        "answers as unlike the original's in “question” as its strangest before it went"
    )


def test_without_copies_the_exam_says_what_is_usual_and_one_in_twenty_stays_unseen():
    r = live(copies=LEAST - 1)
    assert r.watched.usual is r.second
    assert looks_until_it_goes(r, random.Random(1), 5_000, 1 / 20) is None


def test_a_model_that_answers_as_it_did_in_shadow_stays():
    assert [looks_until_it_goes(live(seed=s), random.Random(50 + s), 10_000, 0.0) for s in range(4)] == [None] * 4


def test_a_fault_from_before_the_start_is_held_against_the_exam():
    """Or it would count as usual."""
    with pytest.raises(ValueError, match="needs an exam from newer requests"):
        live(wrong_in_shadow=0.3)
    r = Rollout("rewrite", "student-1", CARD, second=exam())
    assert r.waits_for(0.0) == []
    for n in range(LEAST):
        r.copied(answer(random.Random(n), wrong=0.3))
    (why,) = r.waits_for(0.0)
    assert why.startswith("on 1,000 real requests its answers were less like the original's in “question” than in its")


def test_a_late_fault_shows_despite_a_long_good_past():
    r, rng = live(), random.Random(3)
    assert looks_until_it_goes(r, rng, 12_000, 0.0) is None
    assert looks_until_it_goes(r, rng, 1_000, 1 / 3) is not None


def test_the_newest_copies_count_and_never_more_than_fit():
    w = Watched(exam())
    for _ in range(MOST):
        w.copy({FIELD: 0.0})
    for _ in range(MOST):
        w.copy({FIELD: 1.0})
    assert w.copies == MOST // 2 and w._pairs()[FIELD][0.0] == 0


@pytest.mark.parametrize(
    ("values", "edge", "share"),
    [
        ((0.0,) * 60 + (1.0,) * 940, 0.0, 0.06),  # yes or no, and 6 in 100 differ
        ((1.0,) * 1_000, -1.0, 0.0),  # never yet different: nothing can be strange by its value
        ((0.0,) * 500 + (1.0,) * 500, -1.0, 0.0),  # half of them can't be the strange ones
        (tuple(i / 1_000 for i in range(1_000)), 0.099, 0.1),
    ],
)
def test_what_counts_as_strange(values, edge, share):
    s = Strange.among(Usual(values))
    assert (s.edge, s.share, s.of) == (edge, share, 1_000)


def test_few_strange_answers_are_no_proof_and_a_small_sample_weighs_less():
    s = Strange(0.2, 0.1, 20_000)
    assert s.chance(0, 500) == 1.0 and s.chance(52, 500) > 0.1 and s.chance(100, 500) < 1e-9
    assert Strange(0.2, 0.1, 1_000).chance(100, 500) > s.chance(100, 500)


def goes_on(r, kept, stage):
    """Another server with the same record and these counts."""
    again = Rollout("rewrite", "student-1", CARD, second=exam())
    again.resume([Event(0.0, stage, 1.0, "step held")] if stage is Stage.PRODUCTION else [], 1.0)
    again.watched.load(kept, live=stage is not Stage.SHADOW)
    return again


def test_a_restart_goes_on_counting(tmp_path):
    r, rng = live(), random.Random(5)
    notes = Notes(tmp_path / "counts.json")
    r.keep = lambda counts, wait: notes.keep("s", counts, True)
    assert looks_until_it_goes(r, rng, 1_000, 1 / 20) is None
    kept = Notes(tmp_path / "counts.json").of("s", {})
    again = goes_on(r, kept, Stage.PRODUCTION)
    assert again.watched.usual == r.watched.usual and list(again.watched._blocks) == list(r.watched._blocks)
    assert len(r.watched._blocks) == 1_000 // BLOCK


def test_a_restart_in_shadow_or_just_after_the_start_loses_no_copy():
    r = Rollout("rewrite", "student-1", CARD, second=exam())
    for n in range(LEAST):
        r.copied(answer(random.Random(n)))
    kept = r.watched.dump()
    assert goes_on(r, kept, Stage.SHADOW).watched.copies == LEAST
    assert len(goes_on(r, kept, Stage.PRODUCTION).watched.usual[FIELD].values) == LEAST


@pytest.mark.parametrize(
    "bad", [{}, {"usual": {}, "blocks": []}, {"usual": {FIELD: [[1, 5]]}, "blocks": [{FIELD: 51}]}]
)
def test_counts_that_cannot_be_right_are_not_taken(bad):
    w = Watched(exam())
    with pytest.raises((ValueError, KeyError)):
        w.load(bad, live=True)
    assert w.usual is w.exam and not w._blocks


def test_notes_are_those_of_this_model_and_this_card(tmp_path, caplog):
    notes = Notes(tmp_path / "n.json")
    notes.keep("s", {"student": "a", "card": "1", "copies": []}, wait=True)
    again = Notes(tmp_path / "n.json")
    assert again.of("s", {"student": "a", "card": "1"}) and not again.of("s", {"student": "b", "card": "1"})
    (tmp_path / "n.json").write_text("{half")
    assert Notes(tmp_path / "n.json").of("s", {}) is None and "begin anew" in caplog.text


def test_a_start_waits_for_the_disk_and_a_look_never(tmp_path):
    notes = Notes(tmp_path / "gone" / "n.json")
    with pytest.raises(OSError):
        notes.keep("s", {}, wait=True)
    with notes._writing:  # a disk that hangs
        done = threading.Thread(target=notes.keep, args=("s", {}))
        done.start()
        done.join(2)
        assert not done.is_alive()
