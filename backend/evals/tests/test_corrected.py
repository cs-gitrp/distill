import numpy as np
import pytest
from distill_evals.corrected import A_DIFFERENCE, A_RATE, _t, codes, counts_for, difference, estimate, mean_95, rate
from distill_evals.decide import Measured, decide
from distill_evals.labels import CANT_TELL, Label, Refused, Standing, Task, Used, draw, standing

Q = "right@1-abc"
WORTH = {"yes": 1.0, "no": 0.0}
NAMES = np.array(["no", "yes"])


def said(d, truth, unclear=()):
    rows = [Label(i, Q, CANT_TELL if i in unclear else truth[i], "ana", 0) for i in d.items]
    return standing(d, rows)


def one_model(r, rate_=0.8, wrong=0.1, tasks=1000, labels=200):
    """What people would say, what the judge says, and the draw."""
    good = r.random(tasks) < rate_
    heard = np.where(r.random(tasks) < wrong, ~good, good)
    listed = [Task((f"r{n}",), f"c{n // 2}") for n in range(tasks)]
    truth, judge = ({f"r{n}": str(NAMES[int(v)]) for n, v in enumerate(x)} for x in (good, heard))
    return draw(listed, Q, labels, 0), truth, judge


def two_models(r, gap=0.0, tasks=1000, labels=200, lenient=0.0):
    luck = r.random(tasks)
    original, student = luck > 0.10, (luck > 0.05 - gap) & ~((luck > 0.10) & (luck < 0.15))
    listed = [Task((f"s{n}", f"t{n}"), f"c{n}") for n in range(tasks)]
    truth, judge = {}, {}
    for n in range(tasks):
        for name, good, extra in ((f"s{n}", student[n], lenient), (f"t{n}", original[n], 0.0)):
            truth[name] = str(NAMES[int(good)])
            judge[name] = "yes" if r.random() < (0.95 if good else 0.1 + extra) else "no"
    return draw(listed, Q, labels, 0), truth, judge


def test_a_judge_that_is_off_is_put_right_and_the_interval_is_shorter_than_labels_alone():
    d, truth, judge = one_model(np.random.default_rng(1), wrong=0.1)
    found = rate(d, said(d, truth), judge, WORTH)
    assert found.judge < 0.77  # it is wrong one time in ten, so it sees fewer good ones
    assert found.best.low < 0.8 < found.best.high
    assert found.best.high - found.best.low < 0.9 * (found.people.high - found.people.low)
    assert (found.best.n, found.people.n) == (1000, 200) and 0.5 < found.trust < 1


def test_a_judge_that_says_yes_to_everything_or_the_opposite_leaves_the_labels_alone():
    d, truth, _ = one_model(np.random.default_rng(2))
    other = {"yes": "no", "no": "yes"}
    for judge in (dict.fromkeys(truth, "yes"), {i: other[v] for i, v in truth.items()}):
        found = rate(d, said(d, truth), judge, WORTH)
        assert found.trust == 0
        assert (found.best.low, found.best.high) == (found.people.low, found.people.high)


def test_two_hundred_perfect_labels_do_not_prove_perfection():
    d, truth, judge = one_model(np.random.default_rng(3), rate_=1.0, wrong=0.0)
    found = rate(d, said(d, truth), judge, WORTH)
    assert found.best.mean == 1 and 0.95 < found.best.low < 0.985


def test_a_judge_that_favours_the_student_cannot_talk_it_through():
    r, naive, right = np.random.default_rng(4), 0, 0
    for _ in range(60):
        d, truth, judge = two_models(r, gap=-0.05, lenient=0.5)
        found = difference(d, said(d, truth), judge, WORTH)
        naive += found.judge > -0.03
        right += found.best.low > -0.03
    assert naive > 45 and right <= 4


def test_the_judge_reads_everything_or_nothing_is_said():
    d, truth, judge = one_model(np.random.default_rng(5))
    judge.pop("r7")
    with pytest.raises(Refused, match="hasn't read 1 of the 1000"):
        rate(d, said(d, truth), judge, WORTH)


def test_leaving_out_the_hard_ones_is_refused():
    d, truth, judge = one_model(np.random.default_rng(6))
    easy = [Label(i, Q, truth[i], "ana", 0) for i in d.items if truth[i] == judge[i]]
    with pytest.raises(Refused, match="still need a label"):
        rate(d, standing(d, easy), judge, WORTH)


def test_labels_of_items_somebody_picked_do_not_count():
    d, truth, judge = one_model(np.random.default_rng(7))
    picked = [i for i in truth if truth[i] == "yes" and i not in set(d.items)][:200]
    found = standing(d, [Label(i, Q, "yes", "ana", 0) for i in picked])
    assert len(found.open) == 200
    with pytest.raises(Refused, match="belong to another draw"):
        rate(d, Standing(dict.fromkeys(picked, "yes"), (), (), (), 0), judge, WORTH)


def test_labels_that_chose_a_judge_do_not_correct_its_rate():
    d, truth, judge = one_model(np.random.default_rng(18))
    rows = [Label(i, Q, truth[i], "ana", 0) for i in d.items]
    for how, question in (("compared", Q), ("quoted", Q), ("compared", "right@2-abd")):  # reworded, the same answers
        used = [Used(i, question, how, "J", 1) for i in d.items[:7]]
        with pytest.raises(Refused, match="7 answers in the list helped to choose a judge"):
            rate(d, standing(d, rows + used), judge, WORTH)
    other = [Used(i, "polite@1-abc", "compared", "J", 1) for i in d.items]
    assert rate(d, standing(d, rows + other), judge, WORTH).best.n == 1000
    fresh = d.without(d.items)  # the next in line
    assert len(fresh.items) == 200 and not set(fresh.items) & set(d.items)
    rows += [Used(i, Q, "compared", "J", 1) for i in d.items] + [Label(i, Q, truth[i], "ana", 2) for i in fresh.items]
    assert rate(fresh, standing(fresh, rows), judge, WORTH).best.n == 800


def test_what_people_could_not_tell_widens_the_interval_both_ways():
    d, truth, judge = one_model(np.random.default_rng(8))
    known, unsure = said(d, truth), said(d, truth, set(d.items[:10]))
    a, b = rate(d, known, judge, WORTH), rate(d, unsure, judge, WORTH)
    assert b.unclear == 10 and b.best.low < a.best.low and b.best.high > a.best.high
    d, truth, judge = two_models(np.random.default_rng(9))
    a = difference(d, said(d, truth), judge, WORTH)
    b = difference(d, said(d, truth, set(d.items[:10])), judge, WORTH)
    assert b.best.low < a.best.low and b.best.high > a.best.high


def test_a_judge_that_cannot_tell_is_counted_and_moves_nothing():
    d, truth, judge = one_model(np.random.default_rng(10))
    found = rate(d, said(d, truth), dict.fromkeys(judge, CANT_TELL), WORTH)
    assert found.judge_cant_tell == 1000 and found.trust == 0 and found.judge == 0.5
    assert found.best.low < 0.8 < found.best.high


def test_a_rare_kind_drawn_more_often_counts_by_its_real_share():
    r, held = np.random.default_rng(11), 0
    for _ in range(200):
        listed = [Task((f"r{n}",), f"c{n}", "rare" if n < 100 else "common") for n in range(1000)]
        good = r.random(1000) < np.where(np.arange(1000) < 100, 0.3, 0.9)  # 0.84 over all
        heard = np.where(r.random(1000) < 0.1, ~good, good)
        truth, judge = ({f"r{n}": str(NAMES[int(v)]) for n, v in enumerate(x)} for x in (good, heard))
        d = draw(listed, Q, {"rare": 80, "common": 80}, int(r.integers(1e9)))
        found = rate(d, said(d, truth), judge, WORTH)
        held += found.best.low <= 0.84 <= found.best.high
    assert held >= 180


def test_tasks_of_one_conversation_are_no_independent_evidence():
    y = np.repeat(np.random.default_rng(12).random(50) < 0.5, 8).astype(float)
    alone, together = mean_95(y.tolist(), range(400)), mean_95(y.tolist(), [n // 8 for n in range(400)])
    assert (together.high - together.low) > 2.3 * (alone.high - alone.low)
    assert mean_95(y.tolist(), [n // 80 for n in range(400)]) is None


def test_one_long_run_makes_all_the_others_count_for_little():
    assert counts_for(codes(range(50))) == counts_for(codes([n % 50 for n in range(500)])) == pytest.approx(50)
    assert counts_for(codes([])) == 0
    mostly_one = [max(0, n - 119) for n in range(200)]  # 120 labels from one run, 80 from as many others
    assert counts_for(codes(mostly_one)) < 3
    kinds = np.zeros(200, dtype=np.intp)
    with pytest.raises(Refused, match="count for 2 conversations: it takes 20"):
        estimate(np.ones(200), np.ones(200), np.ones(200, dtype=bool), codes(mostly_one), kinds, A_RATE)


def test_the_interval_holds_the_truth_with_few_conversations_that_fail_as_a_whole():
    """What hasn't been seen yet can be a whole conversation: one made-up task in its place held in 88 of 100."""
    r, held, kinds, talks = np.random.default_rng(19), 0, np.zeros(1000, dtype=np.intp), np.arange(1000) // 40
    for _ in range(500):
        together = r.random(1000) < 0.55  # a correlation of 0.3
        good = (np.where(together, r.random(25)[talks], r.random(1000)) < 0.95).astype(float)
        judge = np.where(r.random(1000) < 0.1, 1 - good, good)
        drawn = np.zeros(1000, dtype=bool)
        drawn[r.choice(1000, 200, replace=False)] = True
        e = estimate(good, judge, drawn, talks, kinds, A_RATE).of
        held += e.low <= 0.95 <= e.high
    assert held >= 475


def test_the_interval_holds_the_truth_with_few_labels_and_rare_failures():
    r, held = np.random.default_rng(13), 0
    kinds = np.zeros(1000, dtype=np.intp)
    for _ in range(1000):
        good = (r.random(1000) < 0.97).astype(float)
        judge = np.where(r.random(1000) < 0.1, 1 - good, good)
        drawn = np.zeros(1000, dtype=bool)
        drawn[:50] = True
        e = estimate(good, judge, drawn, np.arange(1000), kinds, A_RATE).of
        held += e.low <= 0.97 <= e.high
    assert held >= 930


def test_it_is_the_estimate_of_the_papers():
    r = np.random.default_rng(14)
    y = (r.random(1000) < 0.7).astype(float)
    f = np.where(r.random(1000) < 0.2, 1 - y, y)
    drawn = np.zeros(1000, dtype=bool)
    drawn[r.choice(1000, 200, replace=False)] = True
    kinds = np.zeros(1000, dtype=np.intp)
    n, left = 200, 800
    trust = np.cov(y[drawn], f[drawn], ddof=0)[0, 1] / f.var() / (1 + n / left)
    found = estimate(y, f, drawn, np.arange(1000), kinds, A_RATE)
    assert found.trust == pytest.approx(trust)
    assert found.of.mean == pytest.approx(y[drawn].mean() + trust * (f[~drawn].mean() - f[drawn].mean()))
    ppi = estimate(y, f, drawn, np.arange(1000), kinds, A_RATE, 1.0).of
    assert ppi.mean == pytest.approx(f[~drawn].mean() - (f[drawn] - y[drawn]).mean())


def test_the_decision_rule_takes_the_corrected_difference():
    d, truth, judge = two_models(np.random.default_rng(15), labels=900)
    found = difference(d, said(d, truth), judge, WORTH)
    m = Measured([1.0], [1.0], [True], 0.1, 0.9, student_red_team=[True], teacher_red_team=[True])
    assert found.best.low > -0.03
    better = Measured(**{f: getattr(m, f) for f in m.__slots__} | {"corrected": found.as_difference()})
    out = decide(better)
    assert (out.answer, out.quality.low, out.quality.n) == ("promote", found.best.low, 1000)


def test_how_many_labels_a_margin_takes():
    d, truth, judge = two_models(np.random.default_rng(16))
    found = difference(d, said(d, truth), judge, WORTH)
    wanted = found.labels_for(0.03)
    assert wanted is not None and 200 < wanted < 900
    assert found.labels_for(0.10) < 200
    few, truth, judge = two_models(np.random.default_rng(16), tasks=300, labels=100)
    short = difference(few, said(few, truth), judge, WORTH)
    assert short.labels_for(0.005) is None
    asked = [short.labels_for(margin / 1000) for margin in range(5, 200, 5)]
    assert all(n is None or n <= 300 for n in asked) and asked[-1]  # never more than there are


def test_the_number_of_labels_it_asks_for_shows_the_margin_in_about_4_of_5_tries():
    """An interval on few labels is wider than their number alone says: by the plain formula it was 1 try in 4."""
    r, shown, kinds = np.random.default_rng(20), 0, np.zeros(1000, dtype=np.intp)

    def found(labels):
        luck, drawn = r.random(1000), np.zeros(1000, dtype=bool)
        differ = np.where(luck < 0.025, -1.0, np.where(luck < 0.05, 1.0, 0.0))  # two equal models
        drawn[:labels] = True
        judge = np.where(r.random(1000) < 0.9, differ, 0.0)
        return estimate(differ, judge, drawn, np.arange(1000), kinds, A_DIFFERENCE)

    for _ in range(300):
        shown += found(found(200).spread.labels_for(0.05, 1000)).of.low > -0.05
    assert 0.72 < shown / 300 < 0.95


def test_one_answer_or_two_is_never_mixed_up():
    d, truth, judge = one_model(np.random.default_rng(17))
    with pytest.raises(Refused, match="2 answers"):
        difference(d, said(d, truth), judge, WORTH)


def test_students_t():
    for freedom, right in ((5, 2.5706), (10, 2.2281), (30, 2.0423), (199, 1.9720)):
        assert _t(freedom) == pytest.approx(right, abs=0.01)
    assert A_DIFFERENCE[0][0] == -A_DIFFERENCE[1][0]
