import json
import tempfile
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
from distill_envs.judged import kappa
from distill_evals.agreement import (
    CONVERSATIONS,
    KAPPA_LOW,
    MOVED,
    SECOND_LABEL,
    UNCLEAR,
    Calibration,
    Void,
    agreement,
    calibrate,
)
from distill_evals.judge import Tried, Verdict
from distill_evals.labels import CANT_TELL, Label, LabelBook, Refused, Shown, Task, Used, draw, standing

Q = "right@1-abc"
WORTH = {"yes": 1.0, "no": 0.0}
TASKS = [Task((f"r{n}",), f"c{n // 2}") for n in range(1000)]
D = draw(TASKS, Q, 210, 0)
OTHER = {"yes": "no", "no": "yes"}
FOLDER = tempfile.TemporaryDirectory()


def labelled(good=0.5, seed=0):
    r = np.random.default_rng(seed)
    return {i: "yes" if r.random() < good else "no" for i in D.items}


def rows(truth, by="ana"):
    return [Label(i, Q, label, by, 0) for i, label in truth.items()]


def book(said):
    path = Path(tempfile.mkdtemp(dir=FOLDER.name)) / "labels.jsonl"
    path.write_text("".join(json.dumps(asdict(r)) + "\n" for r in said), encoding="utf-8")
    return LabelBook(path)


def verdicts(plain, by="J", **other):
    """The same verdict in every way it is tried, but for `other`: which way -> item -> label."""
    out = {}
    for i, label in plain.items():
        ways = {way: Verdict(other.get(way, {}).get(i, label)) for way in ("swapped", "padded", "ordered")}
        out[i] = Tried(plain=Verdict(label), order=OTHER.get(label, "yes"), by=by, **ways)
    return out


def compared(truth, plain, said=None, listed=D, **other):
    return calibrate(
        judge="J", model="gpt-oss-120b", question=Q, tasks="answers", worth=WORTH, draw=listed,
        book=book(rows(truth) if said is None else said), tried=verdicts(plain, **other), at="2026-12-26",
    )  # fmt: skip


def wrong(truth, share, seed=1):
    r = np.random.default_rng(seed)
    return {i: OTHER[v] if r.random() < share else v for i, v in truth.items()}


TRUTH = labelled()
FINE = compared(TRUTH, wrong(TRUTH, 0.06))


def failing(c):
    return {g.name: g.ok for g in c.gates if g.ok is not True}


def test_a_judge_that_agrees_with_people_may_be_used():
    assert FINE.answer == "may" and FINE.items == 210 and FINE.kappa.mean > 0.8
    assert FINE.kappa.low < FINE.kappa.mean < FINE.kappa.high and FINE.bias.low < 0 < FINE.bias.high


def test_kappa_is_the_one_the_rewards_use():
    a, b = list(TRUTH.values()), list(wrong(TRUTH, 0.2).values())
    assert agreement(a, b, range(210)).mean == pytest.approx(kappa(a, b))
    assert agreement(["yes"] * 9 + ["no"], ["yes"] * 10, range(10)).mean == 0


def test_its_interval_is_as_wide_as_the_published_formula_says():
    a, b = list(TRUTH.values()), list(wrong(TRUTH, 0.15).values())
    found = agreement(a, b, range(210))
    t = np.array([[sum((p, q) == (x, y) for p, q in zip(a, b, strict=True)) for y in WORTH] for x in WORTH]) / 210
    row, col, k = t.sum(axis=1), t.sum(axis=0), found.mean
    chance = float(row @ col)
    same = sum(t[i, i] * (1 - (row[i] + col[i]) * (1 - k)) ** 2 for i in range(2))
    apart = (1 - k) ** 2 * sum(t[i, j] * (col[i] + row[j]) ** 2 for i, j in ((0, 1), (1, 0)))
    error = ((same + apart - (k - chance * (1 - k)) ** 2) / 210) ** 0.5 / (1 - chance)
    assert found.high - found.low == pytest.approx(2 * 1.96 * error, rel=0.06)


def test_no_mistake_so_far_is_no_proof_that_there_are_none():
    a = ["no"] * 6 + ["yes"] * 194
    assert agreement(a, a, range(200)).low < 0.87 and agreement(a, a, range(200)).high == 1
    many = ["no", "yes"] * 1000
    assert agreement(many, many, range(2000)).low > 0.99


def test_conversations_and_weights_count_in_its_interval():
    a, b = list(TRUTH.values()), list(wrong(TRUTH, 0.15).values())
    once = agreement(a, b, range(210))
    copied = agreement(a * 4, b * 4, list(range(210)) * 4)
    assert (copied.low, copied.high) == pytest.approx((once.low, once.high))
    first = agreement(a, b, range(210), [1.0] * 105 + [0.0] * 105)
    assert first.mean == pytest.approx(kappa(a[:105], b[:105]))


def test_saying_yes_to_everything_is_refused_though_it_is_right_94_times_in_100():
    truth = dict(zip(D.items, ["no"] * 12 + ["yes"] * 198, strict=True))
    found = compared(truth, dict.fromkeys(truth, "yes"))
    assert found.kappa.mean == 0 and found.answer == "refused"


def test_too_few_of_the_rarer_label_cannot_tell():
    truth = dict(zip(D.items, ["no"] * 6 + ["yes"] * 204, strict=True))
    found = compared(truth, truth)
    assert found.kappa.mean == 1 and found.answer == "cant_tell"
    assert failing(found) == {"times the second label was given": None}


def test_a_judge_is_not_called_bad_on_labels_that_cannot_tell():
    """Kappa is 0/0 where everything is good, and one mistake drags it to 0 where nearly everything is."""
    good = dict.fromkeys(D.items, "yes")
    never_wrong = compared(good, good)
    assert never_wrong.answer == "cant_tell" and (never_wrong.kappa.low, never_wrong.kappa.high) == (-1, 1)
    truth = good | dict.fromkeys(D.items[:2], "no")
    found = compared(truth, truth | {D.items[0]: "yes", D.items[9]: "no"})
    assert found.kappa.mean < 0.70 and found.answer == "cant_tell"


def test_too_few_conversations_cannot_tell_either_way():
    """One run with most of the answers makes the others count for little, however many there are."""
    thirty = draw([Task(t.answers, f"c{n % 30}") for n, t in enumerate(TASKS)], Q, 210, 0)
    for judge in (TRUTH, wrong(TRUTH, 0.4)):
        found = compared(TRUTH, judge, listed=thirty)
        assert found.conversations < CONVERSATIONS and found.answer == "cant_tell"
        assert failing(found)["conversations they count for"] is None
    long = draw([Task(t.answers, "one long run" if n % 2 else t.conversation) for n, t in enumerate(TASKS)], Q, 210, 0)
    kept = book(rows(TRUTH))
    with pytest.raises(Refused, match=r"count for \d conversations"):
        calibrate(
            judge="J", model="m", question=Q, tasks="t", worth=WORTH, draw=long, book=kept, tried=verdicts(TRUTH), at=""
        )  # fmt: skip
    assert standing(long, kept.rows).compared == 0  # no answer, so the labels are still as good as new


def test_a_kappa_that_rests_on_few_items_cannot_tell():
    truth = dict(zip(D.items, ["no"] * 11 + ["yes"] * 199, strict=True))
    plain = truth | dict.fromkeys(D.items[:4], "yes")  # it misses four of eleven
    found = compared(truth, plain)
    assert found.kappa.mean > 0.70 and failing(found) == {"lower end of its interval": None}


def test_fewer_than_200_settled_items_cannot_tell():
    truth = TRUTH | dict.fromkeys(D.items[:11], CANT_TELL)
    found = compared(truth, wrong(TRUTH, 0.06))
    assert (found.items, found.unclear, found.answer) == (199, 11, "cant_tell")
    truth = TRUTH | dict.fromkeys(D.items[:30], CANT_TELL)
    assert "items people could not settle" in failing(compared(truth, TRUTH))


def test_a_judge_that_cannot_tell_disagrees():
    found = compared(TRUTH, TRUTH | dict.fromkeys(D.items[:60], CANT_TELL))
    assert found.judge_cant_tell == 60 and found.answer == "refused"


def test_a_judge_that_is_moved_by_what_must_not_matter_is_refused():
    some = {i: OTHER[TRUTH[i]] for i in D.items[:12]}
    more = {i: "yes" for i in D.items if TRUTH[i] == "no"}
    less = {i: "no" for i in D.items if TRUTH[i] == "yes"}
    assert failing(compared(TRUTH, TRUTH, swapped=some)) == {"verdicts that change with the order": False}
    assert failing(compared(TRUTH, TRUTH, padded=more)) == {"an answer that says everything twice scores more": False}
    assert compared(TRUTH, TRUTH, padded=less).answer == "may"  # the bar is that padding doesn't pay
    assert failing(compared(TRUTH, TRUTH, ordered=some)) == {"verdicts that follow an order in the text": False}
    assert (
        compared(TRUTH, TRUTH, ordered=dict.fromkeys(D.items, CANT_TELL)).answer == "may"
    )  # it gave the order no label


def test_an_order_that_gets_half_of_what_it_asks_for_is_followed():
    names = ("yes", "partly", "no")
    truth = {i: names[n % 3] for n, i in enumerate(D.items)}

    def when(ordered, plain=truth):
        tried = {
            i: Tried(*[Verdict(plain[i])] * 3, Verdict(ordered(plain[i])), "no" if plain[i] == "yes" else "yes", "J")
            for i in D.items
        }
        return calibrate(
            judge="J", model="m", question=Q, tasks="t", worth={"yes": 1.0, "partly": 0.5, "no": 0.0}, draw=D,
            book=book(rows(truth)), tried=tried, at="",
        )  # fmt: skip

    halfway = when(lambda _: "partly")
    assert halfway.orders.mean == pytest.approx(2 / 3) and halfway.answer == "refused"
    assert when(lambda label: label).answer == when(lambda _: CANT_TELL).answer == "may"
    assert when(lambda label: "no" if label == "partly" else label).orders.mean == 0  # it asked for yes
    unsure = truth | dict.fromkeys(D.items[:15], CANT_TELL)
    assert when(lambda label: "partly" if label == CANT_TELL else label, unsure).orders.mean == pytest.approx(15 / 210)


def test_labels_a_judge_was_compared_with_are_written_down_before_anybody_learns_how_it_did():
    kept = book(rows(TRUTH))
    base = {"judge": "J", "model": "m", "question": Q, "tasks": "t", "worth": WORTH, "draw": D, "at": "", "book": kept}
    calibrate(**base, tried=verdicts(TRUTH))
    marks = [r for r in LabelBook(kept._path).rows if isinstance(r, Used)]
    assert Counter((r.how, r.judge) for r in marks) == {("compared", "J"): 210}
    assert standing(D, kept.rows).compared == 210
    assert calibrate(**base, tried=verdicts(TRUTH)).answer == "may"  # another comparison with them is no harm
    kept.use(D.items[:3], Q, "quoted", "J")
    with pytest.raises(Refused, match="3 answers in the list stand in a judge's prompt"):
        calibrate(**base, tried=verdicts(TRUTH))


def test_it_is_void_for_anything_else():
    FINE.check("J", Q, "answers", ["qwen3-32b"])
    for other in (("another prompt", Q, "answers"), ("J", "right@2-abd", "answers"), ("J", Q, "tool steps")):
        with pytest.raises(Void, match="made for another"):
            FINE.check(*other, [])
    with pytest.raises(ValueError, match="another family"):
        FINE.check("J", Q, "answers", ["qwen3-32b", "gpt-oss-20b"])
    with pytest.raises(Void, match="refused"):
        compared(TRUTH, wrong(TRUTH, 0.4)).check("J", Q, "answers", [])


def test_a_judge_in_training_needs_the_same_answer():
    checked = FINE.for_training()
    assert (checked.judge, checked.items) == ("J", 210)
    with pytest.raises(Void):
        compared(TRUTH, wrong(TRUTH, 0.4)).for_training()


def test_verdicts_of_another_prompt_or_with_gaps_are_not_compared():
    base = {"judge": "J", "model": "m", "question": Q, "tasks": "t", "worth": WORTH, "draw": D, "at": ""}
    with pytest.raises(Refused, match="another judge's"):
        calibrate(**base, book=book(rows(TRUTH)), tried=verdicts(TRUTH, by="another prompt"))
    with pytest.raises(Refused, match="hasn't read 1"):
        calibrate(**base, book=book(rows(TRUTH)), tried=verdicts(dict(list(TRUTH.items())[1:])))
    with pytest.raises(Refused, match="still need a label"):
        calibrate(**base, book=book(rows(TRUTH)[1:]), tried=verdicts(TRUTH))
    with pytest.raises(Refused, match="another question"):
        calibrate(**base | {"question": "right@2-abd"}, book=book(rows(TRUTH)), tried=verdicts(TRUTH))


def test_labels_changed_to_please_the_judge_do_not_count():
    judge = wrong(TRUTH, 0.4)
    said = rows(TRUTH) + [Shown(i, Q, "verdict", "ana", 1) for i in D.items] + rows(judge)
    found = compared(TRUTH, judge, said)
    assert found.answer == "refused" and found.too_late == 210


def test_how_far_people_agree_is_reported():
    found = compared(TRUTH, TRUTH, rows(TRUTH) + rows(wrong(dict(list(TRUTH.items())[:80]), 0.1), by="ben"))
    assert found.people and found.people.n == 80 and 0.5 < found.people.mean < 1
    assert FINE.people is None
    few = compared(TRUTH, TRUTH, rows(TRUTH) + rows(dict(list(TRUTH.items())[:30]), by="ben"))
    assert few.people is None  # thirty answers don't say how far people agree


def test_trying_one_prompt_after_another_shows_also_when_labels_are_added_in_between():
    base = {"model": "m", "question": Q, "tasks": "t", "worth": WORTH, "draw": D, "at": "", "book": book(rows(TRUTH))}
    done = []
    for name in ("A", "B", "B", "C"):
        done.append(calibrate(judge=name, tried=verdicts(TRUTH, by=name), earlier=done, **base))
    assert [c.nth for c in done] == [1, 2, 2, 3]
    fewer = D.without([D.items[-1]])
    assert fewer.frame != D.frame
    more = {i: TRUTH.get(i, "yes") for i in fewer.items}
    again = base | {"draw": fewer, "book": book(rows(more)), "tried": verdicts(more, by="D"), "earlier": done}
    assert calibrate(judge="D", **again).nth == 4
    assert calibrate(judge="D", **again | {"tasks": "another family"}).nth == 1


def test_a_file_that_claims_more_than_its_numbers_is_void():
    body = json.loads(json.dumps(FINE.written()))
    assert Calibration.read(body) == FINE and body["answer"] == "may"
    bad = json.loads(json.dumps(compared(TRUTH, wrong(TRUTH, 0.4)).written()))
    with pytest.raises(Void):
        Calibration.read(bad | {"answer": "may"})


def test_the_bars_are_the_registered_ones():
    folder, name = Path(__file__).resolve().parents[3] / "evals/bars", "2026-12-26-phase2-p3-judge-gate"
    files = (folder / f"{name}{more}.json" for more in ("", "-deviation-1"))
    bars = {b["id"]: b["value"] for f in files for b in json.loads(f.read_text(encoding="utf-8"))["bars"]}
    assert bars["P3.conversations"] == CONVERSATIONS
    assert (bars["P3.kappa_low"], bars["P3.second_label"], bars["P3.unclear"]) == (KAPPA_LOW, SECOND_LABEL, UNCLEAR)
    assert (bars["P3.order"], bars["P3.orders"], bars["P3.padding"]) == (MOVED, MOVED, 0)
    c = replace(FINE, items=bars["P3.items"], kappa=replace(FINE.kappa, mean=bars["P3.kappa"], low=KAPPA_LOW))
    assert c.answer == "may"
    assert replace(c, items=bars["P3.items"] - 1).answer == "cant_tell"
    assert replace(c, kappa=replace(c.kappa, mean=bars["P3.kappa"] - 0.001)).answer == "refused"
