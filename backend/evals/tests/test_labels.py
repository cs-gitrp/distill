import json

import pytest
from distill_evals.labels import (
    CANT_TELL,
    Draw,
    LabelBook,
    Refused,
    Task,
    Used,
    draw,
    next_item,
    pairs,
    read_draw,
    standing,
    written,
)

Q = "right@1-abc"
YES_NO = ("yes", "no")
TASKS = [Task((f"r{n}",), f"talk{n // 3}") for n in range(300)]


@pytest.fixture
def book(tmp_path):
    ticks = iter(range(10_000))
    return LabelBook(tmp_path / "labels.jsonl", clock=lambda: float(next(ticks)))


def test_a_draw_is_random_and_can_be_drawn_again_from_the_list_in_any_order():
    a = draw(TASKS, Q, 60, seed=4)
    assert a.drawn == draw(reversed(TASKS), Q, 60, seed=4).drawn
    assert a.drawn != draw(TASKS, Q, 60, seed=5).drawn
    assert draw(TASKS, Q, 90, seed=4).drawn[:60] == a.drawn  # more labels are the next in line, not a new choice
    often = [0] * 300
    for seed in range(400):
        for t in draw(TASKS, Q, 60, seed).drawn:
            often[int(t.answers[0][1:])] += 1
    assert min(often) > 45 and max(often) < 120  # 80 expected for each, wherever it stands in the list


def test_every_kind_gets_the_number_asked_for():
    mixed = [Task((f"r{n}",), "t", "rare" if n < 20 else "common") for n in range(300)]
    drawn = draw(mixed, Q, {"rare": 15, "common": 30}, 1).drawn
    assert sum(t.kind == "rare" for t in drawn) == 15 and len(drawn) == 45
    for number in (40, {"rare": 21, "common": 1}, {"rare": 5}):
        with pytest.raises(ValueError, match="can't draw"):
            draw(mixed, Q, number, 1)


def test_an_id_is_no_text_and_stands_for_one_answer():
    for bad in ([Task(("the refund is on its way",), "t")], [Task(("a",), "t"), Task(("a",), "u")], []):
        with pytest.raises(ValueError):
            draw(bad, Q, 1, 0)


def test_what_a_person_deleted_leaves_the_draw_and_the_next_in_line_takes_its_place(book):
    first = draw(TASKS, Q, 60, seed=4)
    lost, kept = first.drawn[0].answers[0], first.drawn[1].answers[0]
    for item in first.items:
        book.say(item, Q, "yes", "ana", YES_NO)
    book.forget({lost})
    after = first.without({lost})
    assert len(after.drawn) == 60 and set(after.drawn) > set(first.drawn[1:])
    found = standing(after, book.rows)
    assert len(found.open) == 1 and found.settled[kept] == "yes"
    assert lost not in (book._path).read_text(encoding="utf-8")


def test_the_latest_word_of_a_person_counts_and_survives_a_restart(book):
    d = draw(TASKS, Q, 2, 0)
    a, b = d.items
    book.say(a, Q, "no", "ana", YES_NO)
    book.say(a, Q, "yes", "ana", YES_NO)
    book.say(b, Q, CANT_TELL, "ana", YES_NO)
    book.say(b, "another@2-def", "yes", "ana", YES_NO)  # an answer to another question
    again = LabelBook(book._path)
    assert again.rows == book.rows
    found = standing(d, again.rows)
    assert (found.settled, found.cant_tell, found.open) == ({a: "yes"}, (b,), ())


def test_a_line_cut_off_by_a_crash_is_dropped_and_the_next_one_is_whole(book):
    book.say("r1", Q, "yes", "ana", YES_NO)
    with book._path.open("a", encoding="utf-8") as f:
        f.write('{"item": "r2", "quest')
    again = LabelBook(book._path)
    again.say("r3", Q, "no", "ana", YES_NO)
    assert [r.item for r in LabelBook(book._path).rows] == ["r1", "r3"]


def test_only_the_rubrics_labels_and_only_codes(book):
    for item, label, by in (("r1", "maybe", "ana"), ("he said yes", "yes", "ana"), ("r1", "yes", "Ana Ray")):
        with pytest.raises(Refused):
            book.say(item, Q, label, by, YES_NO)
    assert book.rows == [] and not book._path.exists()


def test_a_label_made_after_seeing_the_verdict_does_not_count(book):
    d = draw(TASKS, Q, 2, 0)
    a, b = d.items
    book.say(a, Q, "no", "ana", YES_NO)
    book.show(a, Q, "verdict", "ana")
    book.say(a, Q, "yes", "ana", YES_NO)  # now that the judge has said so
    book.show(b, Q, "verdict", "ana")
    book.say(b, Q, "yes", "ana", YES_NO)
    found = standing(d, book.rows)
    assert (found.settled, found.open, found.too_late) == ({a: "no"}, (b,), 2)
    book.say(b, Q, "no", "ben", YES_NO)  # somebody who hasn't seen it still can
    assert standing(d, book.rows).settled[b] == "no"


def test_the_queue_asks_in_the_order_drawn_and_never_the_same_person_twice(book):
    d = draw(TASKS, Q, 3, 0, twice=1)
    a, b, c = d.items
    asked = []
    while item := next_item(d, book.rows, "ana"):
        asked.append(item)
        book.say(item, Q, "yes" if item != b else CANT_TELL, "ana", YES_NO)
    assert asked == [a, b, c]
    assert next_item(d, book.rows, "ben") == a  # the first one is for two people
    book.say(a, Q, "no", "ben", YES_NO)
    assert next_item(d, book.rows, "ben") is None
    assert standing(d, book.rows).apart == (a,)
    assert next_item(d, book.rows, "cem") == a  # a third one decides
    book.say(a, Q, "no", "cem", YES_NO)
    assert standing(d, book.rows).settled == {a: "no", c: "yes"}


def test_who_has_seen_the_verdict_is_asked_something_else_and_the_item_waits_for_somebody_else(book):
    d = draw(TASKS, Q, 3, 0)
    a, b, c = d.items
    book.show(a, Q, "verdict", "ana")
    asked = []
    while item := next_item(d, book.rows, "ana"):
        asked.append(item)
        book.say(item, Q, "yes", "ana", YES_NO)
    assert asked == [b, c]
    found = standing(d, book.rows)
    assert (found.open, found.too_late) == ((a,), 0)
    assert next_item(d, book.rows, "ben") == a
    reworded = draw(TASKS, "right@2-abd", 3, 0)  # what ana saw is no secret again
    assert next_item(reworded, book.rows, "ana") == b


def test_a_draw_with_two_labels_each_is_not_done_with_one(book):
    d = draw(TASKS, Q, 3, 0, twice=2)
    a, b, _ = d.items
    for item in d.items:
        book.say(item, Q, "yes", "ana", YES_NO)
    assert standing(d, book.rows).open == (a, b) and next_item(d, book.rows, "ana") is None
    book.show(a, Q, "label", "ben")  # then what ben says is no second opinion
    assert next_item(d, book.rows, "ben") == b
    book.say(a, Q, "yes", "ben", YES_NO)
    book.say(b, Q, "yes", "ben", YES_NO)
    assert standing(d, book.rows).open == (a,)
    book.say(a, Q, "yes", "cem", YES_NO)
    assert standing(d, book.rows).open == () and [i for i, _, _ in pairs(d, book.rows)] == [a, b]


def test_what_labels_were_used_for_is_kept_with_them_and_goes_with_them(book):
    d = draw(TASKS, Q, 3, 0)
    a, b, _ = d.items
    book.say(a, Q, "yes", "ana", YES_NO)
    book.use([a, b], Q, "compared", "sha256:1f")
    book.use([a], Q, "quoted", "sha256:1f")
    again = LabelBook(book._path)
    assert again.rows == book.rows and again.rows[-1] == Used(a, Q, "quoted", "sha256:1f", again.rows[-1].at)
    found = standing(d, again.rows)
    assert (found.compared, found.quoted, found.settled) == (2, 1, {a: "yes"})
    again.forget({a})
    assert standing(d, again.rows).compared == 1 and a not in book._path.read_text(encoding="utf-8")
    with pytest.raises(Refused):
        book.use([a], Q, "compared", "the lenient one")


def test_two_people_who_talked_it_over_agree_only_from_then_on(book):
    d = draw(TASKS, Q, 1, 0, twice=1)
    (a,) = d.items
    book.say(a, Q, "yes", "ana", YES_NO)
    book.say(a, Q, "no", "ben", YES_NO)
    book.show(a, Q, "label", "ben")
    book.say(a, Q, "yes", "ben", YES_NO)
    assert standing(d, book.rows).settled == {a: "yes"}
    assert pairs(d, book.rows) == [(a, "yes", "no")]


def test_both_answers_of_a_task_are_asked_in_a_random_order():
    d = draw([Task((f"s{n}", f"t{n}"), f"c{n}") for n in range(200)], Q, 200, 0)
    first = [d.items[2 * n][0] for n in range(200)]
    assert len(d.items) == 400 and 70 < first.count("s") < 130


def test_a_draw_reads_back_and_a_changed_list_does_not():
    d = draw(TASKS, Q, 20, 3, twice=5)
    body = json.loads(json.dumps(written(d)))
    assert read_draw(body) == d
    body["listed"].pop()
    with pytest.raises(Refused):
        read_draw(body)


def test_the_list_the_seed_and_the_number_make_the_draw_another_one():
    d = draw(TASKS, Q, 20, 3)
    others = [draw(TASKS[1:], Q, 20, 3), draw(TASKS, Q, 21, 3), draw(TASKS, Q, 20, 4), draw(TASKS, "x", 20, 3)]
    others.append(draw(TASKS, Q, 20, 3, twice=5))  # so nobody drops the second labels on the way
    assert d.frame not in {o.frame for o in others}
    assert isinstance(d, Draw)
