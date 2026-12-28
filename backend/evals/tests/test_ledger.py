import dataclasses
import json
from datetime import UTC, datetime, timedelta

import pytest
from distill_evals.ledger import Entry, Refused, append, continues, problems, read

NOW = datetime(2026, 12, 24, 12, tzinfo=UTC)
PLAN = {
    "experiment": "SFT on the rewrite slice",
    "hypothesis": "a 2B model is as good",
    "data": "sha256:aa",
    "eval": "sha256:bb",
    "bar": "evals/bars/x.json#L4",
    "decision_rule": "non-inferiority",
}
RESULT = {"of": 1, "outcome": "missed", "metrics": {"recall": 0.8}, "evidence": "results/x.json"}


@pytest.fixture
def book(tmp_path):
    path = tmp_path / "ledger.jsonl"
    append(path, "preregister", PLAN, NOW)
    append(path, "result", RESULT, NOW + timedelta(hours=1))
    append(path, "lesson", {"lesson": "Räder, हिन्दी and ₹ survive"}, NOW + timedelta(hours=2))
    return path


def test_an_untouched_ledger_holds(book):
    assert problems(read(book)) == [] and [e.seq for e in read(book)] == [1, 2, 3]


@pytest.mark.parametrize("line", [0, 1, 2])
def test_changing_any_entry_shows(book, line):
    rows = book.read_text(encoding="utf-8").splitlines()
    row = json.loads(rows[line])
    row["body"]["note"] = "a little better"
    rows[line] = json.dumps(row, ensure_ascii=False)
    book.write_text("\n".join(rows) + "\n", encoding="utf-8")
    assert any("was changed" in p for p in problems(read(book)))


@pytest.mark.parametrize("line", ['{"seq": 1, "seq": 1}', "[]", "not json", '{"seq":1}'])
def test_a_line_that_is_no_entry_is_refused(book, line):
    book.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(Refused, match="line 1"):
        read(book)


def test_a_line_that_says_two_things_is_refused(book):
    text = book.read_text(encoding="utf-8")
    twice = text.replace('"outcome": "missed"', '"outcome": "passed", "outcome": "missed"')
    book.write_text(twice, encoding="utf-8")
    with pytest.raises(Refused, match="line 2"):
        read(book)


def test_removing_or_swapping_entries_shows(book):
    a, b, c = read(book)
    assert problems([a, c]) and problems([b, a, c]) and problems([b, c])


def test_a_result_needs_its_plan_and_comes_once(book):
    with pytest.raises(Refused, match="a second result"):
        append(book, "result", RESULT | {"outcome": "passed"}, NOW + timedelta(hours=3))
    with pytest.raises(Refused, match="announced nothing"):
        append(book, "result", RESULT | {"of": 3}, NOW + timedelta(hours=3))
    assert len(read(book)) == 3


@pytest.mark.parametrize(
    ("kind", "body", "why"),
    [
        ("preregister", {k: v for k, v in PLAN.items() if k != "bar"}, "without bar"),
        ("result", RESULT | {"outcome": "great"}, "unknown outcome"),
        ("guess", {"x": 1}, "unknown kind"),
    ],
)
def test_incomplete_entries_are_refused(book, kind, body, why):
    with pytest.raises(Refused, match=why):
        append(book, kind, body, NOW + timedelta(hours=3))


def test_time_stands_still_in_the_book_until_a_clock_that_was_put_right_has_caught_up(book):
    last = read(book)[-1].at
    assert append(book, "lesson", {"lesson": "x"}, NOW - timedelta(days=1)).at == last
    assert problems(read(book)) == []


def test_a_rewritten_chain_is_valid_alone_but_does_not_continue_the_published_one(book):
    old = read(book)
    new = [Entry.after(None, "preregister", PLAN | {"bar": "an easier one"}, old[0].at)]
    for e in old[1:]:
        new.append(Entry.after(new[-1], e.kind, e.body, e.at))
    assert problems(new) == [] and not continues(old, new)
    assert continues(old, [*old, Entry.after(old[-1], "lesson", {"lesson": "y"}, old[-1].at)])
    assert not continues(old, old[:2]) and not continues(old, [dataclasses.replace(old[0], at="x"), *old[1:]])
