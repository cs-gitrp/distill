import json

import pytest
from distill_core.store import LATER
from distill_evals.board import DAY, board, conversations_needed

PRICES = {"big": (1.0, 2.0)}


def call(n, task="rewrite", at=None, **changes):
    row = {
        "id": f"r{n}", "run": f"run{n}", "task": task, "at": n * DAY / 10 if at is None else at, "model": "big",
        "input_tokens": 1000, "output_tokens": 100, "total_ms": 500.0, "person": f"p{n % 7}",
        "conversation": f"c{n}", "text_code": f"t{n}", "request": None, "no_text": None,
    }  # fmt: skip
    return row | changes


def job(made, name="rewrite"):
    return next(j for j in made["jobs"] if j["name"] == name)


def test_nothing_recorded_is_an_empty_board():
    assert board([], PRICES, 0.4) == {"jobs": [], "calls": 0, "seen_for_s": 0.0, "without_a_job": 0}


def test_the_biggest_bill_comes_first_and_shares_add_up():
    calls = [call(n) for n in range(30)] + [call(n + 30, "answer", input_tokens=9000) for n in range(10)]
    made = board(calls, PRICES, 0.4)
    assert [j["name"] for j in made["jobs"]] == ["answer", "rewrite"]
    assert sum(j["share_of_calls"] for j in made["jobs"]) == pytest.approx(1)
    assert sum(j["share_of_the_bill"] for j in made["jobs"]) == pytest.approx(1)
    one = job(made)
    assert one["usd"] == pytest.approx(30 * 0.0012) and one["people"] == 7 and one["conversations"] == 30
    assert one["usd_a_week"] == pytest.approx(one["usd"] * 7 / 3.9)


def test_a_job_that_costs_next_to_nothing_is_cheaper_as_it_is():
    many = [call(n, at=n * DAY / 300) for n in range(3000)]
    assert job(board(many, PRICES, 0.4))["stands_in_the_way"] == ["cheaper_as_it_is"]
    assert job(board(many, {"big": (100.0, 200.0)}, 0.4))["stands_in_the_way"] == []


def test_it_says_how_many_conversations_are_missing_and_counts_each_once():
    calls = [call(n, conversation=f"c{n // 4}") for n in range(40)]
    one = job(board(calls, PRICES, 0.4))
    assert conversations_needed() == 1744
    assert one["more_conversations"] == 1734 and "too_few" in one["stands_in_the_way"]


@pytest.mark.parametrize(
    ("changes", "machine"),
    [({"input_tokens": None}, 0.4), ({"model": "unlisted"}, 0.4), ({}, None), ({"at": 100.0}, 0.4)],
    ids=["no tokens", "no price", "no machine", "less than a day"],
)
def test_money_that_cant_be_known_is_said_to_be_unknown(changes, machine):
    calls = [call(n, **changes) for n in range(20)]
    made = board([call(99, "other", at=0.0 if "at" in changes else None), *calls], PRICES, machine)
    one = job(made)
    assert "cost_unknown" in one["stands_in_the_way"] and "cheaper_as_it_is" not in one["stands_in_the_way"]
    if "input_tokens" in changes:
        assert one["usd"] is None and job(made, "other")["share_of_the_bill"] is None


def test_the_same_request_again_and_again_asks_for_a_cache_first():
    calls = [call(n, text_code=f"t{n % 5}") for n in range(20)]
    one = job(board(calls, PRICES, 0.4))
    assert one["repeats"] == 0.75 and "repeats" in one["stands_in_the_way"]


@pytest.mark.parametrize(
    ("last", "reason"), [("counts only", "no_text"), (LATER, "text_waits")], ids=["never", "not scrubbed yet"]
)
def test_counts_alone_teach_nothing(last, reason):
    calls = [call(n, text_code=None, no_text="counts only") for n in range(20)]
    one = job(board([*calls, call(20, text_code=None, no_text=last)], PRICES, 0.4))
    assert one["with_text"] == 0 and one["repeats"] is None
    assert [r for r in one["stands_in_the_way"] if "text" in r] == [reason]


def test_calls_the_app_gave_no_name_are_sorted_by_their_wording():
    def said(kind, n):
        words = {
            "sum": "Write a short summary of the following letter for a busy reader in plain words",
            "tone": "Decide whether the message below is friendly or angry and answer with one word only",
        }[kind]
        return json.dumps({"messages": [{"role": "user", "content": f"{words}\nletter {n} about thing {n * 37}"}]})

    calls = [call(n, None, request=said("sum" if n % 2 else "tone", n)) for n in range(20)]
    calls += [call(50, None, request=json.dumps({"messages": [{"role": "user", "content": "hi there"}]})), call(51)]
    made = board(calls, PRICES, 0.4)
    assert sorted((j["name"], j["named_by_the_app"], j["calls"]) for j in made["jobs"]) == [
        ("1", False, 10), ("2", False, 10), ("rewrite", True, 1),
    ]  # fmt: skip
    assert made["without_a_job"] == 1
