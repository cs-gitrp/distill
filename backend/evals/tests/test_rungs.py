"""All prices, companies and scores here are made up, but for the test of the two lists we keep."""

import json
from pathlib import Path

import pytest
from distill_evals.decide import Rule
from distill_evals.exam import Closed, plan_for
from distill_evals.ledger import append, read
from distill_evals.rungs import best, existing, on_development, outcome, plan_of, rates, sees_opinions, standing

CONFIG = Path(__file__).resolve().parents[3] / "config"
TOKENS = {"in": 500, "out": 150, "thinking": 100}
NOW = ("big", "Ours")


def price(model, provider, in_, out, via=None):
    return {"model": model, "provider": provider, "in": in_, "out": out} | ({"via": via} if via else {})


def term(company, use, models=("*",)):
    return {"company": company, "models": list(models), "use": use}


def look(offers, terms, sends=("Ours",), allows=()):
    prices = {"models": [price("big", "Ours", 1.0, 2.0)], "offers": offers}
    companies = {"apps": {"app": {"sends_questions_to": list(sends), "allows": list(allows)}}, "terms": terms}
    return existing(prices, companies, "app", TOKENS, NOW, 1 / 3)


def test_the_price_is_the_least_it_could_be_and_the_model_in_use_is_not_its_own_rival():
    (one,) = look([price("small", "Ours", 0.2, 1.0)], [term("Ours", "yes")])
    assert one.cost == pytest.approx((500 * 0.2 + 50 * 1.0) / (500 * 1.0 + 150 * 2.0), abs=1e-4)
    assert one.in_the_way == ()
    (dear,) = look([price("small", "Ours", 0.5, 1.0)], [term("Ours", "yes")])
    assert dear.in_the_way == ("it costs at least 38% of today's model, and 33% is the limit",)


def test_the_same_model_at_another_company_is_another_offer():
    (one,) = look([price("big", "Theirs", 0.1, 0.1)], [term("Theirs", "yes")])
    assert (one.model, one.provider) == ("big", "Theirs")
    assert one.in_the_way == ("Theirs would see people's questions, and the owner hasn't allowed that",)


@pytest.mark.parametrize(
    ("terms", "sends", "why"),
    [
        ([term("A", "yes"), term("Shop", "yes")], ("A", "Shop"), ()),
        ([term("A", "yes"), term("Shop", "yes")], ("Shop",), ("A would see",)),  # behind a middleman somebody runs it
        ([term("A", "yes"), term("Shop", "yes")], ("A",), ("Shop would see",)),
        ([term("A", "yes")], ("A", "Shop"), ("nobody has read what Shop's",)),
        ([term("A", "yes", ["other-*"]), term("Shop", "yes")], ("A", "Shop"), ("nobody has read what A's",)),
        ([term("A", "no"), term("Shop", "ask")], ("A", "Shop"), ("A's terms don't", "Shop's terms leave something")),
        ([term("A", "ye"), term("Shop", "yes")], ("A", "Shop"), ("A's terms leave something",)),  # a slip is no yes
    ],
)
def test_whoever_sees_the_questions_has_to_be_allowed_and_nothing_is_by_default(terms, sends, why):
    (one,) = look([price("small", "A", 0.1, 0.1, via="Shop")], terms, sends)
    assert len(one.in_the_way) == len(why) and all(w in got for w, got in zip(why, one.in_the_way, strict=True))


def test_the_owners_yes_is_for_one_model_at_one_company_and_never_for_a_no():
    offer = price("small", "A", 0.1, 0.1, via="Shop")
    yes = {"model": "small", "provider": "A", "via": "Shop", "pays": True}
    ask, no = [term("A", "ask"), term("Shop", "ask")], [term("A", "no"), term("Shop", "ask")]
    assert look([offer], ask, allows=[yes])[0].in_the_way == ()
    assert look([offer], no, allows=[yes])[0].in_the_way == ("A's terms don't allow it",)
    assert "nobody has read" in look([offer], ask[:1], allows=[yes])[0].in_the_way[0]
    for other in ({"via": None}, {"provider": "B"}, {"model": "small-2"}):
        assert len(look([offer], ask, allows=[yes | other])[0].in_the_way) == 4
    assert look([offer], ask, allows=[yes | {"pays": False}])[0].in_the_way == (
        "it costs money, and the owner hasn't said yes to the bill",
    )
    dear = price("small", "A", 5, 5, via="Shop")
    assert "it costs at least" in look([dear], ask, allows=[yes])[0].in_the_way[0]


def test_the_lists_we_keep_are_whole():
    prices, companies = (
        json.loads((CONFIG / f).read_text(encoding="utf-8")) for f in ("prices.json", "companies.json")
    )
    for row in [*prices["models"], *prices["offers"]]:
        assert row["in"] > 0 and row["out"] > 0 and row["source"].startswith("https://") and row["seen"]
    for row in companies["terms"]:
        assert (
            row["use"] in ("yes", "no", "ask") and row["quote"] and row["source"].startswith("https://") and row["seen"]
        )
    for signed in companies["apps"]["documind"]["allows"]:
        assert signed["by"] and signed["at"] and signed["why"] and signed["model"] and signed["provider"]
        assert isinstance(signed["pays"], bool)
    found = existing(prices, companies, "documind", TOKENS, ("openai/gpt-oss-20b", "Groq"), 1 / 3)
    assert len(found) == len(prices["models"]) + len(prices["offers"]) - 1
    assert all(x.in_the_way for x in found if "preview" in x.model or x.model == "qwen/qwen3.8-27b")


def row(i, **who):
    """`who`: name -> (right part, place of the exact answer, said opinion)."""
    return {
        "scored": i % 10 != 0, "answerable": i % 2 == 0, "lean": "opinion" if i % 5 == 0 else "pronoun",
        "hit": {w: x[0] for w, x in who.items()}, "rank": {w: x[1] for w, x in who.items()},
        "opinion": {w: x[2] for w, x in who.items()},
    }  # fmt: skip


def test_how_often_each_thing_is_right():
    rows = [row(i, a=(i % 4 != 0, 2 if i % 4 == 0 else None, False)) for i in range(100)]
    got = rates(rows, "a", 3)
    assert got["exact"] == (0.5, 50) and got["opinion"] == (0.8, 100) and got["about"][1] == 90
    assert rates(rows, "a", 1)["exact"] == (0.0, 50)
    assert rates([row(1, a=(True, 1, False))], "a", 1)["exact"] is None


ORIGINAL = {"about": (0.9, 200), "exact": (0.7, 100), "opinion": (0.95, 250)}
FINE = {"must_pass": [True] * 36, "cost": 0.3, "time": 1.0}


def judged(mine=None, **more):
    a = FINE | more
    return on_development(ORIGINAL | (mine or {}), ORIGINAL, a["must_pass"], a["cost"], a["time"], Rule(), 0.05)


@pytest.mark.parametrize(
    ("mine", "more", "said"),
    [
        ({}, {}, "passed"),
        ({"about": (0.875, 200), "exact": (0.66, 100), "opinion": (0.91, 250)}, {}, "passed"),
        ({"about": (0.87, 200)}, {}, "missed"),  # as far behind as the margin is too far
        ({"exact": (0.6, 100)}, {}, "missed"),
        ({"opinion": (0.8, 250)}, {}, "missed"),
        ({"exact": None}, {}, "undecided"),
        ({}, {"must_pass": [True] * 35 + [False]}, "missed"),
        ({}, {"must_pass": []}, "undecided"),
        ({}, {"cost": 0.34}, "missed"),
        ({}, {"time": 1.2}, "missed"),
        ({}, {"cost": None}, "undecided"),
        ({"exact": (0.6, 100)}, {"cost": None}, "missed"),
    ],
)
def test_every_condition_counts_and_what_was_not_measured_is_no_pass(mine, more, said):
    assert outcome(judged(mine, **more)) == said


def test_exactly_as_far_behind_as_the_margin_is_too_far_however_a_computer_writes_it():
    for n in range(3, 101):  # 0.46 - 0.49 comes out as -0.02999999999999997
        about = {"about": ((n - 3) / 100, 100)}
        (gate, *_) = on_development(
            ORIGINAL | about, ORIGINAL | {"about": (n / 100, 100)}, [], None, None, Rule(), 0.05
        )
        assert gate.ok is False


def test_one_that_passes_stands_before_a_better_one_that_does_not():
    tried = {
        "words-1": judged({"exact": (0.9, 100)}, must_pass=[False]),
        "words-2": judged({"exact": (0.7, 100)}),
        "words-3": judged({"exact": (0.72, 100)}),
    }
    assert best(tried) == "words-3"
    assert best({k: tried[k] for k in ("words-1",)}) == "words-1"
    assert best({"words-1": tried["words-2"], "words-2": tried["words-2"]}) == "words-1"


def test_of_those_that_do_not_pass_the_exact_answer_decides_as_registered():
    """The bar file knows two kinds, those that pass and those that don't. What could not be measured is no merit."""
    tried = {
        "as_it_is": judged({"exact": (0.66, 100)}, cost=None),
        "words-1": judged({"exact": (0.68, 100)}, time=3.0),
    }
    assert [outcome(tried[k]) for k in tried] == ["undecided", "missed"]
    assert best(tried) == "words-1"


def test_how_often_a_question_that_asks_for_an_opinion_is_seen():
    """A model that never sees one is right on nine in ten: most questions ask for none. So it is told by itself."""
    rows = [row(i, never=(True, 1, False), always=(True, 1, True)) for i in range(50)]
    assert rates(rows, "never", 1)["opinion"][0] == 0.8
    assert sees_opinions(rows, "never") == (0.0, 10) and sees_opinions(rows, "always") == (1.0, 10)
    assert sees_opinions([r for r in rows if r["lean"] != "opinion"], "always") is None


PLAN = {k: "x" for k in ("experiment", "hypothesis", "data", "eval", "bar", "decision_rule")}
RUNG = PLAN | {"slice": "documind/rewrite", "rung": 2, "on": {"dataset": "sha256:d", "part": "dev"}}


def test_the_ledger_says_how_far_the_climb_is(tmp_path):
    book = tmp_path / "ledger.jsonl"

    def now(dataset="sha256:d"):
        return standing(read(book), "documind/rewrite", dataset)

    skipped = {"decision": "skipped", "why": "x", "rung": 1, "outcome": "skipped", "slice": "documind/rewrite"}
    append(book, "decision", skipped | {"on": {"dataset": "sha256:d"}})
    assert now() == {1: "skipped"} and now("sha256:other") == {}
    with pytest.raises(Closed, match="no open plan"):
        plan_of(read(book), "documind/rewrite", "sha256:d", 2)
    entry = append(book, "preregister", RUNG)
    assert now() == {1: "skipped", 2: "open"} and plan_of(read(book), "documind/rewrite", "sha256:d", 2) == entry
    append(book, "result", {"of": entry.seq, "outcome": "missed", "metrics": {"a": 1}, "evidence": ["x"]})
    assert now() == {1: "skipped", 2: "missed"}


def test_the_plan_of_a_rung_never_opens_the_goldens(tmp_path):
    book = tmp_path / "ledger.jsonl"
    append(book, "preregister", RUNG)
    with pytest.raises(Closed, match="0 open plans"):
        plan_for(read(book), "sha256:d", {"dataset": "sha256:d"})
