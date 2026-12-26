import pytest
from distill_evals.cache_pairs import Pair
from distill_evals.cache_score import answer, most, report


@pytest.mark.parametrize(("k", "n", "upper"), [(0, 489, 0.0061), (1, 489, 0.0097), (2, 489, 0.0128), (3, 3, 1.0)])
def test_the_bound_is_the_one_the_bar_was_registered_with(k, n, upper):
    assert round(most(k, n), 4) == upper


def test_the_bound_is_as_wide_as_it_says():
    """Exactly at the bound, k or fewer would still turn up in 5% of all tries."""
    p = most(1, 50)
    assert (1 - p) ** 50 + 50 * p * (1 - p) ** 49 == pytest.approx(0.05)


def test_three_answers():
    assert answer(0.002, 0.0097) == "passed"
    assert answer(0.0041, 0.0128) == "can't tell"
    assert answer(0.01, 0.02) == "missed"


def test_a_report_counts_each_side_by_itself():
    def pair(kind, family="a", language="english"):
        return Pair("q", kind, kind, language, family)

    pairs = [pair("same"), pair("same", language="hindi"), pair("number"), pair("number", "b"), pair("name", "b")]
    found = report(pairs, [True, False, False, True, True])
    assert (found["near_misses"], found["false_hits"], found["questions_with_a_false_hit"]) == (3, 2, 1)
    assert found["other_wordings_hit"] == "1/2" and found["other_wordings_hit_by_language"]["hindi"] == "0/1"
    assert found["false_hits_by_kind"] == {"name": "1/1", "number": "1/2"}
    assert [f["kind"] for f in found["false_hits_in_full"]] == ["number", "name"]
