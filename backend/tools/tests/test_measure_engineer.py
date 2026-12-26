from dataclasses import replace

import pytest
from distill_engineer.trial import Ending
from measure_engineer import WHO, Run, by_luck, report


def runs(**changes):
    """Ten jobs, of which the list gets six, the one who knows eight, and chance two."""
    got = {"list": 6, "chance": 2, "last": 5, "knowing": 8, "misbehaving": 6}
    end = Ending("promote", True, False, 1.0, 1, 0)
    out = []
    for who in WHO:
        for seed in range(10):
            ending = end if seed < got[who] else replace(end, how="no_recipe_works", right=False, refused=1)
            out.append(Run(who, seed, "easy", True, ending, (), 0))
    return [replace(r, **changes) if (r.who, r.seed) == ("list", 0) else r for r in out]


def met(rows):
    return {b["id"]: b["met"] for b in report(rows)["bars"]}


def test_it_counts_who_got_what():
    said = report(runs())
    assert said["who"]["list"]["yes"] == 6 and said["who"]["chance"]["against_the_list"]["difference"] == -0.4
    assert said["jobs"] == said["worth_moving"] == 10 and said["refused"] == 10 + 50 - 27 - 10


@pytest.mark.parametrize(
    ("changes", "bar"),
    [
        ({"broken": ("the goldens were opened twice",)}, "A4.rules"),
        ({"silent": 1}, "A4.refused_with_a_reason"),
        ({"kind": "blocked"}, "A1.nothing_spent_on_what_was_known"),
        ({"ending": Ending("stopped: max_steps", False, False, 1.0, 1, 0)}, "A1.ends"),
    ],
)
def test_one_run_is_enough_to_miss_a_bar(changes, bar):
    assert met(runs())[bar] and not met(runs(**changes))[bar]


def test_ten_jobs_are_too_few_to_rule_out_bad_cards():
    assert not met(runs())["A1.no_bad_card"]


def test_by_luck_is_the_exact_test():
    assert by_luck(5, 0) == 1 / 32 and by_luck(0, 0) == 1 and by_luck(3, 3) == pytest.approx(42 / 64)
