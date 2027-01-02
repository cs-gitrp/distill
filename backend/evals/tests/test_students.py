"""Which student gets the one look at the goldens is settled before there is a student."""

import pytest
from distill_evals.decide import Gate, Rule
from distill_evals.exam import Closed
from distill_evals.students import choose, costs, out, raw_behind, running_at, tried

RAW = -0.14


def gates(exact=0.0, about=0.0, cases=True, cost=0.2, time=1.0):
    return (
        Gate("about", about, "", about > -0.03),
        Gate("exact", exact, "", exact > -0.05),
        Gate("opinion", 0.0, "", True),
        Gate("must-pass cases", 1.0 if cases else 0.9, "all", cases),
        Gate("cost", cost, "", cost <= 1 / 3),
        Gate("p95 time", time, "", time <= 1.1),
    )


@pytest.mark.parametrize(
    ("small", "big", "chosen"),
    [
        (gates(), gates(exact=0.05, time=1.6), "small"),  # the better one is too slow
        (gates(), gates(exact=0.05, cost=0.4), "small"),  # or too dear
        (gates(exact=-0.02), gates(exact=0.01), "big"),
        (gates(exact=0.01), gates(exact=0.05, cases=False), "small"),  # one that meets every condition goes first
        (gates(exact=-0.09), gates(exact=-0.06), "big"),  # neither does: the better one still gets its exam
        (gates(exact=0.0, about=-0.01), gates(exact=0.0, about=0.01), "big"),
        (gates(exact=-0.2), gates(exact=-0.1), "big"),  # worse than no rewriting at all is out
    ],
)
def test_one_student_is_chosen_by_the_rule(small, big, chosen):
    assert choose({"small": small, "big": big}, RAW) == chosen
    assert choose({"big": big, "small": small}, RAW) == chosen


def test_when_none_may_sit_the_goldens_stay_closed_and_it_says_why():
    with pytest.raises(
        Closed, match=r"small: it finds.*less often.*; big: over the limit for cost and p95 time.*stopped"
    ):
        choose({"small": gates(exact=-0.2), "big": gates(cost=0.5, time=3.0)}, RAW)
    assert out(gates(exact=RAW), RAW) is None  # as often as the raw question is not less often


PLAN = {
    "rule": {"margin": 0.03, "cost": 1 / 3, "latency": 1.1, "agent": False, "red_team": False, "control_gap": 0.1},
    "extra_margin": 0.05,
    "places": 1,
    "served": {"loads": [1, 2]},
    "original": {"p95_s": 0.2, "tokens": {"in": 350, "out": 90}},
    "prices": {"original": {"in": 0.17, "out": 0.36}, "machine": {"usd_per_hour": 0.4}},
}
ROWS = [
    {
        "scored": True, "answerable": True, "lean": "pronoun",
        "hit": {"raw": n > 4, "teacher": True, "2b": n > 0}, "opinion": dict.fromkeys(("raw", "teacher", "2b"), False),
        "rank": {"raw": 1 if n > 4 else None, "teacher": 1, "2b": 1 if n > 0 else 3},
    }
    for n in range(100)
]  # fmt: skip
LOADS = [
    {"in_flight": 1, "p95_s": 0.2, "questions_per_s": 5.0},
    {"in_flight": 2, "p95_s": 0.21, "questions_per_s": 7.0},
]


def test_a_student_is_measured_against_the_original_as_it_was_announced():
    by = {g.name: g for g in tried(PLAN, ROWS, "2b", [True, True], LOADS)}
    assert (by["about"].value, by["exact"].value, by["must-pass cases"].ok) == (-0.01, -0.01, True)
    assert by["p95 time"].value == pytest.approx(1.05)  # two at a time is still quick enough, so both are read there
    assert by["cost"].value == pytest.approx(
        costs(7.0, {"in": 350, "out": 90}, {"in": 0.17, "out": 0.36}, 0.4)["ratio"]
    )
    assert all(g.ok for g in by.values()) and raw_behind(PLAN, ROWS) == -0.05
    assert choose({"2b": tuple(by.values())}, raw_behind(PLAN, ROWS)) == "2b"


def test_a_load_that_was_not_reached_decides_nothing():
    with pytest.raises(Closed, match="not timed at every load"):
        tried(PLAN, ROWS, "2b", [True], LOADS[:1])


def test_too_slow_at_every_load_is_read_at_the_quietest():
    slow = [x | {"p95_s": 1.0} for x in LOADS]
    assert running_at(slow, 0.2)["in_flight"] == 1
    assert Rule(**PLAN["rule"]).latency == 1.1
