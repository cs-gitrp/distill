import json
from datetime import UTC, datetime

import pytest
from distill_evals.card import NotReady, Number, approvable, digest, make
from distill_evals.decide import Measured, Rule, decide
from distill_evals.ledger import Entry

PLAN = {"experiment": "x", "hypothesis": "h", "data": "d", "eval": "e", "bar": "b", "decision_rule": "r"}
ANNOUNCED = Entry.after(None, "preregister", PLAN, "2026-12-24T12:00:00Z")
LATER = datetime(2026, 12, 25, tzinfo=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def measured(n=1000, broken=0, must_pass=(True,) * 5):
    teacher = [1.0] * n
    student = [0.0] * broken + [1.0] * (n - broken)
    return Measured(student, teacher, must_pass, 0.2, 0.9)


def card(m=None, **more):
    rule = Rule(red_team=False)
    given = {
        "slice_id": "documind/rewrite",
        "student": "Qwen3.5-2B + adapter",
        "original": "gpt-oss-20b",
        "announced": ANNOUNCED,
        "measured_at": LATER,
        "rule": rule,
        "decision": decide(m or measured(), rule),
        "numbers": {"cost per task": Number(0.1, 0.5, "USD per 1,000", "results/x.json")},
        "evidence": ["results/x.json"],
        "failures": [{"id": i} for i in range(30)],
        "caveats": ["synthetic questions"],
    }
    return make(**(given | more))


def test_a_passed_card_can_be_approved_and_survives_a_round_trip():
    c = json.loads(json.dumps(card()))
    assert c["answer"] == "promote" and approvable(c) == c["hash"] == digest(c)
    assert c["failures"]["count"] == 30 and len(c["failures"]["shown"]) == 20
    assert c["announced"]["at"] < c["measured_at"]


def test_changing_a_number_undoes_the_approval():
    c = card()
    c["numbers"]["cost per task"]["student"] = 0.01
    with pytest.raises(NotReady, match="changed"):
        approvable(c)


@pytest.mark.parametrize(
    "m", [measured(broken=200), measured(n=50), measured(must_pass=(True, False)), measured(must_pass=())]
)
def test_only_a_clear_yes_can_be_approved(m):
    c = card(m)
    assert c["answer"] in ("reject", "cant_tell")
    with pytest.raises(NotReady, match="nothing to approve"):
        approvable(c)


def test_an_answer_that_contradicts_its_gates_is_refused():
    c = card(measured(broken=200))
    c["answer"] = "promote"
    c["hash"] = digest(c)
    with pytest.raises(NotReady):
        approvable(c)


@pytest.mark.parametrize(
    "more",
    [
        {"measured_at": "2026-12-24T11:59:59Z"},
        {"announced": Entry.after(None, "lesson", {"lesson": "x"}, "2026-12-24T12:00:00Z")},
        {"evidence": []},
        {"numbers": {"cost": Number(1, 2, "USD", "")}},
    ],
)
def test_a_card_needs_a_plan_before_the_result_and_a_source_for_each_number(more):
    with pytest.raises(NotReady):
        card(**more)
