"""The goldens stay closed unless there is one open plan for this data."""

import pytest
from distill_evals.exam import PACKED, Closed, plan_for
from distill_evals.ledger import Entry

PLAN = dict.fromkeys(("experiment", "hypothesis", "data", "eval", "bar", "decision_rule"), "x")
PLAN |= {"dataset": "d", "places": 3}
MODEL = {"name": "rewrite-abc", "dataset": "d"}
RESULT = {"of": 1, "outcome": "missed", "metrics": {"a": 1}, "evidence": ["x"]}


def book(*entries):
    out = []
    for n, (kind, body) in enumerate(entries):
        out.append(Entry.after(out[-1] if out else None, kind, body, f"2026-12-26T0{n}:00:00Z"))
    return out


def test_the_one_open_plan_is_found():
    other = ("preregister", PLAN | {"dataset": "other"})
    packed = ("preregister", PLAN | {"copy": PACKED})
    entries = book(other, ("preregister", PLAN), packed)
    assert plan_for(entries, "d", MODEL).seq == 2 and plan_for(entries, "d", MODEL, PACKED).seq == 3


@pytest.mark.parametrize(
    ("entries", "model", "why"),
    [
        ((), MODEL, "0 open plans"),
        ((("preregister", PLAN), ("result", RESULT)), MODEL, "0 open plans"),
        ((("preregister", PLAN), ("preregister", PLAN)), MODEL, "2 open plans"),
        ((("preregister", PLAN | {"copy": PACKED}),), MODEL, "0 open plans"),
        ((("preregister", PLAN),), MODEL | {"dataset": "other"}, "other data"),
        ((("preregister", PLAN),), {}, "other data"),
    ],
)
def test_without_it_the_goldens_stay_closed(entries, model, why):
    with pytest.raises(Closed, match=why):
        plan_for(book(*entries), "d", model)


def test_a_ledger_that_was_changed_opens_nothing():
    (entry,) = book(("preregister", PLAN))
    with pytest.raises(Closed, match="broken"):
        plan_for([Entry(1, entry.at, entry.kind, PLAN | {"places": 5}, entry.prev, entry.hash)], "d", MODEL)
