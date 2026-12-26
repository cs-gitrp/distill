import json

import ledger
import pytest
from distill_evals.card import NotReady, digest
from distill_evals.ledger import read


def test_a_yes_needs_the_untouched_card_and_its_result_and_the_web_app_always_shows_the_same_book(tmp_path):
    book, shown = tmp_path / ledger.WHERE, tmp_path / ledger.SHOWN
    book.parent.mkdir(parents=True)
    shown.parent.mkdir(parents=True)
    card = {
        "slice": "a/b",
        "serves": {"model": "m-1"},
        "answer": "promote",
        "gates": [{"ok": True}],
        "rule": {"touches": []},
    }
    card |= {"hash": digest(card)}
    plan = dict.fromkeys(("experiment", "hypothesis", "data", "eval", "bar", "decision_rule"), "x")
    ledger.record("preregister", plan, tmp_path)
    with pytest.raises(NotReady, match="no result"):
        ledger.approval(card, "Asha", "fine", read(book))
    result = {"of": 1, "outcome": "passed", "metrics": {"a": 1}, "evidence": ["x"], "card": card["hash"]}
    ledger.record("result", result, tmp_path)
    with pytest.raises(NotReady, match="nobody approved"):
        ledger.end(card, "it got slow", read(book))
    with pytest.raises(NotReady, match="changed"):
        ledger.approval(card | {"slice": "a/c"}, "Asha", "fine", read(book))
    yes = ledger.record("decision", ledger.approval(card, "Asha", "fine", read(book)), tmp_path)
    assert (yes.body["approved"], yes.body["by"]) == (card["hash"], "Asha")
    end = ledger.end(card, "it got slow", read(book))
    assert end["rolled_back"] == card["hash"]
    ledger.record("decision", end, tmp_path)
    with pytest.raises(NotReady, match="taken back once"):
        ledger.approval(card, "Asha", "again", read(book))
    assert [x["hash"] for x in json.loads(shown.read_text(encoding="utf-8"))] == [e.hash for e in read(book)]
