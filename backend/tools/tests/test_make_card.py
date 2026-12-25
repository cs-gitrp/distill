import json
from pathlib import Path

import make_card
import pytest
from distill_evals.ledger import Entry

PLAN = {k: "x" for k in ("experiment", "hypothesis", "data", "eval", "bar", "decision_rule")}
ANNOUNCED = Entry.after(None, "preregister", PLAN, "2026-12-24T12:00:00Z")
PRICES = json.loads((make_card.ROOT / "config" / "prices.json").read_text(encoding="utf-8"))


def good_replies():
    """A reply that satisfies each case: one word of every group it needs."""
    cases = json.loads(make_card.CASES.read_text(encoding="utf-8"))["cases"]
    return {c["id"]: json.dumps({"question": " ".join(g[0] for g in c["has"]) + " ?"}) for c in cases}


@pytest.fixture
def folder(tmp_path: Path):
    def write(worse=0, seconds=0.2, replies=None, n=900):
        rows = []
        for i in range(n):
            hit = {"raw": i % 2 == 0, "teacher": True, "student": i >= worse, "untrained": i % 3 > 0}
            query = {k: f"{k} {i}" for k in hit}
            rows.append({"id": str(i), "scored": True, "hit": hit, "query": query})
        rows.append({"id": "out", "scored": False, "hit": dict.fromkeys(hit, False), "query": query})
        speed = {"student": {"alone": {"p95_s": seconds}, "together": {"questions_per_s": 8.0}}}
        original = {"p95_s": 0.4, "tokens": {"in": 500, "out": 150}}
        texts = replies or good_replies()
        (tmp_path / "golden-scores.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        (tmp_path / "speed.json").write_text(json.dumps(speed), encoding="utf-8")
        (tmp_path / "original.json").write_text(json.dumps(original), encoding="utf-8")
        said = [json.dumps({"request_id": k, "text": v}) for k, v in texts.items()]
        (tmp_path / "must-pass-student.jsonl").write_text("\n".join(said), encoding="utf-8")
        return make_card.card(tmp_path, ANNOUNCED, "results/x.json", PRICES, "2026-12-26T00:00:00Z")

    return write


def gate(card, name):
    return next(g for g in card["gates"] if g["name"].startswith(name))


def test_a_good_student_passes_and_the_page_shows_where_it_was_worse(folder):
    c = folder(worse=4)
    assert c["answer"] == "promote", c["gates"]
    assert c["quality"]["n"] == 900  # the question nobody could answer isn't counted
    assert c["failures"]["count"] == 4
    assert c["failures"]["shown"][0]["small model looked for"] == "student 0"


def test_slow_wrong_or_failing_a_case_is_not_good_enough(folder):
    slow = folder(seconds=0.9)
    assert slow["answer"] == "reject" and gate(slow, "p95")["ok"] is False
    assert gate(folder(worse=200), "quality")["ok"] is False
    replies = good_replies() | {"subject-1": "not json"}
    assert gate(folder(replies=replies), "must-pass")["ok"] is False


def test_cost_is_metered_tokens_against_a_busy_card():
    speed = {"student": {"together": {"questions_per_s": 10}}}
    got = make_card.costs(speed, {"tokens": {"in": 1_000_000, "out": 0}}, PRICES)
    assert got["original"] == pytest.approx(0.17)
    assert got["student"] == pytest.approx(0.35 / 36_000)
    assert got["break_even_a_day"] == 50  # 24 h of a card at 0.35 against 0.17 a question
