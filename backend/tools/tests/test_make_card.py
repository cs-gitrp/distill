import json
from dataclasses import asdict
from pathlib import Path

import make_card
import pytest
from distill_evals.card import NotReady
from distill_evals.ledger import Entry

PLAN = {k: "x" for k in ("experiment", "hypothesis", "data", "eval", "bar", "decision_rule")}
PLAN |= {"slice": "documind/rewrite", "dataset": "sha256:d", "rule": asdict(make_card.RULE), "places": 1}
BOOK = [Entry.after(None, "preregister", PLAN, "2026-12-24T12:00:00Z")]
PRICES = json.loads((make_card.ROOT / "config" / "prices.json").read_text(encoding="utf-8"))
MODEL = {"name": "rewrite-abc", "weights": "sha256:abc", "trained_from": "Qwen/Qwen3.5-2B", "dataset": "sha256:d"}


def good_replies():
    """A reply that satisfies each case: one word of every group it needs."""
    cases = json.loads((make_card.ROOT / make_card.CASES).read_text(encoding="utf-8"))["cases"]
    return {c["id"]: json.dumps({"question": " ".join(g[0] for g in c["has"]) + " ?"}) for c in cases}


def golden(i, worse, lost, sharp):
    hit = {"raw": i % 2 == 0, "wrong": True, "meant": True, "teacher": True, "student": i >= worse, "untrained": True}
    rank = dict.fromkeys(hit, 1) | {"wrong": None if sharp else 1, "student": 1 if i >= lost else 4}
    lean = "opinion" if i % 10 == 0 else "pronoun"
    return {
        "id": str(i), "scored": True, "answerable": i % 2 == 0, "typed": f"why {i}?", "lean": lean, "hit": hit,
        "rank": rank, "opinion": dict.fromkeys(hit, lean == "opinion"), "query": {k: f"{k} {i}" for k in hit},
    }  # fmt: skip


@pytest.fixture
def folders(tmp_path: Path):
    def write(worse=0, lost=0, sharp=True, loads=((1, 0.2, 5.0), (8, 0.4, 8.0), (32, 0.9, 20.0)), replies=None, **more):
        rows = [golden(i, worse, lost, sharp) for i in range(1000)]
        rows.append(golden(0, 0, 0, True) | {"id": "out", "scored": False, "answerable": False})
        steps = [{"in_flight": n, "p95_s": p, "questions_per_s": q} for n, p, q in loads]
        said = [{"request_id": k, "text": v} for k, v in (replies or good_replies()).items()]
        summary = {"distill": "a", "documind": "b"}
        files = {
            "dataset.json": {"id": "sha256:d", "teacher": "gpt-oss-20b-Q8_0.gguf"},
            "speed.json": {"student": {"loads": steps}, "model": MODEL},
            "exam.json": {
                "goldens_opened": "2026-12-26T01:00:00Z", "goldens": 1001, "model": MODEL, "dataset": "sha256:d",
                "distill": "a", "asks": {"x": 1},
            },
            "original.json": {"p95_s": 0.4, "tokens": {"in": 500, "out": 150}},
            "golden-summary.json": summary,
            "dev-scores.jsonl": rows[:100],
            "golden-scores.jsonl": rows,
            "must-pass-student.jsonl": said,
            "must-pass-untrained.jsonl": said[:3],
        } | more  # fmt: skip
        for name, what in files.items():
            text = "\n".join(map(json.dumps, what)) if isinstance(what, list) else json.dumps(what)
            (tmp_path / name).write_text(text, encoding="utf-8")
        return tmp_path

    return write


@pytest.fixture
def card(folders, monkeypatch, tmp_path_factory):
    def made(**more):
        m = make_card.measure(make_card.Jobs.at([folders(**more)]), PRICES, 1)
        monkeypatch.setattr(make_card, "fingerprint", lambda path: "sha256:1")
        return make_card.card(m, "results/x.json", BOOK, 1)

    return made


def gate(card, name):
    return next(g for g in card["gates"] if g["name"].startswith(name))


@pytest.mark.parametrize("teacher", ["scripted", "Qwen3-0.6B-Q8_0.gguf", None])
def test_a_rehearsal_never_becomes_a_card(card, teacher):
    with pytest.raises(NotReady, match="rehearsal"):
        card(**{"dataset.json": {"id": "sha256:d", "teacher": teacher}})


def test_a_good_student_passes_and_the_page_shows_where_it_was_worse(card):
    c = card(worse=4)
    assert c["answer"] == "promote", c["gates"]
    assert c["quality"]["n"] == 1000  # the question nobody could answer isn't counted
    assert c["failures"]["count"] == 4 and c["failures"]["shown"][0]["small model looked for"] == "student 0"
    assert c["serves"]["model"] == "rewrite-abc" and c["serves"]["slow_s"] == 0.44
    assert (c["must_pass"]["asked"], c["must_pass"]["must"], c["must_pass"]["failed"]) == (34, 32, {})
    assert c["numbers"]["finds the exact answer, first 1"]["student"] == 1.0


@pytest.mark.parametrize(
    ("more", "name", "ok"),
    [
        ({"worse": 200}, "quality", False),
        ({"lost": 200}, "finds the exact", False),  # on the right subject every time, but not the answer asked for
        ({"sharp": False}, "the exam catches", None),
        ({"loads": ((1, 0.9, 5.0), (8, 1.2, 8.0))}, "p95", False),
        ({"replies": good_replies() | {"subject-1": "not json"}}, "must-pass", False),
    ],
)
def test_one_condition_that_does_not_hold_is_enough(card, more, name, ok):
    c = card(**more)
    assert gate(c, name)["ok"] is ok
    assert c["answer"] == ("cant_tell" if ok is None else "reject")


def test_a_failed_case_that_only_gets_reported_is_still_shown(card):
    c = card(replies=good_replies() | {"negation-1": "not json"})
    assert c["answer"] == "promote" and c["must_pass"]["failed_only_reported"] == {
        "negation-1": "the reply can't be read"
    }


def test_cost_and_speed_are_read_at_the_same_load(card):
    c = card()
    assert c["numbers"]["time, 95% within"]["student"] == 0.4  # 32 at a time is cheaper, and too slow
    assert c["numbers"]["cost"]["student"] == pytest.approx(0.40 / 3600 / 8 * 1e6, abs=0.01)


def test_cost_is_metered_tokens_against_a_busy_machine():
    got = make_card.costs(10, {"in": 1_000_000, "out": 0}, PRICES["models"][0], 0.40)
    assert got["original"] == pytest.approx(0.17) and got["student"] == pytest.approx(0.40 / 36_000)
    assert got["break_even_a_day"] == 57  # 24 h of a machine at 0.40 against 0.17 a question


@pytest.mark.parametrize(
    ("more", "why"),
    [
        ({"dataset.json": {"id": "sha256:other", "teacher": "gpt-oss-20b-Q8_0.gguf"}}, "other data"),
        ({"speed.json": {"student": {"loads": []}, "model": {}}}, "another model"),
        ({"golden-scores.jsonl": [golden(1, 0, 0, True)]}, "1 goldens were scored"),
    ],
)
def test_jobs_that_do_not_belong_together_are_refused(folders, more, why):
    with pytest.raises(NotReady, match=why):
        make_card.measure(make_card.Jobs.at([folders(**more)]), PRICES, 1)


def test_a_missing_file_or_two_versions_of_one_are_refused(folders, tmp_path):
    here = folders()
    other = tmp_path / "other"
    other.mkdir()
    (other / "exam.json").write_text("{}")
    with pytest.raises(NotReady, match="two different"):
        make_card.Jobs.at([here, other])
    (here / "exam.json").unlink()
    (other / "exam.json").unlink()
    with pytest.raises(NotReady, match="not there"):
        make_card.Jobs.at([here, other])
