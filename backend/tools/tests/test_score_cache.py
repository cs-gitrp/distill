"""What we say about the wordings of the answer cache was measured with the rules that are in the gateway."""

import json
from pathlib import Path

import pytest
import score_cache
from distill_evals.cache_pairs import LANGUAGES, Pair, half, number, second
from distill_gateway import config


def test_no_near_miss_of_the_practice_half_gets_the_others_answer():
    pairs = half("practice")
    assert [p for p in pairs if not p.may_share and score_cache.shares(p)] == []
    assert sum(score_cache.shares(p) for p in pairs if p.may_share) >= 30  # so the rules still do something


def test_a_pair_is_asked_through_the_cache():
    def pair(asked):
        return Pair("How do I pay?", asked, "same", "english", "x")

    assert score_cache.shares(pair("how can I pay")) and not score_cache.shares(pair("How do I pay twice?"))


def test_no_setup_may_use_rules_that_have_no_score():
    """Other rules than the published ones need a test half nobody has seen. Until then `reworded` is closed."""
    results = Path(__file__).resolve().parents[3] / "results" / "2026-12-26-l1-cache.json"
    published = json.loads(results.read_text(encoding="utf-8"))
    scored = (published["rules"], published["pairs"], published["answer"])
    assert (scored == (score_cache.rules(), score_cache.fingerprint(), "passed")) is config.REWORDED_MAY_BE_USED


def test_the_test_half_is_only_for_the_rules_that_were_chosen(monkeypatch, tmp_path):
    monkeypatch.setattr(score_cache, "FOLDER", tmp_path)
    monkeypatch.setattr(score_cache, "fingerprint", lambda folder=None: "sha256:p")
    choice = {"choice": "words", "rules": score_cache.rules(), "pairs": score_cache.fingerprint()}
    (tmp_path / "chosen.json").write_text(json.dumps(choice))
    assert score_cache.chosen() == choice
    for name in ("rules", "pairs"):
        (tmp_path / "chosen.json").write_text(json.dumps(choice | {name: "sha256:0"}))
        with pytest.raises(SystemExit, match="not the chosen ones"):
            score_cache.chosen()


def test_a_pair_counts_only_when_both_readers_mark_it_the_same_way(tmp_path):
    for name in LANGUAGES:
        text = f"? How do I pay in {name}?\n= How to pay in {name}?\nperson: How does she pay in {name}?\n"
        (tmp_path / f"{name}.txt").write_text(text, encoding="utf-8")
    pairs = [
        Pair(f"How do I pay in {n}?", f"How {x} pay in {n}?", "", n, "") for n in LANGUAGES for x in ("to", "does she")
    ]
    said = dict(zip(map(number, pairs), ["share", "not", "not", "not", "share", "share"], strict=True))

    def write(marks):
        (tmp_path / "read_again.tsv").write_text("".join(f"{k}\t{v}\n" for k, v in marks.items()))

    write(said)
    kept, left_out = second(tmp_path)
    assert [(p.language, p.may_share) for p in kept] == [
        ("english", True),
        ("english", False),
        ("hinglish", False),
        ("hindi", True),
    ]
    assert left_out == 2
    for wrong in (said | {number(pairs[0]): "maybe"}, said | {"another": "not"}, dict(list(said.items())[1:])):
        write(wrong)
        with pytest.raises(ValueError, match="of every pair, once"):
            second(tmp_path)
