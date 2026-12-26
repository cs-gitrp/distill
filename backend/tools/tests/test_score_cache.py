"""What we say about the wordings of the answer cache was measured with the rules that are in the gateway."""

import json
from pathlib import Path

import pytest
import score_cache
from distill_evals.cache_pairs import Pair, half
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
    choice = {"choice": "words", "rules": score_cache.rules(), "pairs": score_cache.fingerprint()}
    (tmp_path / "chosen.json").write_text(json.dumps(choice))
    assert score_cache.chosen() == choice
    for name in ("rules", "pairs"):
        (tmp_path / "chosen.json").write_text(json.dumps(choice | {name: "sha256:0"}))
        with pytest.raises(SystemExit, match="not the chosen ones"):
            score_cache.chosen()
