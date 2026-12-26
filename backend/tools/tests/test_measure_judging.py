import json

import measure_judging as m
import numpy as np
import pytest


def test_the_made_up_judges_and_students_are_what_the_registration_says():
    r = np.random.default_rng(0)
    for talks in (False, True):
        good, said, _, truth = (
            list(x) for x in zip(*(m.world(r, "good", talks, 0.5, None) for _ in range(60)), strict=True)
        )
        good, said = np.concatenate(good), np.concatenate(said)
        assert good.mean() == pytest.approx(0.5, abs=0.015) and truth[0] == 0.5
        assert said[good == 1].mean() == pytest.approx(0.95, abs=0.01)
        assert said[good == 0].mean() == pytest.approx(0.10, abs=0.01)
    pairs = [m.world(r, "biased", True, 0.97, -0.03) for _ in range(100)]
    differ, seen = (np.concatenate([p[n] for p in pairs]) for n in (0, 1))
    assert differ.mean() == pytest.approx(-0.03, abs=0.003) and (differ != 0).mean() == pytest.approx(0.05, abs=0.004)
    assert seen.mean() > -0.005  # it doesn't see that the student is worse


def test_tasks_of_one_conversation_are_alike():
    r = np.random.default_rng(1)
    first, second = [], []
    for _ in range(100):
        good, _, talk, _ = m.world(r, "good", True, 0.5, None)
        same = talk[:-1] == talk[1:]
        first.append(good[:-1][same])
        second.append(good[1:][same])
    assert np.corrcoef(np.concatenate(first), np.concatenate(second))[0, 1] == pytest.approx(m.ALIKE, abs=0.03)


def test_a_judges_mistakes_give_the_kappa_asked_for():
    r = np.random.default_rng(2)
    for kappa, good in ((0.6, 0.5), (0.65, 0.9), (0.8, 0.97)):
        truth = (r.random(200_000) < good).astype(int)
        said = np.where(r.random(200_000) < m.mistakes(kappa, good), 1 - truth, truth)
        assert m.gate(truth[:100_000], said[:100_000], np.arange(100_000) % 50).kappa.mean == pytest.approx(
            kappa, abs=0.02
        )


def test_the_judge_that_always_says_yes_never_gets_through():
    out = m.gated((1, 0, 50, None, 0.97, False))
    assert out["through"] == 0


def test_the_score_is_only_for_the_code_that_was_chosen(tmp_path, monkeypatch):
    chosen = tmp_path / "chosen.json"
    chosen.write_text(json.dumps({"code": "sha256:other"}), encoding="utf-8")
    monkeypatch.setattr(m, "CHOSEN", chosen)
    with pytest.raises(SystemExit):
        m.main(["score", str(tmp_path / "out.json")])


def test_every_registered_bar_is_answered():
    cell = m.correction((1, 0, 3, "good", False, 0.5, None, 200))
    two = m.correction((1, 0, 3, "good", False, 0.5, -0.03, 200))
    gates = [m.gated((1, 0, 2, k, 0.5, False)) for k in (0.6, 0.65, 0.8, None)]
    found = {
        "one_model": [cell],
        "two_models": [two],
        "gate": gates,
        "tries": [m.reliability((1, 0, 3, "middling", 50, 4))],
    }
    bars = json.loads((m.ROOT / m.BARS).read_text(encoding="utf-8"))
    assert [b["id"] for b in m.against(bars, found)] == [b["id"] for b in bars["bars"]]


def test_the_published_file_is_small_and_reads_back(tmp_path, monkeypatch):
    cells = {
        "one_model": [m.correction((1, 0, 2, "good", False, 0.5, None, 200))],
        "two_models": [m.correction((1, 0, 2, "good", True, 0.97, -0.03, 50))],
        "gate": [m.gated((1, 0, 2, k, 0.5, False)) for k in (0.6, 0.65, 0.8, None)],
        "tries": [m.reliability((1, 0, 2, "middling", 50, 4))],
    }
    monkeypatch.setattr(m, "measure", lambda seed, samples: cells)
    m.main(["practice", str(tmp_path / "out.json"), "2"])
    body = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    names, *rows = body["two_models"]
    assert dict(zip(names, rows[0], strict=True))["let_through"] == list(cells["two_models"][0]["let_through"].values())
    names, *rows = body["gate"]
    assert [dict(zip(names, r, strict=True))["through"] for r in rows] == [c["through"] for c in cells["gate"]]
    assert body["answer"] in ("passed", "missed") and len(body["bars"]) == 11
