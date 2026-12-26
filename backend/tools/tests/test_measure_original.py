"""Nobody is asked here: every reply is made up."""

import json

import httpx
import measure_original
import pytest

ROWS = [{"request_id": f"q{i}", "prompt": [{"role": "user", "content": f"q{i}"}]} for i in range(3)]


def used(i):
    hidden = {"completion_tokens_details": {"reasoning_tokens": 5}}
    return {"prompt_tokens": 10, "completion_tokens": 20, "total_time": 0.1 * i, "queue_time": 0.3} | hidden


def test_a_run_that_is_cut_off_asks_nothing_twice(tmp_path):
    asked = []

    def ask(prompt):
        asked.append(prompt[0]["content"])
        if asked == ["q0", "q1"]:
            raise httpx.ReadTimeout("the line went dead")
        return used(len(asked))

    kept = tmp_path / "asked.jsonl"
    with pytest.raises(httpx.ReadTimeout):
        measure_original.measure(ROWS, ask, kept)
    assert measure_original.measure(ROWS, ask, kept) == [used(1), used(3), used(4)]
    assert asked == ["q0", "q1", "q1", "q2"]
    assert "content" not in kept.read_text()  # only what was counted, no question


def test_it_does_not_wait_for_tomorrow(monkeypatch):
    waited = []
    monkeypatch.setattr("measure_original.time.sleep", waited.append)
    busy = httpx.MockTransport(lambda r: httpx.Response(429, headers={"retry-after": "3600"}))
    with httpx.Client(transport=busy) as c, pytest.raises(SystemExit, match="used up"):
        measure_original.post(c, "http://a", {})
    assert waited == []


def test_it_says_which_questions_were_timed(tmp_path):
    (tmp_path / "dataset.json").write_text(json.dumps({"id": "sha256:d"}))
    made = measure_original.summary([used(i) for i in range(1, 4)], tmp_path / "dev.jsonl")
    assert made["dataset"] == "sha256:d" and made["questions"] == 3 and made["p50_s"] == 0.2
    assert made["tokens"] == {"in": 10, "out": 20, "thinking": 5}


def test_a_wait_in_the_queue_is_not_in_the_time_and_is_said(tmp_path):
    (tmp_path / "dataset.json").write_text(json.dumps({"id": "sha256:d"}))
    made = measure_original.summary([used(i) for i in range(1, 4)], tmp_path / "dev.jsonl")
    assert made["p95_s"] == 0.3 and made["waited_in_the_queue_p50_s"] == 0.3
    assert "queue" in made["timer"]
