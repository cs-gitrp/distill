"""Nobody is asked here: the companies are made up."""

import json

import ask_hosted
import httpx
import pytest
from distill_evals.card import fingerprint
from measure_original import key_in, post, tokens, within

OFFER = {"model": "openai/gpt-oss-20b", "provider": "Amazon Bedrock", "via": "OpenRouter", "in": 0.07, "out": 0.3}
ROWS = [{"request_id": str(i), "run_id": f"r{i}", "prompt": [{"role": "user", "content": f"q{i}"}]} for i in range(3)]


def reply(body, **more):
    text = f"answer to {body['messages'][0]['content'][:20]}"
    usage = {"prompt_tokens": 10, "completion_tokens": 20, "completion_tokens_details": {"reasoning_tokens": 5}}
    return {"choices": [{"message": {"content": text}}], "usage": usage | more.pop("usage", {})} | more


def test_a_middleman_may_only_use_the_company_that_was_allowed():
    asked = ask_hosted.body(OFFER, ROWS[0]["prompt"])
    assert asked["provider"] == {
        "only": ["amazon-bedrock"], "allow_fallbacks": False, "data_collection": "deny",
        "max_price": {"prompt": 0.07, "completion": 0.3},
    }  # fmt: skip
    direct = ask_hosted.body({"model": "tiny", "provider": "Groq", "in": 1, "out": 1}, ROWS[0]["prompt"])
    assert "provider" not in direct and "reasoning_effort" not in direct and asked["reasoning_effort"] == "low"
    with pytest.raises(SystemExit, match="Elsewhere answered"):
        ask_hosted.answers(lambda b: reply(b, provider="Elsewhere"), OFFER, ROWS)


def test_what_comes_back_can_be_scored_like_everybody_elses(tmp_path):
    asked = []
    made = ask_hosted.candidate(tmp_path, "hosted-1", OFFER, lambda b: asked.append(b) or reply(b), ROWS)
    lines = [json.loads(x) for x in (tmp_path / "dev-hosted-1.jsonl").read_text(encoding="utf-8").splitlines()]
    assert lines == [{"request_id": str(i), "run_id": f"r{i}", "text": f"answer to q{i}"} for i in range(3)]
    assert made["answers"] == fingerprint(tmp_path / "dev-hosted-1.jsonl")
    assert made["must_pass"] == fingerprint(tmp_path / "must-pass-hosted-1.jsonl") and len(asked) == 3 + 38
    assert made["hosted"]["tokens"] == {"in": 10, "out": 20, "thinking": 5} and made["hosted"]["timer"] == "ours"


def test_the_providers_own_timer_counts_when_there_is_one():
    (a, *_) = ask_hosted.answers(lambda b: reply(b, usage={"total_time": 0.25}), OFFER, ROWS)
    assert (a["seconds"], a["timer"]) == (0.25, "the provider's")


def test_hidden_words_that_were_not_counted_are_not_taken_for_none():
    used = [{"prompt_tokens": 10, "completion_tokens": 20, "completion_tokens_details": {"reasoning_tokens": 6}}]
    assert tokens(used) == {"in": 10, "out": 20, "thinking": 6}
    assert tokens([*used, {"prompt_tokens": 20, "completion_tokens": 20}])["thinking"] is None
    assert within([3.0, 1.0, 2.0], 0.5) == 2.0 and within([1.0], 0.95) == 1.0


def test_it_waits_when_it_is_told_to_and_finds_its_key(tmp_path, monkeypatch):
    waited, answers = [], [httpx.Response(429, headers={"retry-after": "2"}), httpx.Response(200, json={"ok": 1})]
    monkeypatch.setattr("measure_original.time.sleep", waited.append)
    with httpx.Client(transport=httpx.MockTransport(lambda r: answers.pop(0))) as c:
        assert post(c, "http://a", {}) == {"ok": 1} and waited == [2.5]
    (tmp_path / ".env").write_text('OTHER=1\nGROQ_API_KEY = "abc"\n')
    assert key_in(tmp_path / ".env", "GROQ_API_KEY") == "abc"
    with pytest.raises(SystemExit, match="no OPENROUTER_API_KEY"):
        key_in(tmp_path / ".env", "OPENROUTER_API_KEY")
