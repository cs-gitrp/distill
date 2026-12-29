import json

import pytest
from distill_learning.rewrite import OPENING
from export_runs import export, followups

PRICES = {
    "models": [{"model": "openai/gpt-oss-20b", "provider": "Groq", "in": 1, "out": 2}],
    "currencies": [{"rate": 90}],
}
REWRITE = OPENING + ". Rules.\n\nLatest message: and for pets?\n\nReturn ONLY JSON: {}"
PLAN = "You prepare searches over ONE document to answer.\n\nQuestion: What does a pet cost?\n\nReturn"
ANSWER = "Answer the question using ONLY the numbered\n<<<PASSAGE [1] page 4\nQuestion: What does a pet cost?\nAnswer:"


def call(run, at, prompt, said, **more):
    usage = {"prompt_tokens": 10, "completion_tokens": 5}
    said = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": said}}
    reply = {"choices": [said], "usage": usage}
    return {
        "tenant": "synthetic", "run_id": run, "at": at, "status": 200, "completed": True, "streamed": False,
        "total_ms": 900.0, "usage_tail": "", "response_body": json.dumps(reply),
        "request_body": json.dumps({"messages": [{"role": "user", "content": prompt}]}),
    } | more  # fmt: skip


def story(run="r", at=1_800_000_000.0, answer="20 euros [1]", **more):
    return [
        call(run, at, REWRITE, '{"question": "What does a pet cost?"}'),
        call(run, at + 1, PLAN, "{}"),
        call(run, at + 2, ANSWER, answer, **more),
    ]


def made(rows, model="ggml-org/gpt-oss-20b-GGUF/gpt-oss-20b-MXFP4.gguf"):
    return export(rows, {"model": model}, PRICES)


def test_the_page_is_told_who_really_answered_and_what_the_person_really_typed():
    out = made(story(first_word_ms=300.0, streamed=True))
    assert (out["model"], out["giant"], out["recorded"]) == ("gpt-oss-20b", True, "2027-01-15")
    (run,) = out["runs"]
    assert run["question"] == "and for pets?"  # not the rewritten one
    assert [s["kind"] for s in run["steps"]] == ["rewrite", "plan", "answer"]
    assert run["steps"][0]["query"] == "and for pets?"
    assert run["steps"][0]["said"] == '{"question": "What does a pet cost?"}'  # word for word
    assert [s["first"] for s in run["steps"]] == [0.9, 0.9, 0.3]
    assert run["steps"][2]["pages"] == [4]
    stand_in = made(story(), "Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf")
    assert (stand_in["model"], stand_in["giant"]) == ("Qwen3-0.6B", False)


def test_a_question_in_hindi_is_shown_as_it_was_typed():
    into = "Translate this question into English. Return only the translation.\n\nQuestion: पालतू जानवर का खर्च?"
    rows = [call("r", 1_800_000_000.0, into, "What does a pet cost?"), *story()[1:]]
    (run,) = made(rows)["runs"]
    assert run["question"] == run["steps"][0]["query"] == "पालतू जानवर का खर्च?"


def test_the_first_lesson_comes_only_from_what_the_small_model_learns_from():
    def row(i, typed):
        return {"request_id": i, "prompt": [{"role": "user", "content": REWRITE.replace("and for pets?", typed)}]}

    train = [row("a", "Why?"), row("b", "why?"), row("c", "and for pets?"), row("d", "x" * 45)]
    recorded = [call("r", 1, REWRITE, '{"question": "What does a pet cost?"}', request_id=i) for i in ("c", "exam")]
    out = followups(train, recorded, "c")
    assert out["lesson"] == {"asked": "and for pets?", "said": "What does a pet cost?", "in": 10, "out": 5}
    assert out["falling"] == ["Why?", "and for pets?"]
    with pytest.raises(SystemExit, match="learns from"):
        followups(train, recorded, "exam")


def test_runs_that_failed_or_said_nothing_are_left_out_and_real_people_are_refused():
    broken = story("d", response_body='{"choices": [{"finish_reason": "stop"}]}')
    rows = story("a", answer="") + story("b", status=500) + broken + story("c")
    assert [r["id"] for r in made(rows)["runs"]] == ["c"]
    with pytest.raises(SystemExit, match="no whole run"):
        made(story("a", answer=""))
    with pytest.raises(SystemExit, match="synthetic"):
        made([r | {"tenant": "documind"} for r in story()])
