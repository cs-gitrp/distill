import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score_stitcher import hidden, score


def call(n, run, task, prompt, reply, status=200):
    return {
        "request_id": f"r{n}",
        "tenant": "t",
        "app": "a",
        "at": 1000.0 + n,
        "endpoint": "chat/completions",
        "model": "m",
        "route": "original",
        "status": status,
        "streamed": False,
        "completed": True,
        "total_ms": 10.0,
        "upstream_ms": 5.0,
        "overhead_ms": 1.0,
        "first_byte_ms": 5.0,
        "keep": "content",
        "run_id": run,
        "task": task,
        "links": {"user": "u", "conversation": "c", "sources": []},
        "request_body": json.dumps({"model": "m", "messages": [{"role": "user", "content": prompt}]}),
        "response_body": json.dumps({"choices": [{"message": {"content": reply}, "finish_reason": "stop"}]}),
        "usage_tail": "",
    }


def runs(n, start=0):
    out = []
    for i in range(start, start + n):
        q = f"what does rule {i} say about storing grain in shed number {i * 7} over winter"
        said = f"Shed {i * 7} must stay dry in week {i} of winter."
        plan = json.dumps({"sub_questions": [q]})
        out += [
            call(3 * i, f"run{i}", "plan", f"Plan searches for a question.\nQuestion: {q}", plan),
            call(3 * i + 1, f"run{i}", "answer", f"Answer from the pages.\nQuestion: {q}", said),
            call(3 * i + 2, f"run{i}", "verify", f"Check this.\n{said}", "ok"),
        ]
    return out


def test_the_stitcher_sees_none_of_the_headers():
    e = hidden(call(1, "run1", "plan", "hello", "hi"))
    assert e.run_id is None and e.task is None and e.links.user is None and e.links.conversation is None


def test_the_first_sixty_runs_are_for_development_and_the_rest_are_not_enough():
    rows = runs(70)
    dev, test = score(rows, "dev"), score(rows, "test")
    assert (dev["runs"], dev["exact"], dev["enough"]) == (60, 60, True)
    assert (test["runs"], test["enough"]) == (10, False)
    every = score(rows, "all")
    assert (every["runs"], every["exact"], every["enough"], every["wrong_and_a_text_was_lost"]) == (70, 70, True, 0)


def test_a_missing_or_foreign_call_makes_a_run_wrong():
    rows = runs(3)
    rows[4]["run_id"] = "run0"  # the hidden truth now says this call belongs elsewhere
    out = score(rows, "dev")
    assert out["exact"] == 1 and out["split"] == 1 and out["merged"] == 2


def test_failed_calls_are_left_out():
    rows = [*runs(1), call(9, "run0", "answer", "x y z", "w", status=500)]
    assert score(rows, "dev")["calls"] == 3


def test_a_follow_up_is_an_agent_run_and_a_plain_answer_is_not():
    rows = runs(2)
    rows[0]["task"], rows[1]["task"] = "rewrite", "plan"
    for r in rows[3:]:
        r["task"] = "answer"
    out = score(rows, "dev")
    assert out["runs"] == 1 and out["simple_mode"]["runs"] == 1
