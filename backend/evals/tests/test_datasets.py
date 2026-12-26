import json
import random
from dataclasses import replace
from pathlib import Path

import pytest
from distill_evals.contamination import Guard, Registered
from distill_evals.datasets import Settings, _person, build, goldens_needed
from distill_evals.teachers import Refused, Signed, Teachers, load

QUESTION = "How many litres of paint does the frozen benchmark say the bridge needs?"
GUARD = Guard([Registered.of("frozen", "made up", [QUESTION])])
LOOSE = Settings(user_cap=1.0)
TERMS = load(Path(__file__).resolve().parents[3] / "config" / "teachers.json")
OURS = Teachers(TERMS, "synthetic", "self-hosted")
WORDS = [f"w{i}" for i in range(4000)]


def row(n, person=None, text=None):
    r = random.Random(n)
    text = text or " ".join(r.sample(WORDS, 30))
    request = {"messages": [{"role": "user", "content": f"You rewrite questions so they stand on their own.\n{text}"}]}
    reply = {"choices": [{"message": {"role": "assistant", "content": f"rewritten {n}"}, "finish_reason": "stop"}]}
    return {
        "request_id": f"r{n:04d}",
        "run_id": f"run{n}",
        "at": 1000.0 + n,
        "model": "openai/gpt-oss-20b",
        "source": "synthetic",
        "user_code": f"u{n}" if person is None else person,
        "request": json.dumps(request),
        "reply": json.dumps(reply),
    }


def test_newest_calls_are_goldens_and_nothing_goes_missing_silently():
    d = build([row(n) for n in reversed(range(200))], GUARD, OURS)
    assert (len(d.train), len(d.dev), len(d.golden)) == (130, 20, 50)
    assert max(r["at"] for r in d.train) < min(r["at"] for r in d.dev) < min(r["at"] for r in d.golden)
    assert d.report["removed"] == {}


def test_nobody_is_in_two_parts():
    r = random.Random(3)
    d = build([row(n, person=f"u{r.randrange(40)}") for n in range(300)], GUARD, OURS, LOOSE)
    people = [{_person(x) for x in part} for part in (d.train, d.dev, d.golden)]
    assert not people[0] & people[1] and not people[0] & people[2] and not people[1] & people[2]
    kept = len(d.train) + len(d.dev) + len(d.golden)
    assert kept + sum(d.report["removed"].values()) == 300


def test_a_planted_benchmark_question_is_removed_and_counted():
    rows = [row(n) for n in range(100)]
    rows[10] = row(10, text=f"Conversation so far: none. Question: {QUESTION}")
    d = build(rows, GUARD, OURS)
    assert "r0010" not in {r["request_id"] for r in d.train}
    assert d.report["removed"] == {"train: holds test data": 1}


def test_only_the_last_question_of_a_conversation_is_a_test():
    rows = [row(n) | {"conversation_code": f"c{n // 3}"} for n in range(300)]
    d = build(rows, GUARD, OURS, LOOSE)
    for part in (d.dev, d.golden):
        assert len({r["conversation_code"] for r in part}) == len(part)
    assert {int(r["request_id"][1:]) % 3 for r in d.golden} == {2}
    assert len({r["conversation_code"] for r in d.train}) < len(d.train) == 195


def test_near_copies_go_but_the_shared_prompt_is_not_a_copy():
    rows = [row(n) for n in range(100)]
    text = " ".join(random.Random(99).sample(WORDS, 40))
    rows[95] = row(95, text=text)  # a golden
    rows[5] = row(5, text=text + " please")  # training must not hold almost the same
    d = build(rows, GUARD, OURS)
    assert "r0005" not in {r["request_id"] for r in d.train} and "r0095" in {r["request_id"] for r in d.golden}
    assert d.report["removed"] == {"train: near copy": 1}


def test_one_person_cannot_flood_the_training_set():
    d = build([row(n, person="loud" if n % 2 and n < 120 else None) for n in range(200)], GUARD, OURS)
    loud = sum(r["user_code"] == "loud" for r in d.train)
    assert 1 <= loud <= 2 and d.report["removed"]["train: one person's share"] >= 58


def test_calls_without_a_person_are_grouped_by_run():
    rows = [row(n, person="") for n in range(40)]
    rows[39]["run_id"] = rows[0]["run_id"]
    d = build(rows, GUARD, OURS)
    assert d.report["without_a_person"] == 40 and "r0000" not in {r["request_id"] for r in d.train}


def test_the_id_follows_the_content():
    rows = [row(n) for n in range(60)]
    same = build(list(reversed(rows)), GUARD, OURS).id
    assert build(rows, GUARD, OURS).id == same
    assert build(rows, GUARD, OURS, Settings(dev=0.2)).id != same
    rows[3] = rows[3] | {"reply": rows[3]["reply"].replace("rewritten", "Rewritten")}
    assert build(rows, GUARD, OURS).id != same


def test_one_call_from_a_teacher_that_may_not_teach_stops_the_build():
    rows = [row(n) for n in range(300)]
    rows[299] |= {"model": "gemini-3.5-flash"}
    with pytest.raises(Refused, match=r"gemini-3.5-flash \(self-hosted\) answered 1 of 300 calls"):
        build(rows, GUARD, OURS)
    del rows[299]["model"]
    with pytest.raises(Refused, match="a model without a name"):
        build(rows, GUARD, OURS)


def test_the_report_says_on_what_permission_and_the_id_follows_it():
    rows = [row(n) for n in range(60)]
    ours = build(rows, GUARD, OURS)
    (used,) = ours.report["teachers"]
    assert (used["model"], used["provider"], used["policy"], used["calls"]) == (
        "openai/gpt-oss-20b",
        "self-hosted",
        "yes",
        60,
    )
    signed = Signed("synthetic", "groq", "gpt-oss-20b", "It stays inside our own app", "A. Person", "2026-12-26")
    groq = build(rows, GUARD, Teachers(TERMS, "synthetic", "groq", signed=(signed,)))
    stand_in = build(rows, GUARD, replace(OURS, really={"openai/gpt-oss-20b": "Qwen3-0.6B-Q8_0.gguf"}))
    assert groq.train == ours.train and groq.report["teachers"][0]["signed"]["signed_by"] == "A. Person"
    assert len({ours.id, groq.id, stand_in.id}) == 3
    read_again = tuple(replace(t, seen="2027-03-01") for t in TERMS)
    assert build(rows, GUARD, replace(OURS, terms=read_again)).id == ours.id


def test_shares_must_leave_a_training_set():
    with pytest.raises(ValueError):
        build([row(1)], GUARD, OURS, Settings(golden=0.7, dev=0.3))


@pytest.mark.parametrize(("d", "margin", "n"), [(0.05, 0.02, 980), (0.1, 0.03, 872), (0.2, 0.05, 628)])
def test_goldens_needed_matches_the_table_in_the_plan(d, margin, n):
    assert abs(goldens_needed(d, margin) - n) <= 1
