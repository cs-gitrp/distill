"""The job that looks for a way of serving that is quick enough: it has to time what the exam and the bars time."""

import ast
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, replace
from itertools import zip_longest
from pathlib import Path
from types import SimpleNamespace

import pytest
from announce_rewrite import SERVED, STUDENTS

KAGGLE = Path(__file__).resolve().parents[2] / "learning" / "kaggle"
JOB, EXAM, PROMPT = (
    (KAGGLE / f"{n}.py").read_text("utf-8") for n in ("serve_speed", "rewrite_serve", "rewrite_prompt")
)
JOB_CODE = "\n".join(p.partition("\n")[2] for p in re.split(r"^# %%", JOB, flags=re.M)[1:] if "[markdown]" not in p)


def constant(job, name):
    return ast.literal_eval(re.search(rf"^{name} = (.+?)(?:  #.*)?$", job, re.M)[1])


def part(name, kind=ast.FunctionDef):
    """One function, class or setting of the job, as it stands there."""
    for node in ast.parse(JOB_CODE).body:
        named = getattr(node, "name", None) or (isinstance(node, ast.Assign) and ast.unparse(node.targets[0]))
        if isinstance(node, kind) and named == name:
            return ast.unparse(node)
    raise AssertionError(f"{name} is not in the job")


@pytest.fixture
def job():
    """The job's own plan: which setups there are, in which order, and what waits for what."""
    space = {"dataclass": dataclass, "replace": replace, "zip_longest": zip_longest, "AGAIN": constant(JOB, "AGAIN")}
    for name in ("TWO", "SMALLER", "FOUR_BIT", "TWO_GGUF", "SMALLER_GGUF"):
        space[name] = constant(JOB, name)
    names = ("FILES", "DRAFTS", "(Q8, Q4, SMALLER_Q8, SMALLER_Q4)", "Setup", "(EIGHT, FOUR, OTHER)", "SETUPS")
    source = [part(n, (ast.Assign, ast.ClassDef)) for n in names]
    source += [part(n) for n in ("needs", "with_best", "once_more", "work")]
    exec("\n".join(source), space)  # noqa: S102 (our own job)
    space["DRAFTS"]["llama-copy+mtp, picked on the card"] = space["DRAFTS"]["llama-copy+mtp"] + " --backend-sampling"
    return space


def test_students_are_served_in_the_way_that_was_quickest_here(job):
    """The plan names one of the setups that were timed, or the numbers would say nothing about the student."""
    assert SERVED["server"] == f"llama.cpp {constant(JOB, 'LLAMA')}" and tuple(SERVED["loads"]) == constant(
        JOB, "LOADS"
    )
    llama = JOB.partition("LLAMA_SERVER, ")[2].partition("]  # fmt: skip")[0]
    same = ["--no-cache-prompt", "--cache-ram", "0", "--ctx-checkpoints", "0"]
    assert ", ".join(f'"{x}"' for x in same) in llama and SERVED["settings"][:5] == same
    drafts = job["DRAFTS"]["llama-copy+mtp, picked on the card"].split()
    assert sorted(SERVED["settings"][5:]) == sorted(drafts)
    assert (SERVED["at_once"], SERVED["tokens_each"]) == (max(constant(JOB, "LOADS")), 1024)
    assert "str(many * 1024)" in llama and '"samplers": ["top_k"], "top_k": 1' in JOB
    assert SERVED["asks"]["samplers"] == ["top_k"] and "from distill_learning.rewrite import ASKS" in JOB
    timed = {s.weights[2] for s in job["SETUPS"] if s.server == "llama"}
    for s in STUDENTS:
        assert f"{s['model'].rpartition('/')[2]}-{SERVED['weights']}.gguf" in timed
        assert (s["model"], s["revision"]) in (job["TWO"], job["SMALLER"])


def test_it_asks_as_the_exam_does():
    """And the same questions, at the same loads, as the search for better instructions."""
    assert '"temperature": 0, "max_tokens": 400' in EXAM and '"temperature": 0, "max_tokens": 400' in JOB
    assert constant(JOB, "LOADS") == constant(PROMPT, "LOADS") and constant(JOB, "ASKED") == constant(PROMPT, "ASKED")
    assert constant(JOB, "VLLM") == constant(PROMPT, "VLLM") and constant(JOB, "LLAMA") == constant(PROMPT, "LLAMA")
    assert constant(JOB, "TWO") == constant(PROMPT, "MODEL, REVISION")


def test_limits_and_money_are_those_of_the_bars():
    """Read from the plan and worked out by the card's own function, so no number can drift apart from them."""
    assert "from make_card import costs, running_at" in JOB and 'PLAN["limits"]' in JOB
    numbers = {n.value for n in ast.walk(ast.parse(JOB_CODE)) if isinstance(n, ast.Constant)}
    assert not numbers & {0.2113, 0.1921, 31.08, 0.4, 353.3, 92.2}


def test_it_never_opens_the_goldens():
    assert "golden" not in JOB_CODE


def test_every_download_is_pinned(job):
    for setup in job["SETUPS"]:
        assert re.fullmatch(r"[0-9a-f]{40}", setup.weights[1]), setup.name
        assert (len(setup.weights) == 3) == (setup.server == "llama")
        assert setup.drafts in ("", "best", *job["DRAFTS"])


def test_what_answers_differently_is_said(job):
    """Such a student has to sit the exam in exactly that form."""
    for s in job["SETUPS"]:
        same = s.weights == job["TWO"]
        assert bool(s.changes) != same, s.name
        assert ("smaller" in s.changes) == s.name.startswith("0.8b")


def test_llama_takes_a_wrong_draft_back_for_free(job):
    """Only while a draft is no longer than --spec-draft-n-max; a longer one costs another step."""
    said = job["DRAFTS"]["llama-copy+mtp"].split()
    assert int(said[said.index("--spec-ngram-simple-size-m") + 1]) <= int(said[said.index("--spec-draft-n-max") + 1])


def test_the_best_way_of_drafting_is_chosen_among_those_that_worked(job):
    best = next(s for s in job["SETUPS"] if s.name == "0.8b-best")
    assert job["needs"](best) == ["2b-copy", "2b-mtp1", "2b-mtp2"]
    results = {
        "2b-copy": {"drafts": "copy", "p95_s": 0.3, "judged_at": 1},
        "2b-mtp1": {"drafts": "mtp-1", "p95_s": 0.1, "failed": "died with 32 in flight"},
        "2b-mtp2": {"drafts": "mtp-2", "p95_s": 0.2, "judged_at": 1},
    }
    assert job["with_best"](best, results).drafts == "mtp-2"
    with pytest.raises(RuntimeError, match="no way of drafting worked"):
        job["with_best"](best, {n: {"failed": "x"} for n in results})


def run_all(job, tried, now=0.0):
    space = job | {"RESULTS": {}, "BUSY": threading.Lock(), "save": lambda: None, "tried": tried}
    space |= {"minutes": lambda: now, "LAST": constant(JOB, "LAST"), "NO_TIME": {"failed": "no time left"}}
    space |= {"time": SimpleNamespace(sleep=lambda s: time.sleep(0.001)), "LOADS": (1,)}
    exec(part("work"), space)  # noqa: S102 (our own job)
    todo = list(job["SETUPS"])
    with ThreadPoolExecutor(2) as pool:
        for card in [pool.submit(space["work"], card, todo) for card in (0, 1)]:
            card.result(timeout=20)
    return space["RESULTS"]


def test_one_server_on_a_card_and_the_best_only_after_what_it_is_the_best_of(job):
    on_card, both = {0: 0, 1: 0}, set()

    def tried(setup, card, loads, results):
        on_card[card] += 1
        assert on_card[card] == 1 and all(n in results for n in job["needs"](setup))
        both.update(c for c in on_card if on_card[c])
        time.sleep(0.2 if setup.name in ("2b-mtp2", "2b-q4-copy-mtp-card") else 0.002)  # the others get far ahead
        on_card[card] -= 1
        return {"failed": "it has stopped"} if setup.name in ("2b", "2b-mtp1") else {"p95_s": 1.0}

    results = run_all(job, tried)
    assert set(results) == {s.name for s in job["SETUPS"]} and both == {0, 1}
    assert results["2b"] == {"failed": "it has stopped"} and results["2b-mtp2"] == {"p95_s": 1.0}


def test_nothing_begins_when_time_is_up(job):
    results = run_all(job, lambda *a: pytest.fail("begun"), now=constant(JOB, "LAST") + 0.1)
    assert {r["failed"] for r in results.values()} == {"no time left"}
    assert constant(JOB, "LAST") < constant(JOB, "END") <= 45


def test_the_numbers_to_go_by_are_taken_alone_for_both_sizes(job):
    results = {s.name: {"p95_s": 0.1 if s.name.startswith("0.8b") else 0.5, "judged_at": 1} for s in job["SETUPS"]}
    results["2b-q4"]["p95_s"] = 0.4
    results["2b-copy"] = {"p95_s": 0.01, "failed": "died later"}
    again = job["once_more"](results)
    assert again[:2] == ["2b", "2b-q4"] and "2b-copy" not in again and len(again) == len(set(again)) == 5
    assert sum(n.startswith("0.8b") for n in again) == 2


def test_a_setup_that_breaks_leaves_its_reason(job, tmp_path):
    def served(setup, card, log):
        log.write_text("CUDA out of memory", encoding="utf-8")
        raise RuntimeError("it has stopped")

    space = job | {"OUT": tmp_path, "served": served, "minutes": lambda: 1.0, "re": re}
    exec(part("tried"), space)  # noqa: S102 (our own job)
    out = space["tried"](job["SETUPS"][0], 1, (1,), {})
    assert out["failed"] == "RuntimeError: it has stopped" and out["log"] == "CUDA out of memory" and out["card"] == 1


def test_a_lost_question_is_counted_and_not_timed(job):
    space = job | {"ThreadPoolExecutor": ThreadPoolExecutor, "time": time, "accepted": lambda setup, port: 0}
    space |= {"TOKENS": {}, "PRICES": {"original": {}, "machine": {"usd_per_hour": 3.6e6}}}
    space["costs"] = lambda per_s, tokens, price, hour: {"student": hour / 3600 / per_s}

    def ask(setup, port, row, way):
        return {"failed": "500"} if row == 3 else {"seconds": row, "in": 10, "out": 4, "from_drafts": 1, "text": "x"}

    space["ask"] = ask
    exec(part("middle") + "\n" + part("timed"), space)  # noqa: S102 (our own job)
    q8 = next(s for s in job["SETUPS"] if s.name == "2b-q8")
    row, _ = space["timed"](q8, 0, [1, 2, 3, 4], lambda r: {}, 2)
    assert (row["questions"], row["failures"], row["p95_s"], row["share_from_drafts"]) == (4, 1, 4, 0.25)
    assert row["usd_for_a_million_questions"] == pytest.approx(1e9 / row["questions_per_s"])
    with pytest.raises(RuntimeError, match="every question failed"):
        space["timed"](q8, 0, [3, 3], lambda r: {}, 1)


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="the job runs on Linux")
def test_a_server_goes_with_all_it_started():
    """vLLM's engine is a process of its own, and one that stays would keep the card's memory."""
    space = {"os": os, "signal": signal, "subprocess": subprocess, "suppress": suppress}
    exec(part("stop"), space)  # noqa: S102 (our own job)
    helper = "(trap '' TERM; sleep 30) & wait"  # it doesn't listen when it is asked to go
    server = subprocess.Popen(["sh", "-c", helper], start_new_session=True, stdout=subprocess.PIPE)
    time.sleep(0.3)
    began = time.monotonic()
    space["stop"](server)
    assert server.stdout and server.stdout.read() == b""  # ends when nobody is left who could write
    assert time.monotonic() - began < 10


@pytest.fixture
def script(monkeypatch, tmp_path):
    cell = JOB.partition("# %% file: /tmp/w/script.py\n")[2].partition("\n# %%")[0]
    (tmp_path / "script_of_the_speed_job.py").write_text(cell, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    import script_of_the_speed_job

    yield script_of_the_speed_job
    del sys.modules["script_of_the_speed_job"]


def test_the_stand_in_keeps_to_length_and_words(script):
    asked = {"messages": [{"content": "Latest message: how much?\n\nReturn ONLY JSON"}], "max_tokens": 400}
    said, many, drafted = script.reply(asked, "2b")
    assert json.loads(said)["question"] == "how much?" and many > 5 and not drafted
    assert script.reply(asked | {"max_tokens": 9, "ignore_eos": True}, "2b-copy")[1:] == (9, 4)
    assert script.reply(asked | {"structured_outputs": {"choice": ["just this"]}}, "2b")[:2] == ("just this", 3)
