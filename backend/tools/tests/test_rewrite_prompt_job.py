"""What the job that searches for better instructions has in common with the plan and with the job that scores."""

import ast
import json
import re
import sys
from pathlib import Path

import announce_rungs
import pytest

KAGGLE = Path(__file__).resolve().parents[2] / "learning" / "kaggle"
JOB, SCORE = ((KAGGLE / f"{name}.py").read_text(encoding="utf-8") for name in ("rewrite_prompt", "rewrite_score"))


def file_in(job, name):
    return job.partition(f"# %% file: /tmp/w/{name}\n")[2].partition("\n# %%")[0]


def constant(job, name):
    return ast.literal_eval(re.search(rf"^{name} = (.+?)(?:  #.*)?$", job, re.M)[1])


def test_it_searches_as_announced():
    plan = announce_rungs.SEARCH
    assert constant(JOB, "BUDGET") == plan["questions_asked_at_most"] and constant(JOB, "BATCH") == plan["at_a_time"]
    assert constant(JOB, "CHOOSE") == plan["choosing_questions"] and constant(JOB, "SEED") == plan["seed"]
    assert constant(JOB, "FINALISTS") == plan["finalists"] and f"gepa {constant(JOB, 'GEPA')}" == plan["library"]
    assert constant(JOB, "MINUTES") == plan["minutes_at_most"] and not constant(JOB, "REHEARSAL")
    assert (
        constant(JOB, "ENOUGH") == plan["questions_with_notes"]
        and constant(JOB, "MODEL, REVISION")[0] in plan["small_model"]
    )


def test_it_searches_with_the_same_code_as_the_scores():
    def documind(cell):
        (f,) = (n for n in ast.parse(cell).body if isinstance(n, ast.FunctionDef) and n.name == "documind")
        return ast.dump(f)

    assert documind(file_in(JOB, "look.py")) == documind(file_in(SCORE, "search.py"))
    assert file_in(JOB, "index.py").strip() == file_in(SCORE, "index.py").strip()
    assert constant(JOB, "DOCUMIND") == constant(SCORE, "DOCUMIND") and constant(JOB, "LLAMA") == constant(
        SCORE, "LLAMA"
    )


def test_the_missing_notes_are_asked_for_as_in_the_recording():
    """The same model, and the same settings: a note from another way of asking would be another exam."""
    recording = (KAGGLE / "documind_traffic.py").read_text(encoding="utf-8")
    for setting in ('"temperature": 0.9', '"max_tokens": 1000', '"reasoning_effort": "low"'):
        assert setting in recording and setting in JOB
    assert constant(JOB, "LLAMA") == constant(recording, "LLAMA")


def test_it_leaves_time_to_write_down_what_it_measured():
    """Kaggle stops it after two hours, and then nothing that counts is left."""
    assert constant(JOB, "MINUTES") < constant(JOB, "LAST") <= 110
    last = JOB.partition("def speed(name):")[2].partition("\ndef ")[0]
    assert "LAST * 60" in last and '"loads_asked": LOADS' in JOB


def test_it_never_opens_the_goldens():
    code = "\n".join(p.partition("\n")[2] for p in re.split(r"^# %%", JOB, flags=re.M)[1:] if "[markdown]" not in p)
    assert "golden" not in code


@pytest.fixture
def script(monkeypatch, tmp_path):
    (tmp_path / "script_of_the_job.py").write_text(file_in(JOB, "script.py"), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    import script_of_the_job

    yield script_of_the_job
    del sys.modules["script_of_the_job"]


def test_the_stand_ins_do_what_the_check_relies_on(script):
    asked = (
        "You improve the opening. This is the opening now:\n```\nRewrite.\n```\n## The chat\nuser: how much is it?\n"
    )
    first, second = script.write(asked), script.write(asked)
    noted = script.note("A person is chatting\n<<<\n" + "word " * 40 + "\n>>>\n\nThe last message: how much?")
    assert json.loads(noted) == {"means": "how much?", "found_in": " ".join(["word"] * 15)}
    assert "how much is it?" in first and "Name the thing" in second and second.count("```") == 2
    chat = "user: pets?\n\nLatest message: how much?\n\nReturn ONLY JSON"
    assert json.loads(script.rewrite("Rewrite.\n" + chat))["question"] == "What about it?"
    assert json.loads(script.rewrite("Name the thing.\n" + chat))["question"] == "how much?"
