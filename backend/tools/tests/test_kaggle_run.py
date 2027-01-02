import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("kaggle_run", BACKEND / "tools" / "kaggle_run.py")
kaggle_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kaggle_run)

JOB = "# %% [markdown]\n# # Title\n# text\n\n# %%\nSTEPS = 200\n\n# %% file: a.py\nprint(1)\n"


def test_a_job_becomes_text_code_and_file_cells():
    cells = kaggle_run.notebook(JOB)["cells"]
    assert [c["cell_type"] for c in cells] == ["markdown", "code", "code"]
    assert cells[0]["source"] == "# Title\ntext"
    assert cells[2]["source"] == "%%writefile a.py\nprint(1)"


def test_a_setting_replaces_exactly_one_line():
    assert "STEPS = 3\n" in kaggle_run.with_settings(JOB, ["STEPS=3"])
    assert r"STEPS = '\1'" in kaggle_run.with_settings(JOB, [r"STEPS='\1'"])
    assert "STEPS = 'd5656b4'\n" in kaggle_run.with_settings(JOB, ["STEPS=d5656b4"])
    with pytest.raises(SystemExit, match="found 0"):
        kaggle_run.with_settings(JOB, ["MISSING=1"])


def test_a_file_goes_along_byte_for_byte(tmp_path):
    mine = tmp_path / "dev-hosted-1.jsonl"
    mine.write_bytes('{"text": "क्या \\u2028 \'\'\' \u2028"}\r\n\n'.encode())
    source = kaggle_run.carrying([str(mine)], JOB, where=str(tmp_path / "given"))
    cells = kaggle_run.notebook(source)["cells"]
    assert [c["cell_type"] for c in cells] == ["code", "markdown", "code", "code"]
    exec(cells[0]["source"], {})  # noqa: S102 (our own cell)
    assert (tmp_path / "given" / mine.name).read_bytes() == mine.read_bytes()
    assert kaggle_run.carrying([], JOB) == JOB
    with pytest.raises(SystemExit, match="same name"):
        kaggle_run.carrying([str(mine), str(mine)], JOB)
    score = (BACKEND / "learning" / "kaggle" / "rewrite_score.py").read_text(encoding="utf-8")
    assert 'Path("/tmp/w")' in score and 'W / "given"' in score and kaggle_run.GIVEN.endswith("/w/given")


@pytest.mark.parametrize("job", sorted((BACKEND / "learning" / "kaggle").glob("*.py")), ids=lambda p: p.stem)
def test_every_cell_of_every_job_compiles(job):
    for part in re.split(r"^# %%", job.read_text(encoding="utf-8"), flags=re.M)[1:]:
        head, _, body = part.partition("\n")
        if "[markdown]" not in head:
            compile(body, head.strip() or "cell", "exec")


@pytest.mark.parametrize("job", sorted((BACKEND / "learning" / "kaggle").glob("*.py")), ids=lambda p: p.stem)
def test_every_file_a_job_writes_stands_on_its_own(job, tmp_path):
    """Such a file runs as its own process, so an import in another cell does not help it."""
    parts = re.split(r"^# %%", job.read_text(encoding="utf-8"), flags=re.M)[1:]
    files = [p.partition("\n") for p in parts if p.startswith(" file:")]
    for i, (_, _, body) in enumerate(files):
        (tmp_path / f"f{i}.py").write_text(body, encoding="utf-8")
    command = [sys.executable, "-m", "ruff", "check", "--isolated", "--select", "F821", str(tmp_path)]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout


DOCUMIND = {
    "conversation.py": """
from types import SimpleNamespace as N
CONDENSE_PROMPT = "c" * 60
def prepare_turn(typed, before):
    return N(search=typed, reasoning=False, language="en")
""",
    "llm_router.py": """
from dataclasses import dataclass
@dataclass
class P:
    base_url: str
PROVIDERS = {"groq": P("")}
complete = None
""",
    "retrieval.py": """
def retrieve_hybrid(source, search, top_k):
    return [{"chunk": len(search)}]
""",
}


def test_a_search_that_runs_out_of_time_ends_well_and_the_next_one_goes_on(tmp_path):
    """Kaggle throws a job out after 12 hours, and no other job may attach what it had found by then."""
    job = (BACKEND / "learning" / "kaggle" / "rewrite_score.py").read_text(encoding="utf-8")
    cell = job.split("# %% file: /tmp/w/search.py\n")[1].split("\n# %%")[0]
    here = tmp_path.as_posix()
    (tmp_path / "search.py").write_text(
        cell.replace("/tmp/w", here).replace("/kaggle/working", here),  # noqa: S108
        encoding="utf-8",
    )
    (tmp_path / "services").mkdir()
    for name, text in ({"__init__.py": ""} | DOCUMIND).items():
        (tmp_path / "services" / name).write_text(text, encoding="utf-8")
    asks = [{"id": str(i), "source": "a", "typed": "q" * i, "before": [], "replies": {"raw": ""}} for i in range(1, 9)]
    (tmp_path / "asks.jsonl").write_text("".join(json.dumps(a) + "\n" for a in asks), encoding="utf-8")
    found, before = tmp_path / "found.jsonl", tmp_path / "before.jsonl"

    def search(stop_at):
        env = os.environ | {"SCORED_WITH": "d", "STOP_AT": str(stop_at)}
        subprocess.run([sys.executable, "search.py"], cwd=tmp_path, env=env, check=True, capture_output=True)
        return [json.loads(line) for line in found.read_text(encoding="utf-8").splitlines()]

    whole = search(time.time() + 600)
    assert [(r["id"], r["who"]["raw"]["found"]) for r in whole] == [(a["id"], [int(a["id"])]) for a in asks]
    before.write_text("".join(json.dumps(r) + "\n" for r in whole[:5]) + '{"id": "6", "who', encoding="utf-8")
    assert search(0) == whole[:5]
    assert search(time.time() + 600) == whole


def test_what_is_pulled_replaces_what_was_there_and_nothing_is_lost_when_it_fails(tmp_path, monkeypatch):
    old = tmp_path / "job" / "output" / "golden-scores.jsonl"
    old.parent.mkdir(parents=True)
    old.write_text("of another model")
    monkeypatch.setattr(kaggle_run, "OUT", tmp_path)
    monkeypatch.setattr(kaggle_run, "kaggle", lambda *a: "403")
    a = argparse.Namespace(name="job", only=None)
    with pytest.raises(SystemExit, match="nothing was downloaded"):
        kaggle_run.pull(a)
    assert old.exists()
    monkeypatch.setattr(kaggle_run, "kaggle", lambda *a: (Path(a[4]) / "exam.json").write_text("new") and "ok")
    kaggle_run.pull(a)
    assert [p.name for p in old.parent.iterdir()] == ["exam.json"]


def test_the_words_a_person_left_out_are_told_from_those_they_typed():
    """They are what the follow-up rewriter is for, so their loss is counted apart (rewrite_sft.py)."""
    job = (BACKEND / "learning" / "kaggle" / "rewrite_sft.py").read_text(encoding="utf-8")
    code = job[job.index("WORD = re.compile") : job.index("class Trainer(")]
    reply = ["Is", " the", " car", "pet", " wet", " in", " flat", " 12", "?", "\n", "no", "<end>"]

    class Tok:
        def decode(self, ids):
            return "".join(reply[i] for i in ids)

    space = {"re": re, "tok": Tok()}
    exec(code, space)  # noqa: S102 (our own job)
    prompt = "Chat: The carpet of flat 12 is old. Is it?\nLatest message: is it wet?\n\nReturn ONLY JSON"
    labels = [-100, -100, *range(len(reply))]
    what = space["kinds"](prompt, labels, labels)
    assert [what[i + 2] for i in range(len(reply))] == (
        ["typed", "other", "filled_in", "filled_in", "typed", "other", "filled_in", "filled_in"] + ["other"] * 4
    )
