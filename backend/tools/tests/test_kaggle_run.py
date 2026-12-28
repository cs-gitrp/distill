import argparse
import importlib.util
import re
import subprocess
import sys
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


@pytest.mark.parametrize("job", ["", "print(1)\n", "# %\nprint(1)\n", "# %% [markdown]\n# Only words.\n", "# %%\n\n"])
def test_a_job_that_would_do_nothing_is_not_sent(job):
    with pytest.raises(SystemExit, match="no code"):
        kaggle_run.notebook(job)
