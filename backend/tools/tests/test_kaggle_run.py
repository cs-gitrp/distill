import importlib.util
import re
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
    with pytest.raises(SystemExit, match="found 0"):
        kaggle_run.with_settings(JOB, ["MISSING=1"])


@pytest.mark.parametrize("job", sorted((BACKEND / "learning" / "kaggle").glob("*.py")), ids=lambda p: p.stem)
def test_every_cell_of_every_job_compiles(job):
    for part in re.split(r"^# %%", job.read_text(encoding="utf-8"), flags=re.M)[1:]:
        head, _, body = part.partition("\n")
        if "[markdown]" not in head:
            compile(body, head.strip() or "cell", "exec")
