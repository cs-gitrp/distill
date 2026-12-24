import importlib.util
import subprocess
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git(root, *args):
    ident = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", *ident, *args], cwd=root, check=True, capture_output=True)


def test_a_moved_or_deleted_bar_is_caught(tmp_path):
    moved_bars = load("check_bars").moved_bars
    bars = tmp_path / "evals" / "bars"
    bars.mkdir(parents=True)
    git(tmp_path, "init", "-q")
    (bars / "a.json").write_text('{"bar": 3}')
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "a")
    assert moved_bars(tmp_path) == []

    (bars / "a.json").write_text('{"bar": 5}')
    git(tmp_path, "commit", "-qam", "loosen the bar")
    (bars / "b.json").write_text("{}")  # a new dated file is allowed
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "b")
    assert [p.split(":")[1].split(" since")[0] for p in moved_bars(tmp_path)] == [" changed"]

    (bars / "a.json").unlink()
    assert moved_bars(tmp_path) == ["evals/bars/a.json: deleted"]


def test_a_broken_link_is_caught(tmp_path):
    (tmp_path / "a.md").write_text("[ok](b.md#x) [web](https://x.y) [gone](c.md)")
    (tmp_path / "b.md").write_text("[top](#top)")
    assert load("check_links").broken_links(tmp_path) == ["a.md: c.md"]


def test_the_weekly_gpu_limit(tmp_path):
    problems = load("check_gpu_ledger").problems
    f = tmp_path / "l.csv"
    head = "date_utc,week,kernel,purpose,accelerator,gpu_hours,status,note\n"
    row = "2026-12-24,2026-W52,k,p,T4,{},complete,\n"
    f.write_text(head + row.format(6) * 2)
    assert problems(f) == []
    f.write_text(head + row.format(6) * 2 + row.format(0.1))
    assert problems(f) == ["2026-W52: 12.10 GPU-hours, limit 12"]
