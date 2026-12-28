"""Run a job on Kaggle as a readable notebook, and log GPU time.

    python tools/kaggle_run.py push  learning/kaggle/<job>.py [--gpu] [--name N] [--set KEY=VALUE] [--from KERNEL]
                                     [--with FILE]
    python tools/kaggle_run.py wait  <name> [--poll 30]
    python tools/kaggle_run.py pull  <name>
    python tools/kaggle_run.py log   <name> --purpose TEXT --hours H --status complete

A job is a Python file split by `# %%` lines. `# %% [markdown]` starts a text cell, `# %% file: x.py` a cell that writes
that file on Kaggle. `--set` replaces the value of a top-level `KEY = ...` line, because Kaggle does not pass on our
environment; a word that isn't Python becomes text. `--from` attaches what another job left behind, `--with` puts a
small file from here into the notebook itself, for jobs that look in `/tmp/w/given`. GPU jobs always ask for the T4 by
name: the default maps to a retired card and can queue for hours.
"""

from __future__ import annotations

import argparse
import ast
import base64
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / ".kaggle-out"
OWNER = os.environ.get("KAGGLE_OWNER", "chandan294")
ACCELERATOR = "NvidiaTeslaT4"
GIVEN = "/tmp/w/given"  # noqa: S108 (on Kaggle)


def notebook(source: str) -> dict[str, Any]:
    cells: list[dict[str, Any]] = []
    for part in re.split(r"^# %%", source, flags=re.M)[1:]:
        head, _, body = part.partition("\n")
        head, body = head.strip(), body.strip("\n")
        if head == "[markdown]":
            text = "\n".join(re.sub(r"^# ?", "", line) for line in body.splitlines())
            cells.append({"cell_type": "markdown", "metadata": {}, "source": text})
            continue
        if head.startswith("file:"):
            body = f"%%writefile {head.removeprefix('file:').strip()}\n{body}"
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": body})
    if not any(c["cell_type"] == "code" and c["source"].strip() for c in cells):  # it would run, and do nothing
        raise SystemExit("this job has no code: each cell starts with a line `# %%`, with two percent signs")
    kernel = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return {"cells": cells, "metadata": {"kernelspec": kernel}, "nbformat": 4, "nbformat_minor": 4}


def with_settings(source: str, settings: list[str]) -> str:
    for item in settings:
        key, value = item.split("=", 1)
        line = re.compile(rf"^{re.escape(key)} = .*$", re.M)
        n = len(line.findall(source))
        if n != 1:
            raise SystemExit(f"--set {key}: expected one `{key} = ...` line in the job, found {n}")
        try:
            ast.literal_eval(value)
        except (ValueError, SyntaxError):
            value = repr(value)  # a bare word is text: DISTILL=abc123
        source = line.sub(f"{key} = {value}".replace("\\", r"\\"), source)
    return source


def carrying(files: list[str], source: str, where: str = GIVEN) -> str:
    """The job with these files in a first cell, byte for byte: scores name the answers they are of by their hash."""
    if not files:
        return source
    held = {Path(f).name: base64.b64encode(Path(f).read_bytes()).decode() for f in files}
    if len(held) != len(files):
        raise SystemExit("--with: two files of the same name")
    cell = f"import base64, pathlib\n\nfolder = pathlib.Path({where!r})\nfolder.mkdir(parents=True, exist_ok=True)\n"
    cell += "".join(f"(folder / {name!r}).write_bytes(base64.b64decode({text!r}))\n" for name, text in held.items())
    return f"# %%\n{cell}\n{source}"


def kaggle(*args: str) -> str:
    env = {**os.environ, "PYTHONUTF8": "1"}
    exe = os.environ.get("KAGGLE_EXE", "E:/chandan/.tools/trainenv/Scripts/kaggle.exe")
    r = subprocess.run([exe, *args], capture_output=True, text=True, encoding="utf-8", env=env, check=False)
    return "\n".join(x for x in (r.stdout + r.stderr).splitlines() if "outdated `kaggle`" not in x)


def push(a: argparse.Namespace) -> None:
    name = a.name or "distill-" + Path(a.job).stem.replace("_", "-")
    folder = OUT / name / "push"
    folder.mkdir(parents=True, exist_ok=True)
    source = carrying(a.given, with_settings(Path(a.job).read_text(encoding="utf-8"), a.set))
    (folder / "job.ipynb").write_text(json.dumps(notebook(source), indent=1), encoding="utf-8")
    meta = {
        "id": f"{OWNER}/{name}",
        "title": name,
        "code_file": "job.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": a.gpu,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [f"{OWNER}/{k}" for k in a.source],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    extra = ["--accelerator", ACCELERATOR] if a.gpu else []
    reply = kaggle("kernels", "push", "-p", str(folder), "-t", str(a.timeout or (7200 if a.gpu else 43200)), *extra)
    print(reply)
    if "successfully pushed" not in reply.lower():
        sys.exit("push failed")


def wait(a: argparse.Namespace) -> None:
    seen = ""
    started = time.monotonic()
    while True:
        reply = kaggle("kernels", "status", f"{OWNER}/{a.name}")
        found = re.search(r"KernelWorkerStatus\.(\w+)", reply)
        status = found[1] if found else reply.strip()[-200:]
        if status != seen:
            print(f"{(time.monotonic() - started) / 60:5.1f} min  {status}", flush=True)
            seen = status
        if status in {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"}:
            sys.exit(status != "COMPLETE")
        time.sleep(a.poll)


def pull(a: argparse.Namespace) -> None:
    """Replaces what an earlier run left here: an old file among new ones looks like a result."""
    folder, fresh = OUT / a.name / "output", OUT / a.name / "fresh"
    shutil.rmtree(fresh, ignore_errors=True)
    fresh.mkdir(parents=True)
    pattern = ["--file-pattern", a.only] if a.only else []
    print(kaggle("kernels", "output", f"{OWNER}/{a.name}", "-p", str(fresh), "-o", *pattern))
    if not any(fresh.iterdir()):
        sys.exit("nothing was downloaded; what was there before is untouched")
    shutil.rmtree(folder, ignore_errors=True)
    fresh.rename(folder)


def log(a: argparse.Namespace) -> None:
    now = datetime.now(UTC).date()
    year, week, _ = now.isocalendar()
    machine = "T4 x2" if a.hours else "none"
    row = [now.isoformat(), f"{year}-W{week:02d}", a.name, a.purpose, machine, f"{a.hours:.2f}", a.status, a.note]
    with (ROOT / "results" / "gpu-ledger.csv").open("a", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerow(row)
    print(row)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(required=True)
    s = sub.add_parser("push")
    s.add_argument("job")
    s.add_argument("--gpu", action="store_true")
    s.add_argument("--name")
    s.add_argument("--set", action="append", default=[])
    s.add_argument("--from", dest="source", action="append", default=[])
    s.add_argument("--with", dest="given", action="append", default=[])
    s.add_argument("--timeout", type=int, help="seconds; 2 hours with a card, 12 without: those cost nothing")
    s.set_defaults(run=push)
    s = sub.add_parser("wait")
    s.add_argument("name")
    s.add_argument("--poll", type=int, default=30)
    s.set_defaults(run=wait)
    s = sub.add_parser("pull")
    s.add_argument("name")
    s.add_argument("--only", help="regular expression on file names")
    s.set_defaults(run=pull)
    s = sub.add_parser("log")
    s.add_argument("name")
    s.add_argument("--purpose", required=True)
    s.add_argument("--hours", type=float, required=True, help="of the cards; 0 for a run without any")
    s.add_argument("--status", required=True, choices=["complete", "error", "cancelled"])
    s.add_argument("--note", default="")
    s.set_defaults(run=log)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
