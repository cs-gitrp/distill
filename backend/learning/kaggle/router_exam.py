# %% [markdown]
# # The router's one exam (ADR-0029)
#
# On a processor: a small model answers first, and a table of doubt decides which answers the original gives after all.
# The jobs are cut from LLMRouterBench's archive, which `router_jobs.py` reads as it comes and checks by its sha256.
# `PART` is `practice`, `exam` or `rehearsal`, which is made up in the exam's shapes. The exam's bars are in
# `evals/bars/2026-12-29-phase4-s4-router.json`.

# %%
DISTILL = "main"
PART = "practice"
SEED = 0

# %%
import os, subprocess, sys

W, OUT = "/tmp/w", "/kaggle/working"
ARCHIVE = "https://huggingface.co/datasets/NPULH/LLMRouterBench/resolve/b95870f9e60c589e82f7972c91ffa8de9ca89f85/bench-release.tar.gz"
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"PYTHONUNBUFFERED": "1"}


def run(cmd):
    print("$", cmd[:240], flush=True)
    p = subprocess.Popen(
        ["bash", "-c", f"set -o pipefail; {cmd}"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV
    )
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise SystemExit(f"stopped with {p.returncode}")


run(f"{sys.executable} -m pip install -q uv && mkdir -p {W}")
run(
    f"git clone -q https://github.com/cs-gitrp/distill {W}/distill && cd {W}/distill && git checkout -q {DISTILL} && "
    "cd backend && uv sync -q --frozen --python 3.12"
)

# %%
PYTHON = f"cd {W}/distill/backend && .venv/bin/python"
jobs = f"curl -sSfL --retry 3 {ARCHIVE} | (cd {W}/distill/backend && .venv/bin/python -I tools/router_jobs.py {W}/jobs)"
if PART == "rehearsal":
    jobs = f"{PYTHON} tools/router_rehearsal.py {W}/jobs/rehearsal"
run(jobs)
without = f"--without {W}/jobs/practice" if PART == "exam" else ""
run(f"{PYTHON} tools/measure_router.py {W}/jobs/{PART} {OUT}/router-{PART}.json --seed {SEED} {without}")
