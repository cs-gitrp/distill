# %% [markdown]
# # Run one of the repo's own tools
#
# For measurements that need a quiet machine and the model that finds names, which our own computer has no room for.
# `TOOL` is the file in `backend/tools` and what it is called with; what it writes to `OUT` is the result.

# %%
DISTILL = "main"
TOOL = "measure_shadow.py OUT/shadow.json"

# %%
import os, subprocess, sys

W, OUT = "/tmp/w", "/kaggle/working"
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"}


def run(cmd):
    print("$", cmd[:200], flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise SystemExit(f"stopped with {p.returncode}")


run(f"{sys.executable} -m pip install -q uv && mkdir -p {W}")
run(
    f"git clone -q https://github.com/cs-gitrp/distill {W}/distill && cd {W}/distill && git checkout -q {DISTILL} && "
    "cd backend && uv sync -q --frozen --python 3.12 && "
    "uv pip install -q -p .venv/bin/python --torch-backend cpu torch gliner==0.2.31 tiktoken protobuf"
)
run(f"cd {W}/distill/backend && .venv/bin/python tools/{TOOL.replace('OUT', OUT)}")
