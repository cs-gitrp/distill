# %% [markdown]
# # The agent's recorded calls, through the scrubber and into the store
#
# Takes what `distill-agent` recorded and does what production does with it: every call goes through the scrubber into
# the trace store. Then it looks for each invented personal detail that somebody typed (bar C4.canary: none may be in
# any store), and writes out the clean texts, for the miner's score and for the screens that show jobs and runs.
#
# All data is synthetic. Runs on a free CPU machine.

# %%
DISTILL = "main"
MOST = 0  # calls; 0 is all of them

# %%
import json, os, subprocess, sys, time
from pathlib import Path

START = time.time()
OUT, W = Path("/kaggle/working"), Path("/tmp/w")
W.mkdir(exist_ok=True)
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"}
(CALLS,) = Path("/kaggle/input").rglob("calls.jsonl")
about = json.loads((CALLS.parent / "about.json").read_text())
print(about)
if about["part"] != "agent" or not about["finished"]:
    raise SystemExit("this is not a finished recording of the agent")


def run(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV)
    print(f"$ {cmd[:150]}\n{r.stdout[-6000:]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode:
        raise SystemExit("stopped")
    return r.stdout


run(f"{sys.executable} -m pip install -q uv")
run(
    f"git clone -q https://github.com/cs-gitrp/distill {W}/distill && cd {W}/distill && git checkout -q {DISTILL} && "
    "cd backend && uv sync -q --frozen --python 3.12 && "
    "uv pip install -q -p .venv/bin/python --torch-backend cpu torch gliner==0.2.31 tiktoken protobuf"
)
PY = f"{W}/distill/backend/.venv/bin/python"

# %% file: /tmp/w/store.py
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

from distill_core.store import TraceStore
from distill_learning.names import NameFinder
from distill_learning.recorded import events
from distill_learning.scrub import Scrubber

IN, OUT, most = Path(sys.argv[1]), Path("/kaggle/working"), int(sys.argv[2])
batch = sorted(events(IN / "calls.jsonl"), key=lambda e: e.at)[: most or None]
where = OUT / "traces.duckdb"
where.unlink(missing_ok=True)
scrub, texts = Scrubber(NameFinder(), os.urandom(32)), []


def kept(run, request, reply):
    """What the store is given, side by side with the call it came from."""
    sides = scrub(run, request, reply)
    texts.append(None if sides is None else [{"display": s.display, "train": s.train, "tags": s.tags} for s in sides])
    return sides


store, t = TraceStore(where, kept, source="synthetic"), time.time()
with open(OUT / "texts.jsonl", "w", encoding="utf-8") as f:
    for i, e in enumerate(batch, 1):
        texts.clear()
        store.write([e])
        sides = texts[0] if texts else None
        f.write(json.dumps({"request_id": e.request_id, "sides": sides}, ensure_ascii=False) + "\n")
        if i % 100 == 0:
            print(i, "calls,", round(time.time() - t), "s", flush=True)
tenant = batch[0].tenant
rows = store.training_rows(tenant)
print("calls:", store.count(tenant), "| with text:", len(rows), dict(Counter(r["task"] for r in rows)))
store.close()

# typed by somebody and sent to the gateway: it must be nowhere in the store's own file, nor in what anybody is given
raw = where.read_bytes()
clean = (OUT / "texts.jsonl").read_text(encoding="utf-8")
planted = {
    (k, v) for line in open(IN / "conversations.jsonl", encoding="utf-8") for k, v in json.loads(line)["planted"]
}
sent = "\n".join(e.request_body.decode() for e in batch if e.request_body)


def as_json(v):
    return json.dumps(v, ensure_ascii=False)[1:-1]


def packed(text):
    return re.sub(r"[\s-]", "", text)


typed = {(k, v) for k, v in planted if v in sent or as_json(v) in sent or json.dumps(v)[1:-1] in sent}
leaks = Counter()
for k, v in typed:
    for place, there in (
        ("the store's file", v.encode() in raw),
        ("the clean texts", v in clean or as_json(v) in clean),
    ):
        leaks[f"{k} in {place}"] += there
canary = {
    "planted": len(planted),
    "reached_the_gateway": len(typed),
    "by_kind": Counter(k for k, _ in typed),
    "found_in_a_store": sum(leaks.values()),
    "leaks": {k: n for k, n in leaks.items() if n},
    # beyond the bar: the same number with other spaces or dashes than the person typed
    "spaced_another_way": Counter(k for k, v in typed if sum(map(str.isdigit, v)) >= 8 and packed(v) in packed(clean)),
}
(OUT / "canary.json").write_text(json.dumps(canary, indent=1))
print("canary:", json.dumps(canary, indent=1))

# %%
run(f"{PY} {W}/store.py {CALLS.parent} {MOST}")
about |= {
    "stored_with": run(f"git -C {W}/distill rev-parse HEAD").strip(),
    "minutes": round((time.time() - START) / 60, 1),
}
(OUT / "stored.json").write_text(json.dumps(about, indent=1))
print(about)
