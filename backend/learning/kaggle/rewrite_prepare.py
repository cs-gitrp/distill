# %% [markdown]
# # From recorded calls to a training set
#
# Takes what `distill-traffic` recorded and does what production does: scrub every call, put it in the trace store,
# and build a training set, a development set and goldens for DocuMind's `rewrite` step. It also checks that none of
# the invented personal details typed into the conversations is in any store.
#
# All data is synthetic. Runs on a free CPU machine.

# %%
DISTILL = "main"
SOURCE = "distill-traffic"
GOLDEN = 0.3

# %%
import os, subprocess, sys, time
from pathlib import Path

START = time.time()
OUT, W = Path("/kaggle/working"), Path("/tmp/w")
W.mkdir(exist_ok=True)
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"HF_HOME": "/tmp/hf"}
found = [p.parent for p in Path("/kaggle/input").rglob("rewrites.jsonl")]
print(found, [p.name for p in found[0].iterdir()])
IN = found[0]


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

# %% [markdown]
# ## Scrub, store, build

# %% file: /tmp/w/store.py
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

from distill_core.store import TraceStore
from distill_evals.contamination import Guard, Registered
from distill_evals.datasets import Settings, build
from distill_learning.names import NameFinder
from distill_learning.recorded import events
from distill_learning.rewrite import example, is_rewrite
from distill_learning.scrub import Scrubber

IN, OUT, REPO, golden = Path(sys.argv[1]), Path("/kaggle/working"), Path(sys.argv[2]), float(sys.argv[3])
where = OUT / "traces.duckdb"
where.unlink(missing_ok=True)
store = TraceStore(where, Scrubber(NameFinder(), os.urandom(32)), source="synthetic")
t = time.time()
for name in ("calls.jsonl", "rewrites.jsonl"):
    batch = list(events(IN / name)) if (IN / name).exists() else []
    for i in range(0, len(batch), 50):
        store.write(batch[i : i + 50])
    print(name, len(batch), "calls,", round(time.time() - t), "s", flush=True)
rows = store.training_rows("synthetic")
print("calls with usable text:", len(rows), Counter(r["task"] for r in rows))

# planted details: in the store's own file, and in everything a training set could be made from
store.close()
talks = [json.loads(line) for line in open(IN / "conversations.jsonl", encoding="utf-8")]
planted = {(kind, value) for c in talks for kind, value in c["planted"]}
sent = (IN / "calls.jsonl").read_text(encoding="utf-8")
typed = {(k, v) for k, v in planted if v in sent}
raw = where.read_bytes()
texts = "\n".join(r["request"] + r["reply"] for r in rows)
leaks = sorted((k, "file" if v.encode() in raw else "rows") for k, v in typed if v.encode() in raw or v in texts)
canary = {
    "planted": len(planted),
    "reached_the_gateway": len(typed),
    "by_kind": Counter(k for k, _ in typed),
    "found_in_a_store": len(leaks),
    "leaks": Counter(f"{k} in {place}" for k, place in leaks),
}
(OUT / "canary.json").write_text(json.dumps(canary, indent=1))
print("canary:", canary)

own = [r for r in rows if str(r["run_id"]).startswith("d") and is_rewrite(r["request"])]

# the app's own words must come through the scrubber untouched, and no call may go missing on the way
sent = {}
for r in map(json.loads, open(IN / "rewrites.jsonl", encoding="utf-8")):
    if r["status"] == 200 and r["completed"] and r["request_body"]:
        sent[r["request_id"]] = json.loads(r["request_body"])["messages"][0]["content"]
wording = os.path.commonprefix(list(sent.values()))  # noqa: RUF071 (letters, not folders)
kept = sum(json.loads(r["request"])["messages"][0]["content"].startswith(wording) for r in own)
print(f"rewrites: {len(sent)} recorded, {len(own)} came through, {kept} with the app's {len(wording)} letters intact")
if len(wording) < 200 or len(own) < 0.98 * len(sent) or kept < 0.99 * len(own):
    raise SystemExit("the scrubber lost calls or changed the app's own words: no training set is made from this")
guard = Guard([Registered.load(p) for p in (REPO / "evals" / "exclusions").glob("*.json")])
data = build(own, guard, Settings(golden=golden))
unusable = Counter()
for part in ("train", "dev", "golden"):
    made = []
    for r in getattr(data, part):
        e = example(r)
        unusable[part] += e is None
        # a golden or development question stays even if the teacher failed on it: that is part of its score
        e = e or {"request_id": r["request_id"], "run_id": r["run_id"], "prompt": json.loads(r["request"])["messages"]}
        if "completion" in e or part != "train":
            made.append(e | {"reply": r["reply"]} if part != "train" else e)
    with open(OUT / f"{part}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in made)
    print(part, len(made))
report = data.report | {"id": data.id, "teacher_reply_unusable": unusable}
(OUT / "dataset.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))

# %%
run(f"{PY} {W}/store.py {IN} {W}/distill {GOLDEN}")
print(f"{(time.time() - START) / 60:.1f} min")
