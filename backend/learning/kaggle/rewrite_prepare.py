# %% [markdown]
# # From recorded calls to a training set
#
# Takes what `distill-traffic` recorded and does what production does: scrub every call, put it in the trace store,
# and build a training set, a development set and goldens for DocuMind's `rewrite` step. When the agent's recording is
# there too, it also checks that none of the invented personal details typed into it is in any store.
#
# In the second round (ADR-0027) the first round's recording and its sets are attached as well. What was trained on then
# is trained on again. Its exam isn't: its questions only go on the list of what may never be trained on.
#
# All data is synthetic. Runs on a free CPU machine.

# %%
DISTILL = "main"
GOLDEN = 0.34
DEV = 0.08
REHEARSAL = False
CUT_OFF = False  # True: a recording that was cut off will do, after somebody has looked at what is missing

# %%
import json, os, subprocess, sys, time
from pathlib import Path

START = time.time()
OUT, W = Path("/kaggle/working"), Path("/tmp/w")
W.mkdir(exist_ok=True)
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"HF_HOME": "/tmp/hf"}
IN = Path("/tmp/w/in")  # the recordings of several jobs side by side
IN.mkdir(exist_ok=True)


def lines(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


SECOND = {p.parent for p in Path("/kaggle/input").rglob("about.json") if json.loads(p.read_text()).get("round") == 2}
if SECOND:
    (new,), (sets,) = SECOND, {p.parent for p in Path("/kaggle/input").rglob("golden.jsonl")}
    (old,) = {p.parent for p in Path("/kaggle/input").rglob("rewrites.jsonl")} - SECOND
    again = {r["run_id"] for r in lines(sets / "train.jsonl")}
    before, recorded = [r for r in lines(old / "rewrites.jsonl") if r["run_id"] in again], lines(new / "rewrites.jsonl")
    if len(before) != len(again) or max(r["at"] for r in before) > min(r["at"] for r in recorded):
        raise SystemExit("the first round's training set isn't all in its recording, or isn't the older one")
    print(len(before), "calls from the first round, and new ones:", len(recorded))
    (IN / "rewrites.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [*before, *recorded]))
    parts = dict.fromkeys(again, "train") | json.loads((new / "parts.json").read_text())
    (IN / "parts.json").write_text(json.dumps(parts))
    (IN / "spent.jsonl").symlink_to(sets / "golden.jsonl")
for name in ("rewrites.jsonl", "calls.jsonl", "conversations.jsonl"):
    found = [] if (IN / name).exists() else sorted(Path("/kaggle/input").rglob(name))
    print(name, found)
    if len(found) > 1:
        raise SystemExit("the same recording twice: which one is meant?")
    if found:
        (IN / name).symlink_to(found[0])
# who answered: a training set taught by a stand-in, in a rehearsal, must never be taken for the real one
abouts = [json.loads(p.read_text()) for p in Path("/kaggle/input").rglob("about.json")]
if not CUT_OFF and not all(a["finished"] for a in abouts):
    raise SystemExit("a recording was cut off. The goldens are asked last, so that is what is missing")
who = {a["model"].rpartition("/")[2] for a in abouts if a["part"] != "agent"}
if REHEARSAL and "scripted" in who:  # a made-up second round beside the real first one
    who = {"scripted"}
(TEACHER,) = who
print("teacher:", TEACHER)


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
from distill_evals.teachers import Teachers, load
from distill_learning.must_pass import frame, framed
from distill_learning.names import NameFinder
from distill_learning.recorded import events
from distill_learning.rewrite import example, is_rewrite, latest_message
from distill_learning.scrub import Scrubber

IN, OUT, REPO = Path(sys.argv[1]), Path("/kaggle/working"), Path(sys.argv[2])
golden, dev = float(sys.argv[3]), float(sys.argv[4])

# May a model learn from this one? Asked before the slow part, and again of every row when the set is built. In the
# recording job one model that we run ourselves answers to both names DocuMind may ask for.
names = dict.fromkeys(("openai/gpt-oss-20b", "rehearsal"), sys.argv[5])
teachers = Teachers(load(REPO / "config" / "teachers.json"), "synthetic", "self-hosted", names)
answered = [r for r in map(json.loads, open(IN / "rewrites.jsonl", encoding="utf-8")) if r["status"] == 200]
for used in teachers.check(r for r in answered if r["completed"] and r["request_body"]):
    print("may teach:", used["model"], used["provider"], used["source"], flush=True)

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
raw = where.read_bytes()
texts = "\n".join(r["request"] + r["reply"] for r in rows)
talks = (
    [json.loads(line) for line in open(IN / "conversations.jsonl", encoding="utf-8")]
    if (IN / "calls.jsonl").exists()
    else []
)
planted = {(kind, value) for c in talks for kind, value in c["planted"]}
sent = (IN / "calls.jsonl").read_text(encoding="utf-8") if talks else ""
typed = {(k, v) for k, v in planted if v in sent}
leaks = sorted((k, "file" if v.encode() in raw else "rows") for k, v in typed if v.encode() in raw or v in texts)
canary = {
    "planted": len(planted),
    "reached_the_gateway": len(typed),
    "by_kind": Counter(k for k, _ in typed),
    "found_in_a_store": len(leaks),
    "leaks": Counter(f"{k} in {place}" for k, place in leaks),
}
if talks:  # without the agent's recording nothing was planted, and nothing found would mean nothing
    (OUT / "canary.json").write_text(json.dumps(canary, indent=1))
print("canary:", canary if talks else "not checked, no planted details in this recording")

# the app's own words must come through the scrubber untouched, and no call may go missing on the way
sent = {}
for r in map(json.loads, open(IN / "rewrites.jsonl", encoding="utf-8")):
    if r["status"] == 200 and r["completed"] and r["request_body"]:
        sent[r["request_id"]] = json.loads(r["request_body"])["messages"][0]["content"]
own = [r for r in rows if r["request_id"] in sent and is_rewrite(r["request"])]
wording = os.path.commonprefix(list(sent.values()))  # noqa: RUF071 (letters, not folders)
words = frame(REPO / "evals" / "must_pass" / "documind-rewrite.json")
if not wording.startswith(words[0]) or not all(text.endswith(words[1]) for text in sent.values()):
    raise SystemExit("DocuMind asks in other words than the must-pass cases do")
kept = [r for r in own if framed(json.loads(r["request"])["messages"], words)]
print(f"rewrites: {len(sent)} recorded, {len(own)} came through, {len(kept)} with the app's own words intact")
if len(own) < 0.98 * len(sent) or len(kept) < 0.99 * len(own):
    raise SystemExit("the scrubber lost calls or changed the app's own words: no training set is made from this")
own, changed = kept, len(own) - len(kept)
never = [Registered.load(p) for p in (REPO / "evals" / "exclusions").glob("*.json")]
parts = None  # by time, in the shares above
if (IN / "parts.json").exists():
    parts = json.loads((IN / "parts.json").read_text())
    spent = [latest_message(json.dumps({"messages": json.loads(line)["prompt"]})) for line in open(IN / "spent.jsonl")]
    # "can you give an example?" is everybody's question
    never.append(Registered.of("the first round's exam", "golden.jsonl", [q for q in spent if len(q.split()) >= 8]))
data = build(own, Guard(never), teachers, Settings(golden=golden, dev=dev), parts)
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
report = data.report | {"id": data.id, "teacher_reply_unusable": unusable, "left_out_changed_words": changed}
(OUT / "dataset.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))

# %%
run(f"{PY} {W}/store.py {IN} {W}/distill {GOLDEN} {DEV} '{TEACHER}'")
about = json.loads((OUT / "dataset.json").read_text())
about["teacher"] = TEACHER
about["round"] = 2 if SECOND else 1
about["distill"] = run(f"git -C {W}/distill rev-parse HEAD").strip()
(OUT / "dataset.json").write_text(json.dumps(about, indent=1))
print(f"{(time.time() - START) / 60:.1f} min")
