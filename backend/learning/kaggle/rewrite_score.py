# %% [markdown]
# # How well do the rewrites search?
#
# DocuMind rewrites a follow-up so that its search can find the answer. So each model's rewrite goes to DocuMind's own
# search, on the real documents, and it counts when one of the 5 results comes from the part of the document the
# conversation was about. The raw follow-up and the teacher's rewrite get the same treatment.
#
# `PART` is `dev`, or `golden`: goldens are read once for each candidate, after the plan is in the ledger. All data is
# synthetic. Runs on a free CPU machine.

# %%
DISTILL = "main"
DOCUMIND = "304672c"
PART = "dev"

# %%
import json, os, shutil, subprocess, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

START = time.time()
OUT, W = Path("/kaggle/working"), Path("/tmp/w")
W.mkdir(exist_ok=True)
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"HF_HOME": "/tmp/hf"}
FILES = [p for p in Path("/kaggle/input").rglob("*") if p.is_file()]
TALKS = next(p for p in FILES if p.name == "dialogues.jsonl")
ROWS = next(p for p in FILES if p.name == f"{PART}.jsonl")
MODELS = {p.stem.removeprefix(f"{PART}-"): p for p in FILES if p.name.startswith(f"{PART}-") and p.suffix == ".jsonl"}
print(TALKS, ROWS, MODELS)


def run(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV)
    print(f"$ {cmd[:150]}\n{r.stdout[-3000:]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode:
        raise SystemExit("stopped")


run(f"{sys.executable} -m pip install -q uv")
GH = "https://github.com/cs-gitrp"
jobs = [
    f"git clone -q {GH}/distill {W}/distill && cd {W}/distill && git checkout -q {DISTILL}",
    f"git clone -q {GH}/documind-backend {W}/documind && cd {W}/documind && git checkout -q {DOCUMIND} "
    f"&& uv venv -q -p 3.11 {W}/dm && uv pip install -q -p {W}/dm/bin/python -r requirements.txt",
]
with ThreadPoolExecutor(2) as pool:
    list(pool.map(run, jobs))

# %% [markdown]
# ## DocuMind's index and search

# %% file: /tmp/w/index.py
"""Indexes each document the way an upload does."""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.getcwd())


def one(name):
    from services import ingestion

    ingestion.run_ingestion(f"/tmp/w/docs/{name}.pdf", "pdf", name)
    return name


if __name__ == "__main__":
    names = json.load(open("/tmp/w/names.json"))
    with ProcessPoolExecutor(2) as pool:
        print(list(pool.map(one, names)))

# %% file: /tmp/w/search.py
"""For each question in the file, the text of the 5 results DocuMind's search gives."""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.getcwd())


def one(row):
    from services.conversation import search_text, wants_reasoning
    from services.retrieval import retrieve_hybrid

    q = row["query"]
    q = search_text(q) if wants_reasoning(q) else q
    return row | {"found": [r["chunk"] for r in retrieve_hybrid(row["source"], q, top_k=5)]}


if __name__ == "__main__":
    rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]
    with ProcessPoolExecutor(4) as pool, open(sys.argv[2], "w", encoding="utf-8") as f:
        for r in pool.map(one, rows, chunksize=8):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

# %%
sys.path[:0] = [f"{W}/distill/backend/learning/src", f"{W}/distill/backend/core/src"]
from distill_learning.rewrite import Judge, latest_message, question_of, reply_text

dialogues = {d["id"]: d for d in map(json.loads, open(TALKS, encoding="utf-8"))}
rows = [json.loads(line) for line in open(ROWS, encoding="utf-8")]


def talk_of(row):
    return dialogues[row["run_id"].rpartition("-")[0]]


names = sorted({talk_of(r)["source"] for r in rows})
(W / "names.json").write_text(json.dumps(names))
shutil.copytree(TALKS.parent / "docs", W / "docs", dirs_exist_ok=True)
(W / "indexes").mkdir(exist_ok=True)
ENV |= {"INDEX_DIR": f"{W}/indexes", "UPLOAD_DIR": f"{W}/docs", "DATABASE_URL": f"sqlite:///{W}/dm.db"}
run(f"cd {W}/documind && {W}/dm/bin/python {W}/index.py")

# %% [markdown]
# ## Ask
# A reply DocuMind can't read makes it search with the raw message, so that is what a model gets for one here.

# %%
said = {m: {a["request_id"]: a["text"] for a in map(json.loads, open(p, encoding="utf-8"))} for m, p in MODELS.items()}
asks, unreadable = [], defaultdict(int)
for r in rows:
    raw = latest_message(json.dumps({"messages": r["prompt"]}))
    replies = {"teacher": reply_text(r["reply"])} | {m: s.get(r["request_id"], "") for m, s in said.items()}
    questions = {"raw": raw}
    for who, text in replies.items():
        q = question_of(text)
        unreadable[who] += q is None
        questions[who] = q or raw
    for q in sorted(set(questions.values())):
        who = [w for w, x in questions.items() if x == q]
        asks.append({"id": r["request_id"], "source": talk_of(r)["source"], "query": q, "who": who})
(W / "asks.jsonl").write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in asks), encoding="utf-8")
run(f"cd {W}/documind && {W}/dm/bin/python {W}/search.py {W}/asks.jsonl {W}/found.jsonl")

# %%
chunks = {n: json.loads((W / "indexes" / f"{n}_meta.json").read_text(encoding="utf-8"))["chunks"] for n in names}
judges = {r["request_id"]: Judge(talk_of(r)["passage"]) for r in rows}
possible = {r["request_id"]: judges[r["request_id"]].possible(chunks[talk_of(r)["source"]]) for r in rows}
hits, queries = defaultdict(dict), defaultdict(dict)
for a in map(json.loads, open(W / "found.jsonl", encoding="utf-8")):
    for who in a["who"]:
        hits[a["id"]][who] = judges[a["id"]].hit(a["found"])
        queries[a["id"]][who] = a["query"]
with open(OUT / f"{PART}-scores.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        i, d = r["request_id"], talk_of(r)
        lean = d["leans"][int(r["run_id"].rpartition("-")[2]) - 1]
        about = {"id": i, "run_id": r["run_id"], "source": d["source"], "language": d["language"], "lean": lean}
        row = about | {"scored": possible[i], "hit": hits[i], "query": queries[i]}
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
scored = [i for i in possible if possible[i]]
who = ["raw", "teacher", *sorted(MODELS)]
out = {
    "part": PART,
    "questions": len(rows),
    "scored": len(scored),
    "found": {w: round(sum(hits[i][w] for i in scored) / max(1, len(scored)), 4) for w in who},
    "differs_from_teacher": {
        w: round(sum(hits[i][w] != hits[i]["teacher"] for i in scored) / max(1, len(scored)), 4) for w in who
    },
    "unreadable_replies": dict(unreadable),
    "minutes": round((time.time() - START) / 60, 1),
}
(OUT / f"{PART}-summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
