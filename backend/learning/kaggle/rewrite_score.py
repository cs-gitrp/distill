# %% [markdown]
# # How well do the rewrites search?
#
# DocuMind rewrites a follow-up so that its search can find the answer. So each model's reply goes through DocuMind's
# own code, from reading the reply to translating a Hindi question and searching the real documents, and two things
# are noted: whether a result comes from the part of the document the conversation was about, and in which place the
# words that answer *this* question turn up.
#
# Four more sit the exam: the raw message, the untrained model, the question in full as its writer meant it (the best
# anyone could do), and one that is wrong on purpose and always repeats the first question of the chat. If that one does
# nearly as well as the teacher, the exam can't tell whether a follow-up was understood, and no result counts.
#
# `PART` is `dev`, or `train`, to choose lessons among several rewrites of a training question (ADR-0027), or `golden`:
# goldens are read once for each candidate, after the plan is in the ledger. All data is
# synthetic. Runs on a free CPU machine, where the goldens take hours: with the output of an earlier run attached,
# what that one already searched is not searched again. Its summary names the answers it scored by their hash, so no
# model can pass on another's scores.
#
# An exam that was recorded in two goes needs both recordings: the conversations and the documents of each are used.

# %%
DISTILL = "main"
DOCUMIND = "304672c"
PART = "dev"
LLAMA = "b13683"
STOP_AFTER_H = 11

# %%
import hashlib, json, os, shutil, subprocess, sys, time, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

START = time.time()
OUT, W = Path("/kaggle/working"), Path("/tmp/w")
CURL = "curl -sSfL --retry 8 --retry-all-errors"  # a server hangs up now and then, and a card costs hours
W.mkdir(exist_ok=True)
GPUS = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("Tesla T4")
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"HF_HOME": "/tmp/hf"}
GIVEN = W / "given"  # answers of a hosted model, sent along by kaggle_run.py --with
FILES = [p for folder in (Path("/kaggle/input"), GIVEN) for p in folder.rglob("*") if p.is_file()]


def sha(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def only(name):
    """The one file with this name. Two different ones: nobody knows which was meant."""
    found = {sha(p): p for p in FILES if p.name == name}
    if len(found) != 1:
        raise SystemExit(f"{name}: {len(found)} different ones attached")
    return next(iter(found.values()))


# each training question has a conversation of its own, which ends with it and has a note
ROWS = only(f"{PART}.jsonl")
named = "endings.jsonl" if PART == "train" else "dialogues.jsonl"
TALKS = sorted({sha(p): p for p in FILES if p.name == named}.values())
if not TALKS:
    raise SystemExit(f"{named}: not attached")
DATASET = json.loads((ROWS.parent / "dataset.json").read_text())["id"]
answered = {p.name for p in FILES if p.name.startswith(f"{PART}-") and p.suffix == ".jsonl"} - {f"{PART}-scores.jsonl"}
MODELS = {n.removeprefix(f"{PART}-").removesuffix(".jsonl"): only(n) for n in sorted(answered)}
print(TALKS, ROWS, MODELS, "| GPUs:", GPUS)
if any(p.name == "found.jsonl" for p in FILES):
    shutil.copyfile(only("found.jsonl"), W / "before.jsonl")


def run(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV)
    print(f"$ {cmd[:150]}\n{r.stdout[-3000:]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode:
        raise SystemExit("stopped")
    return r.stdout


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
# ## Who said what
# A model whose answers aren't all there is not scored at all: a missing answer would count as the raw message, and a
# job that was cut off would look like a bad model.

# %%
sys.path[:0] = [f"{W}/distill/backend/{part}/src" for part in ("learning", "core")]
from distill_learning.dialogues import Dialogue, left_out
from distill_learning.rewrite import Judge, latest_message, question_of, reply_text

talks = [json.loads(line) for path in TALKS for line in open(path, encoding="utf-8")]
dialogues = {d["id"]: d for d in talks}
if len(dialogues) != len(talks):
    raise SystemExit("two recordings call different conversations by the same name")
rows = [json.loads(line) for line in open(ROWS, encoding="utf-8")]
said = {m: {a["request_id"]: a["text"] for a in map(json.loads, open(p, encoding="utf-8"))} for m, p in MODELS.items()}
said["teacher"] = {
    r["request_id"]: r["completion"][-1]["content"] if PART == "train" else reply_text(r["reply"]) for r in rows
}
wanted = {r["request_id"] for r in rows}
short = {m: len(wanted - set(s)) for m, s in said.items() if wanted - set(s)}
if short:
    raise SystemExit(f"answers are missing, so nothing is scored: {short} of {len(rows)}")


def talk_of(row):
    """The conversation, and which of its follow-ups this is, from 0."""
    if PART == "train":
        return dialogues[row["run_id"]], len(dialogues[row["run_id"]]["leans"]) - 1
    talk, _, turn = row["run_id"].rpartition("-")
    return dialogues[talk], int(turn) - 1


asks = []
for r in rows:
    d, turn = talk_of(r)
    first = d["turns"][0][1]
    last = turn == len(d["leans"]) - 1
    replies = {m: s[r["request_id"]] for m, s in said.items()} | {"raw": "", "wrong": json.dumps({"question": first})}
    if last and d.get("meant"):
        replies["meant"] = json.dumps({"question": d["meant"]})
    typed = latest_message(json.dumps({"messages": r["prompt"]}))
    before = Dialogue(**d).followups()[turn][0]
    asks.append({"id": r["request_id"], "source": d["source"], "typed": typed, "before": before, "replies": replies})
(W / "asks.jsonl").write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in asks), encoding="utf-8")
names = sorted({a["source"] for a in asks})
(W / "names.json").write_text(json.dumps(names))
(W / "docs").mkdir(exist_ok=True)
for doc in sorted({p for path in TALKS for p in (path.parent / "docs").glob("*.pdf")}):
    if (W / "docs" / doc.name).exists() and sha(W / "docs" / doc.name) != sha(doc):
        raise SystemExit(f"{doc.name}: two recordings read different versions of it")
    shutil.copyfile(doc, W / "docs" / doc.name)
(W / "indexes").mkdir(exist_ok=True)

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
    from services.retrieval import get_reranker

    get_reranker()  # downloaded here, once: searches that start side by side delete each other's half-loaded copy

# %% file: /tmp/w/languages.py
"""How many questions DocuMind would translate before it searches."""

import json
import os
import sys

sys.path.insert(0, os.getcwd())
from services.language import detect

print(
    "languages", json.dumps([detect(json.loads(line)["typed"]) for line in open("/tmp/w/asks.jsonl", encoding="utf-8")])
)

# %% file: /tmp/w/search.py
"""Lets DocuMind take each reply from where the model's answer arrives to the 5 results of its search."""

import functools
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

sys.path.insert(0, os.getcwd())


@functools.cache
def documind():
    from services import conversation, llm_router
    from services.retrieval import retrieve_hybrid

    llm_router.PROVIDERS["groq"] = replace(llm_router.PROVIDERS["groq"], base_url="http://127.0.0.1:8101/v1")
    real, now = llm_router.complete, {"reply": "", "failed": 0}
    opening = conversation.CONDENSE_PROMPT[:60]

    @functools.cache
    def translated(prompt):
        return real("rewrite", [{"role": "user", "content": prompt}], temperature=0.0, max_tokens=300)

    def complete(role, messages, **more):
        if messages[0]["content"].startswith(opening):
            return now["reply"], None
        try:
            return translated(messages[0]["content"])
        except Exception:
            now["failed"] += 1
            raise

    llm_router.complete = complete
    return conversation.prepare_turn, retrieve_hybrid, now


def mark(row, reply):
    """The same reply to the same question, with the same documents and code, always searches the same."""
    of = [os.environ["SCORED_WITH"], row["source"], row["typed"], row["before"], reply]
    return hashlib.sha256(json.dumps(of).encode()).hexdigest()


def one(job):
    row, out = job
    if len(out) < len(row["replies"]) and time.time() > float(os.environ["STOP_AT"]):
        return None
    prepare_turn, search, now = documind()
    known = {w["search"]: w["found"] for w in out.values()}
    for who, reply in row["replies"].items():
        if who in out:
            continue
        now["reply"], now["failed"] = reply, 0
        turn = prepare_turn(row["typed"], row["before"])
        if turn.search not in known:
            known[turn.search] = [r["chunk"] for r in search(row["source"], turn.search, top_k=5)]
        out[who] = {
            "of": mark(row, reply), "language": turn.language, "search": turn.search, "opinion": turn.reasoning,
            "found": known[turn.search], "failed": now["failed"],
        }  # fmt: skip
    return {"id": row["id"], "language": next(iter(out.values()))["language"], "who": out}


if __name__ == "__main__":
    rows = [json.loads(line) for line in open("/tmp/w/asks.jsonl", encoding="utf-8")]
    have = {}
    if os.path.exists("/tmp/w/before.jsonl"):  # its last line may be half a line
        for line in open("/tmp/w/before.jsonl", encoding="utf-8").read().split("\n")[:-1]:
            have |= {w["of"]: w for w in json.loads(line)["who"].values() if not w["failed"]}
    jobs = [(r, {m: have[k] for m, said in r["replies"].items() if (k := mark(r, said)) in have}) for r in rows]
    print(
        sum(len(r["replies"]) for r in rows), "rewrites,", sum(len(out) for _, out in jobs), "already done", flush=True
    )
    with ProcessPoolExecutor(4) as pool, open("/kaggle/working/found.jsonl", "w", encoding="utf-8") as f:
        began, done = time.time(), 0
        for r in pool.map(one, jobs, chunksize=4):
            if r is None:
                continue
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            done += 1
            if done % 100 == 0:
                print(done, "questions,", round((time.time() - began) / 60), "minutes", flush=True)

# %%
ENV |= {"INDEX_DIR": f"{W}/indexes", "UPLOAD_DIR": f"{W}/docs", "DATABASE_URL": f"sqlite:///{W}/dm.db"}
ENV |= {"GROQ_API_KEY": "local", "LLM_PROVIDERS": "groq", "LLM_TIMEOUT_S": "900", "LIMITS_ENABLED": "0"}
ENV |= {"GROQ_MODEL": "openai/gpt-oss-20b", "QUOTA_TOKENS_GROQ": "1000000000"}
ENV |= {"SCORED_WITH": f"{DOCUMIND} {DATASET}"}
# Four searches at a time on four cores: one core each, or they and the translator hold each other up. And Kaggle throws
# a job out after 12 hours, and lets no other go on from it: so this one stops in time by itself.
ENV |= {"OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false", "STOP_AT": str(START + STOP_AFTER_H * 3600)}
DM = f"cd {W}/documind && {W}/dm/bin/python"
run(f"{DM} {W}/index.py")
languages = json.loads(run(f"{DM} {W}/languages.py").split("languages ", 1)[1])
print("languages:", Counter(languages))

# %% [markdown]
# ## A translator, when somebody asked in Hindi or Hinglish
# DocuMind asks the same small model to put such a question into English before it searches. Here gpt-oss-20b does it
# for every model's rewrite alike.

# %%
if set(languages) - {"en"}:
    kind = "ubuntu-cuda-12.8-x64" if GPUS else "ubuntu-x64"
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA}"
    tars = [f"llama-{LLAMA}-bin-{kind}.tar.gz"] + ([f"cudart-llama-{LLAMA}-bin-{kind}.tar.gz"] if GPUS else [])
    run(
        f"mkdir -p {W}/llama && "
        + " && ".join(f"{CURL} -o {W}/{t} {base}/{t} && tar xzf {W}/{t} -C {W}/llama" for t in tars)
    )
    weights = "https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-MXFP4.gguf"
    run(f"{CURL} -o {W}/model.gguf {weights}")
    server = run(f"find {W}/llama -name llama-server -type f | head -1").strip()
    libs = {str(p.parent) for p in (W / "llama").rglob("*.so*")}
    libs = [*sorted(libs), os.environ.get("LD_LIBRARY_PATH", ""), "/usr/local/nvidia/lib64"]
    log = open(OUT / "translator.log", "w")
    subprocess.Popen(
        f"exec {server} -m {W}/model.gguf --port 8101 -np 4 -c 8192 --jinja {'-ngl 99' if GPUS else ''} "
        '--chat-template-kwargs \'{"reasoning_effort": "low"}\'',
        shell=True, stdout=log, stderr=log, env=ENV | {"LD_LIBRARY_PATH": ":".join(filter(None, libs))},
    )  # fmt: skip
    for _ in range(600):
        try:
            urllib.request.urlopen("http://127.0.0.1:8101/health", timeout=2)
            break
        except OSError:
            time.sleep(1)
run(f"{DM} {W}/search.py")

# %% [markdown]
# ## What the results are worth
# Without the last question there are no scores, only what was found so far: attach this run to the next one.

# %%
found = {r["id"]: r for r in map(json.loads, open(OUT / "found.jsonl", encoding="utf-8"))}
failed = sum(w["failed"] for r in found.values() for w in r["who"].values())
if failed:
    raise SystemExit(f"{failed} translations failed, so nothing is scored")
WHOLE = len(found) == len(asks)
if not WHOLE:
    print(f"OUT OF TIME: {len(found)} of {len(asks)} questions. Nothing is scored; go on with --from this run")
chunks = {n: json.loads((W / "indexes" / f"{n}_meta.json").read_text(encoding="utf-8"))["chunks"] for n in names}
out = []
for r, a in zip(rows, asks, strict=True) if WHOLE else ():
    d, turn = talk_of(r)
    last = turn == len(d["leans"]) - 1
    judge = Judge(d["passage"], d.get("answer", "") if last else "")
    who = found[a["id"]]["who"]
    talk = Dialogue(**d)
    out.append({
        "id": a["id"], "run_id": r["run_id"], "source": d["source"], "language": found[a["id"]]["language"],
        "lean": d["leans"][turn], "left_out": round(left_out(talk), 3) if last and d.get("meant") else None,
        "typed": a["typed"], "scored": judge.possible(chunks[d["source"]]),
        "answerable": judge.answerable(chunks[d["source"]]),
        "read": {m: question_of(t) is not None for m, t in a["replies"].items()},
        "query": {m: w["search"] for m, w in who.items()},
        "hit": {m: judge.hit(w["found"]) for m, w in who.items()},
        "rank": {m: judge.rank(w["found"]) for m, w in who.items()},
        "opinion": {m: w["opinion"] for m, w in who.items()},
    })  # fmt: skip
if WHOLE:
    with open(OUT / f"{PART}-scores.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)


def share(rows, test):
    return round(sum(map(test, rows)) / len(rows), 4) if rows else None


def summary(rows):
    who = [w for w in ("raw", "wrong", "meant", "teacher", *sorted(MODELS)) if any(w in r["hit"] for r in rows)]
    about, exact = [r for r in rows if r["scored"]], [r for r in rows if r["answerable"]]
    names = ("about_the_subject", "in_first_1", "in_first_3", "in_first_5", "differs_from_teacher", "opinion", "unread")
    out = {"questions": len(rows), "scored": len(about), "answerable": len(exact)} | {n: {} for n in names}
    for w in who:
        asked, near = [r for r in rows if w in r["hit"]], [r for r in about if w in r["hit"]]
        out["about_the_subject"][w] = share(near, lambda r, w=w: r["hit"][w])
        out["differs_from_teacher"][w] = share(near, lambda r, w=w: r["hit"][w] != r["hit"]["teacher"])
        out["opinion"][w] = share(asked, lambda r, w=w: r["opinion"][w] == (r["lean"] == "opinion"))
        out["unread"][w] = share(asked, lambda r, w=w: not r["read"][w])
        for k in (1, 3, 5):
            held = [r for r in exact if w in r["rank"]]
            out[f"in_first_{k}"][w] = share(held, lambda r, w=w, k=k: (r["rank"][w] or 9) <= k)
    return out


if WHOLE:
    groups = {"all": out} | {k: [r for r in out if r["language"] == k] for k in sorted(set(languages))}
    groups["needs_the_chat"] = [r for r in out if (r["left_out"] or 0) >= 0.25]
    total = {"part": PART, "dataset": DATASET, "rows": sha(ROWS), "answers": {m: sha(p) for m, p in MODELS.items()}}
    total |= {
        "scores": sha(OUT / f"{PART}-scores.jsonl"),
        "distill": run(f"git -C {W}/distill rev-parse HEAD").strip(),
        "documind": DOCUMIND,
    }
    total |= {name: summary(some) for name, some in groups.items()}
    total["minutes"] = round((time.time() - START) / 60, 1)
    (OUT / f"{PART}-summary.json").write_text(json.dumps(total, indent=1))
    print(json.dumps(total, indent=1))
subprocess.run("pkill llama-server", shell=True)
