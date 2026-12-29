# %% [markdown]
# # Better instructions instead of training
#
# Before a small model is trained, it gets a fair chance as it is: maybe it only needs to be asked better. GEPA lets a
# larger model read what the small one made of a few chats, write other instructions, and keep those that do better.
#
# - Only the app's own words before and after the conversation may change. What people said goes through letter for
#   letter.
# - It learns from training questions. The recording has notes of what a question means and which words answer it only
#   for conversations that models are judged on, so gpt-oss-20b, which wrote the chats, first notes some training ones
#   too, in the minutes the other model needs to start.
# - The development questions are asked at the end, once, of the three best and of the app's own words. The goldens lie
#   in the same folder and are never opened.
# - An answer is worth what DocuMind's own search finds with it, as in every other test of this step.
# - Instructions that hold text copied from a conversation lose, whatever they score.
#
# Both models run here: Qwen3.5-2B, not trained, on one card, and gpt-oss-20b, which writes the instructions and
# translates Hindi questions, on the other. Before the search it looks for the plan in `results/ledger.jsonl` of
# [cs-gitrp/distill](https://github.com/cs-gitrp/distill), as it is on GitHub. A `REHEARSAL` skips the plan, says so in
# what it leaves behind, and can't become a result.
#
# All data is made up. Without a GPU a few lines of code stand in for both models, and everything else is real: a check
# of the whole way with a small budget.

# %%
DISTILL = "main"
DOCUMIND = "304672c"
MODEL, REVISION = "Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"
WRITER, WRITER_REVISION = "ggml-org/gpt-oss-20b-GGUF", "41e8a94d15d62070b36cf4553a0250717ecf46b8"
VLLM = "0.34.0"
LLAMA = "b13683"
GEPA = "0.1.4"
BUDGET = 600  # questions the small model is asked during the search, at most
ENOUGH = 120  # training questions with a note of their answer
CHOOSE = 40  # of these choose inside the search; it learns from the others
BATCH = 5  # questions in one round
FINALISTS = 3
SEED = 0
MINUTES = 80  # the search stops here, counted from the start of the job, which has 120
LAST = 110  # no load is measured after this: a job that Kaggle stops leaves nothing that counts
LOADS = (1, 2, 4, 8, 16, 32)  # questions in flight
ASKED = 100  # questions at each load, at least
REHEARSAL = False

# %%
import hashlib, json, os, shutil, subprocess, sys, time, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

START = time.time()
OUT, W = Path("/kaggle/working"), Path("/tmp/w")
CURL = "curl -sSfL --retry 8 --retry-all-errors"  # a server hangs up now and then, and a card costs hours
W.mkdir(exist_ok=True)
GPUS = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("Tesla T4")
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"}
if not GPUS:
    REHEARSAL, BUDGET, ENOUGH, CHOOSE, BATCH, LOADS, ASKED = True, 48, 24, 6, 3, (1, 4), 12
elif GPUS < 2:
    raise SystemExit("this needs both cards")
FILES = [p for p in Path("/kaggle/input").rglob("*") if p.is_file()]


def sha(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def only(name):
    """The one file with this name. Two different ones: nobody knows which was meant."""
    found = {sha(p): p for p in FILES if p.name == name}
    if len(found) != 1:
        raise SystemExit(f"{name}: {len(found)} different ones attached")
    return next(iter(found.values()))


def rows_of(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


ABOUT, TRAIN, DEV, TALKS = map(only, ("dataset.json", "train.jsonl", "dev.jsonl", "dialogues.jsonl"))
DATASET = json.loads(ABOUT.read_text())
if {source for part in DATASET["by_source"].values() for source in part} != {"synthetic"}:
    raise SystemExit("real people's conversations: this job writes down what it is told")
print("GPUs:", GPUS, "| data:", DATASET["id"], DATASET["rows"], "| teacher:", DATASET.get("teacher"))


def run(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV)
    print(f"$ {cmd[:150]}\n{r.stdout[-1500:]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode:
        raise SystemExit("stopped in the setup")
    return r.stdout


run(f"git clone -q https://github.com/cs-gitrp/distill {W}/distill && cd {W}/distill && git checkout -q {DISTILL}")
sys.path[:0] = [f"{W}/distill/backend/{part}/src" for part in ("learning", "core", "evals", "envs")]

# %% [markdown]
# ## Was this announced?

# %%
from distill_core.frames import Frame, Swap
from distill_evals.ledger import read
from distill_evals.rungs import INSTRUCTIONS, plan_of
from distill_learning.dialogues import Dialogue
from distill_learning.must_pass import frame, prompts
from distill_learning.prompt_search import questions, show_again, split, who_asked, with_notes

CASES = W / "distill" / "evals" / "must_pass" / "documind-rewrite.json"
APP = Frame(*frame(CASES))
PLAN, PLACES = None, 3
if not REHEARSAL:
    PLAN = plan_of(read(W / "distill" / "results" / "ledger.jsonl"), "documind/rewrite", DATASET["id"], INSTRUCTIONS)
    said, PLACES = PLAN.body["search"], PLAN.body["places"]
    mine = {"small_model": f"{MODEL}, not trained", "questions_asked_at_most": BUDGET}
    mine |= {"questions_with_notes": ENOUGH, "choosing_questions": CHOOSE, "at_a_time": BATCH}
    mine |= {"finalists": FINALISTS, "minutes_at_most": MINUTES, "seed": SEED, "library": f"gepa {GEPA}"}
    if other := {k: (v, said[k]) for k, v in mine.items() if said[k] != v}:
        raise SystemExit(f"the plan is for another search: {other}")
    print("plan: entry", PLAN.seq, "of", PLAN.at)
talks = {d["id"]: Dialogue(**d) for d in rows_of(TALKS)}
train = rows_of(TRAIN)
names = sorted({talks[r["run_id"].rpartition("-")[0]].source for r in train})
had = len(questions(train, talks, APP))
print(had, "of", len({r["run_id"].rpartition("-")[0] for r in train}), "training conversations have notes, on", names)

# %% [markdown]
# ## Install

# %%
run(f"{sys.executable} -m pip install -q uv")
PY = "/tmp/vllm/bin/python"
LL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA}"
TARS = [f"llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"cudart-llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64.tar.gz"]
jobs = [
    f"{sys.executable} -m pip install -q --no-deps --target {W}/gepa gepa=={GEPA}",
    f"git clone -q https://github.com/cs-gitrp/documind-backend {W}/documind && cd {W}/documind && "
    f"git checkout -q {DOCUMIND} && uv venv -q -p 3.11 {W}/dm && "
    f"uv pip install -q -p {W}/dm/bin/python -r requirements.txt",
]
if GPUS:
    jobs += [
        f"uv venv -q -p {sys.executable} /tmp/vllm && uv pip install -q -p {PY} vllm=={VLLM} "
        f"--extra-index-url https://wheels.vllm.ai/{VLLM}/cu130 --torch-backend=cu130",
        f"mkdir -p {W}/llama && "
        + " && ".join(f"{CURL} -o {W}/{t} {LL}/{t} && tar xzf {W}/{t} -C {W}/llama" for t in TARS),
        f"{CURL} -o {W}/writer.gguf https://huggingface.co/{WRITER}/resolve/{WRITER_REVISION}/gpt-oss-20b-MXFP4.gguf",
    ]
with ThreadPoolExecutor(5) as pool:
    list(pool.map(run, jobs))
if GPUS:  # Qwen3.5's kernels are linked with -lcuda; Kaggle has the driver under another name (see spike_a_serve)
    found = subprocess.run(
        "find / -name 'libcuda.so.1' -not -path '/proc/*' 2>/dev/null", shell=True, capture_output=True, text=True
    ).stdout.split()
    lib = Path("/tmp/lib")
    lib.mkdir(exist_ok=True)
    (lib / "libcuda.so").unlink(missing_ok=True)
    (lib / "libcuda.so").symlink_to(found[0])
    ENV["LIBRARY_PATH"] = f"{lib}:{ENV.get('LIBRARY_PATH', '')}".rstrip(":")

# %% [markdown]
# ## Two models, or two stand-ins
# The small one is served as in the exam: no cache of prompt beginnings, because every question here starts with the
# same words and real traffic would find them in the cache less often.

# %% file: /tmp/w/script.py
"""Stands in for both models in a check without a card. The small one only does its work when its instructions tell it
to name things; the writer's first idea is to copy an example, as larger models like to do."""

import itertools
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

turn = itertools.count()


def write(prompt):
    piece = re.search(r"You improve the (\w+)\.", prompt)[1]
    now = prompt.partition("```\n")[2].partition("\n```")[0]
    chat = re.search(r"user: (.+)", prompt)[1]
    rules = (f"For example, for the chat '{chat}' ask about it.", "Name the thing it is about.", "Be exact.")
    return f"Here it is:\n```\n{now}\n{rules[next(turn) % 3] if piece == 'opening' else 'Only the JSON.'}\n```"


def note(prompt):
    passage = prompt.partition("<<<\n")[2].partition("\n>>>")[0].split()
    asked = re.search(r"The last message: (.+)", prompt)[1]
    return json.dumps({"means": asked, "found_in": " ".join(passage[10:25])}, ensure_ascii=False)


def rewrite(prompt):
    asked = prompt.partition("Latest message: ")[2].partition("\n\n")[0]
    whole = asked[:400] if "Name the thing" in prompt else "What about it?"
    return json.dumps({"question": whole, "asks_for_opinion": False}, ensure_ascii=False)


class Answer(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        prompt = json.loads(self.rfile.read(int(self.headers["content-length"])))["messages"][-1]["content"]
        if "You improve the " in prompt:
            said = write(prompt)
        elif prompt.startswith("A person is chatting"):
            said = note(prompt)
        elif "Latest message: " in prompt:
            said = rewrite(prompt)
        else:  # DocuMind asks for a translation
            said = "What does the document say about this?"
        usage = {"prompt_tokens": len(prompt) // 4, "completion_tokens": len(said) // 4, "total_tokens": 1}
        choice = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": said}}
        body = {"id": "x", "object": "chat.completion", "created": 0, "model": "script", "choices": [choice]}
        body = json.dumps(body | {"usage": usage}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Answer).serve_forever()

# %%
SMALL, BIG, LOOK = 8100, 8101, 8102  # ports
if GPUS:
    server = run(f"find {W}/llama -name llama-server -type f | head -1").strip()
    libs = [*sorted({str(p.parent) for p in (W / "llama").rglob("*.so*")}), os.environ.get("LD_LIBRARY_PATH", "")]
    libs = ":".join(filter(None, [*libs, "/usr/local/nvidia/lib64"]))
    small = [
        PY, "-m", "vllm.entrypoints.cli.main", "serve", MODEL, "--revision", REVISION, "--tokenizer-revision", REVISION,
        "--port", str(SMALL), "--served-model-name", "small",
        "--dtype", "float16", "--max-model-len", "4096", "--max-num-seqs", str(max(LOADS)),
        "--max-num-batched-tokens", "4096", "--limit-mm-per-prompt", '{"image": 0, "video": 0}',
        "--no-enable-prefix-caching", "--generation-config", "vllm",
    ]  # fmt: skip
    big = [
        server, "-m", f"{W}/writer.gguf", "--port", str(BIG), "-np", "2", "-c", "32768", "--jinja", "-ngl", "99",
        "--chat-template-kwargs", '{"reasoning_effort": "low"}',
    ]  # fmt: skip
    envs = ENV | {"CUDA_VISIBLE_DEVICES": "0"}, ENV | {"CUDA_VISIBLE_DEVICES": "1", "LD_LIBRARY_PATH": libs}
else:
    small, big = ([sys.executable, f"{W}/script.py", str(p)] for p in (SMALL, BIG))
    envs = ENV, ENV
logs = [OUT / "small.log", OUT / "big.log"]
servers = [
    subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
    for cmd, log, env in zip((small, big), logs, envs, strict=True)
]


def up(port):
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200
    except OSError:
        return False


def give_up(log, why):
    raise SystemExit(f"{log.name}: {why}\n{log.read_text()[-3000:]}")


def wait_for(port, process, log, seconds):
    since = time.time()
    while not up(port):
        if process.poll() is not None:
            give_up(log, "it has stopped")
        if time.time() - since > seconds:
            give_up(log, f"no answer in {seconds} s")
        time.sleep(2)
    print(f"port {port} answers after {time.time() - since:.0f} s more", flush=True)


def post(port, body, patience=300):
    url = f"http://127.0.0.1:{port}/{'look' if port == LOOK else 'v1/chat/completions'}"
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=patience) as r:
        return json.load(r)


# %% [markdown]
# ## DocuMind's index and search
# The index takes the minutes that the two models need to start.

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

# %% file: /tmp/w/look.py
"""DocuMind, from where the model's answer arrives to the 5 results of its search, for a batch of replies at a time."""

import functools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import onnxruntime

sys.path.insert(0, os.getcwd())
whole = onnxruntime.InferenceSession


def one_thread(model, options=None, *args, **more):
    """Each process would take every processor for its reranker, and they wait for each other. With one thread each, the
    same results came 2.7 times faster (26 Dec 2026, 48 questions, 4 processors: 2.0 instead of 5.3 s a question)."""
    options = options or onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    return whole(model, options, *args, **more)


onnxruntime.InferenceSession = one_thread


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


@functools.lru_cache(2000)
def results(source, search):
    return [r["chunk"] for r in documind()[1](source, search, top_k=5)]


def one(row):
    prepare_turn, _, now = documind()
    now["reply"], now["failed"] = row["reply"], 0
    turn = prepare_turn(row["typed"], row["before"])
    found = results(row["source"], turn.search)
    return {"search": turn.search, "opinion": turn.reasoning, "found": found, "failed": now["failed"]}


class Look(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        rows = json.loads(self.rfile.read(int(self.headers["content-length"])))
        body = json.dumps(list(POOL.map(one, rows))).encode()
        self.send_response(200)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    POOL = ProcessPoolExecutor(int(sys.argv[1]))
    ThreadingHTTPServer(("127.0.0.1", 8102), Look).serve_forever()

# %%
(W / "names.json").write_text(json.dumps(names))
shutil.copytree(TALKS.parent / "docs", W / "docs", dirs_exist_ok=True)
(W / "indexes").mkdir(exist_ok=True)
ENV |= {"INDEX_DIR": f"{W}/indexes", "UPLOAD_DIR": f"{W}/docs", "DATABASE_URL": f"sqlite:///{W}/dm.db"}
ENV |= {"GROQ_API_KEY": "local", "LLM_PROVIDERS": "groq", "LLM_TIMEOUT_S": "300", "LIMITS_ENABLED": "0"}
ENV |= {"GROQ_MODEL": "openai/gpt-oss-20b", "QUOTA_TOKENS_GROQ": "1000000000"}
DM = f"{W}/dm/bin/python"
run(f"cd {W}/documind && {DM} {W}/index.py")
log = OUT / "look.log"
look_ = subprocess.Popen(
    [DM, f"{W}/look.py", str(os.cpu_count() - (1 if GPUS else 0))], cwd=W / "documind",
    env=ENV | {"OMP_NUM_THREADS": "1"}, stdout=open(log, "w"), stderr=subprocess.STDOUT,
)  # fmt: skip
wait_for(LOOK, look_, log, 120)
wait_for(BIG, servers[1], logs[1], 600)
if GPUS:  # llama.cpp says nothing when it finds no card and answers from the processor, sixty times slower
    count = {"messages": [{"role": "user", "content": "Count from 1 to 60 in words."}], "max_tokens": 120}
    post(BIG, count, 420)  # the first answer of a fresh server can take over a minute
    t = time.time()
    rate = post(BIG, count, 60)["usage"]["completion_tokens"] / (time.time() - t)
    print(f"the writer runs at {rate:.0f} tokens a second")
    if rate < 15:
        raise SystemExit("the writer is not running on the card")
if servers[0].poll() is not None:  # it may still load, but a setting it doesn't know has stopped it by now
    give_up(logs[0], "it has stopped")

# %% [markdown]
# ## What the search may use
# Only questions whose answer stands whole in a piece of the document, or nothing could tell a good rewrite from a bad
# one. The notes that are missing are written here, by the same model and with the same words as in the recording.
# Nobody whose questions the search learns from is among those that choose.
#
# An earlier run that was cut off goes on where it stopped when its output is attached, with the notes it had.

# %%
from dataclasses import asdict

from distill_learning.copied import Said
from distill_learning.prompt_search import Found, Trial, faults, finalists, given, pieces, seen_by_it, templates
from distill_learning.rewrite import ASKS, Judge

BEFORE = next((p.parent for p in FILES if p.name == "gepa_state.bin"), None)
IS = {
    "dataset": DATASET["id"],
    "plan": PLAN and PLAN.hash,
    "distill": run(f"git -C {W}/distill rev-parse HEAD").strip(),
}
if BEFORE:
    if json.loads((BEFORE / "about.json").read_text()) != IS:
        raise SystemExit("the attached search is another one: other data, another plan or other code")
    talks |= {d["id"]: Dialogue(**d) for d in rows_of(BEFORE.parent / "notes.jsonl")}
    print("going on with the search in", BEFORE)
chunks = {n: json.loads((W / "indexes" / f"{n}_meta.json").read_text(encoding="utf-8"))["chunks"] for n in names}


def note(prompt):
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0.9, "max_tokens": 1000}
    return post(BIG, body)["choices"][0]["message"]["content"]


def can_tell(q):
    return Judge(q.talk.passage, q.talk.answer).answerable(chunks[q.talk.source])


t = time.time()
usable, talks = with_notes(train, talks, APP, note, can_tell, 0 if BEFORE else ENOUGH, SEED, 2)
taught = {r["run_id"].rpartition("-")[0] for r in train}
with open(OUT / "notes.jsonl", "w", encoding="utf-8") as f:  # the check for copied text needs them again
    f.writelines(json.dumps(asdict(talks[i]), ensure_ascii=False) + "\n" for i in sorted(taught))
judges = {q.id: Judge(q.talk.passage, q.talk.answer) for q in usable}
learn, choose = split(usable, CHOOSE, SEED)
noted = sum(bool(talks[i].meant) for i in taught)
print(f"{noted} training conversations have notes now, {time.time() - t:.0f} s")
print(len(usable), "questions can be scored:", len(learn), "to learn from,", len(choose), "to choose by")
SAID = Said(seen_by_it(train, talks), given(APP))
if BEFORE:
    show_again(SAID, rows_of(BEFORE.parent / "tries.jsonl"), who_asked(train, talks))
if wrong := faults(APP, SAID):
    raise SystemExit(f"DocuMind's own words break the rule for new ones, so the rule is no use here: {wrong}")


def ask_small(prompt):
    body = {"model": "small", "messages": prompt, "temperature": 0, "max_tokens": 400} | ASKS
    t = time.perf_counter()
    d = post(SMALL, body)
    said = {"text": d["choices"][0]["message"]["content"] or "", "seconds": round(time.perf_counter() - t, 4)}
    return said | {"in": d["usage"]["prompt_tokens"], "out": d["usage"]["completion_tokens"]}


ANSWERS = {}  # what the search asked, this run and the one it goes on from, by the hash of the prompt
if BEFORE:
    ANSWERS |= {a["prompt"]: a["text"] for a in rows_of(BEFORE.parent / "asked.jsonl")}


def ask_all(prompts):
    """Nothing is asked twice: at temperature 0 the reply is known. So a search that goes on after a cut keeps to the
    questions that were announced; the library alone forgets the round it was cut off in."""
    keys = [hashlib.sha256(json.dumps(p).encode()).hexdigest() for p in prompts]
    new = {k: p for k, p in zip(keys, prompts, strict=True) if k not in ANSWERS}
    with ThreadPoolExecutor(8) as pool:
        for k, a in zip(new, pool.map(ask_small, new.values()), strict=True):
            ANSWERS[k] = a["text"]
            keep("asked.jsonl", {"prompt": k, "text": a["text"]})
    return [ANSWERS[k] for k in keys]


def look(qs, replies):
    rows = [
        {"source": q.talk.source, "typed": q.typed, "before": q.talk.followups()[q.turn][0], "reply": r}
        for q, r in zip(qs, replies, strict=True)
    ]
    for _ in range(3):  # a translation that fails once isn't the end of the search
        came = post(LOOK, rows, 900)
        if not any(w["failed"] for w in came):
            break
    else:
        raise SystemExit("the translator doesn't answer, so nothing can be scored")
    out = []
    for q, w in zip(qs, came, strict=True):
        judge = judges[q.id]
        about = judge.hit(w["found"]) if judge.possible(chunks[q.talk.source]) else None
        exact = (judge.rank(w["found"]) or 99) <= PLACES
        out.append(Found(w["search"], about, exact, w["opinion"] == (q.lean == "opinion")))
    return out


def keep(name, row):
    with open(OUT / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


wait_for(SMALL, servers[0], logs[0], 1500)
t = time.time()
ask_small(learn[0].prompt)
print(f"the first answer of the small model took {time.time() - t:.0f} s")
t = time.time()
look(learn[:12], ["{}"] * len(learn[:12]))
print(f"12 searches took {time.time() - t:.1f} s")

# %% [markdown]
# ## The search
# Everything is written down as it comes. Instructions that break a rule are only counted: their words may be
# somebody's.

# %%
sys.path.insert(0, f"{W}/gepa")
import gepa

RUN = OUT / "search"
if BEFORE:
    shutil.copytree(BEFORE, RUN)
    for name in ("tries.jsonl", "asked.jsonl"):
        shutil.copyfile(BEFORE.parent / name, OUT / name)
RUN.mkdir(exist_ok=True)
(RUN / "about.json").write_text(json.dumps(IS))
asked_writer = []


def writer(prompt):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 6000, "temperature": 0.7}
    body |= {"seed": SEED + len(asked_writer), "chat_template_kwargs": {"reasoning_effort": "medium"}}
    t = time.time()
    d = post(BIG, body, 600)
    asked_writer.append({"seconds": round(time.time() - t, 1), **d["usage"]})
    keep("writer.jsonl", {k: asked_writer[-1][k] for k in ("seconds", "prompt_tokens", "completion_tokens")})
    return d["choices"][0]["message"]["content"] or ""


class Log:
    def log(self, message):
        if "Proposed new text" not in message:  # not checked yet
            print(f"{(time.time() - START) / 60:5.1f} min  {str(message)[:200]}", flush=True)


started = time.time()
found = gepa.optimize(
    seed_candidate=pieces(APP),
    trainset=learn,
    valset=choose,
    adapter=Trial(APP, SAID, ask_all, look, lambda row: keep("tries.jsonl", row)),
    reflection_lm=writer,
    reflection_prompt_template=templates(),
    reflection_minibatch_size=BATCH,
    max_metric_calls=(ROOM := BUDGET - len(choose) - 2 * BATCH),  # a round that has begun is finished
    stop_callbacks=[lambda state: len(ANSWERS) >= ROOM or time.time() - START > MINUTES * 60],
    run_dir=str(RUN),
    logger=Log(),
    seed=SEED,
    raise_on_exception=True,
)
tries = rows_of(OUT / "tries.jsonl")
lost = Counter(why for t in tries for why in t["faults"])
best = finalists(found.candidates, found.val_aggregate_scores, APP, SAID, FINALISTS)
took = time.time() - started
SEARCH = {
    "library": f"gepa {GEPA}",
    "seed": SEED,
    "questions_asked": len(ANSWERS),
    "at_most": BUDGET,
    "minutes": round(took / 60, 1),
    "conversations_with_notes": noted,
    "learned_from": len(learn),
    "chosen_by": len(choose),
    "instructions_tried": len({t["words"] for t in tries}),
    "thrown_away_for_copied_text": len({t["words"] for t in tries if any("copied" in why for why in t["faults"])}),
    "thrown_away": dict(lost),
    "kept_by_the_search": len(found.candidates),
    "score_of_the_app_s_words": round(found.val_aggregate_scores[0], 4),
    "scores_of_the_finalists": [round(score, 4) for _, score in best],
}
print(json.dumps(SEARCH, indent=1), f"\n{took:.0f} s")
if len(ANSWERS) > BUDGET:
    raise SystemExit("the search asked more questions than were announced")

# %% [markdown]
# ## The finalists and the app's own words: development questions, must-pass cases, speed

# %%
CANDIDATES = {"as_it_is": None} | {f"words-{i}": swap for i, (swap, _) in enumerate(best, 1)}
dev = rows_of(DEV)


def in_words(swap, row):
    return swap.put(row["prompt"]) if swap else row["prompt"]


def answered(name, part, rows):
    """Every answer, in the shape every other model's answers have. Returns the hash the scores will name."""
    path = OUT / f"{part}-{name}.jsonl"
    with ThreadPoolExecutor(8) as pool:
        said = list(pool.map(lambda r: ask_small(in_words(CANDIDATES[name], r)), rows))
    with open(path, "w", encoding="utf-8") as f:
        for r, a in zip(rows, said, strict=True):
            f.write(json.dumps({k: r[k] for k in ("request_id", "run_id")} | a, ensure_ascii=False) + "\n")
    print(part, name, len(said), "answers", flush=True)
    return sha(path)


def middle(xs, share):
    return round(sorted(xs)[min(len(xs) - 1, int(len(xs) * share))], 4)


def speed(name):
    """The same questions at every load; each number comes with the load it was measured at."""
    out = []
    for load in LOADS:
        if time.time() - START > LAST * 60:
            print(
                name, "is not timed with", load, "in flight: no time left, so its cost and time stay open", flush=True
            )
            break
        many = max(ASKED, 10 * load)
        rows = [in_words(CANDIDATES[name], r) for r in (dev * (1 + many // len(dev)))[:many]]
        with ThreadPoolExecutor(load) as pool:
            t = time.perf_counter()
            said = list(pool.map(ask_small, rows))
            took = time.perf_counter() - t
        seconds = [a["seconds"] for a in said]
        out.append({
            "in_flight": load, "questions": many, "questions_per_s": round(many / took, 3),
            "p50_s": middle(seconds, 0.5), "p95_s": middle(seconds, 0.95),
        })  # fmt: skip
        print(name, out[-1], flush=True)
    return out


def model_of(name):
    swap = CANDIDATES[name]
    out = {"name": f"words-{swap.hash[7:19]}" if swap else "as-it-is", "trained_from": MODEL, "revision": REVISION}
    out |= {"trained": False, "dataset": DATASET["id"]}
    return out | ({"words": swap.body()["new"]} if swap else {})


look_.terminate()  # the searches are over: a server that is timed has the processors for itself
servers[1].terminate()
tried = {
    name: {
        "model": model_of(name), "words": swap.body() if swap else None,
        "answers": answered(name, "dev", dev), "must_pass": answered(name, "must-pass", prompts(CASES)),
    }
    for name, swap in CANDIDATES.items()
}  # fmt: skip
for name in tried:
    tried[name]["loads"] = speed(name)
rung = {"rung": INSTRUCTIONS, "plan": PLAN and PLAN.hash, "rehearsal": REHEARSAL, "dataset": DATASET["id"]}
rung |= {"asks": ASKS, "places": PLACES, "distill": IS["distill"], "documind": DOCUMIND, "candidates": tried}
rung |= {"loads_asked": LOADS, "notes": sha(OUT / "notes.jsonl"), "tries": sha(OUT / "tries.jsonl")}
rung |= {"made_with": {"vllm": VLLM, "llama.cpp": LLAMA, "writer": [WRITER, WRITER_REVISION], "card": "Tesla T4"}}
rung |= {"search": SEARCH, "minutes": round((time.time() - START) / 60, 1)}
(OUT / "rung.json").write_text(
    json.dumps(rung, indent=1, ensure_ascii=False)
)  # last: without it the job did not finish
servers[0].terminate()

# %% [markdown]
# ## A check that this check checks something

# %%
if not GPUS:
    assert lost, "the stand-in copied an example, and nothing was thrown away"
    assert best and best[0][1] > found.val_aggregate_scores[0], "the stand-in does better when told to name things"
    assert all(Swap.load(c["words"]) for c in tried.values() if c["words"])
    print("the whole way works: nothing here says anything about a model")
print(f"{(time.time() - START) / 60:.1f} min")
