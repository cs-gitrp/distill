# %% [markdown]
# # Synthetic traffic: the real DocuMind agent, recorded by the real Distill gateway
#
# DocuMind ([source](https://github.com/cs-gitrp/documind-backend)) answers made-up questions about public documents.
# Its model calls go through [Distill](https://github.com/cs-gitrp/distill)'s gateway to gpt-oss-20b, served here by
# llama.cpp, so no hosted model's quota or terms are involved. None of the documents is in DocuMind's benchmarks.
#
# A second part writes conversations that end in a follow-up question and lets DocuMind's own code rewrite each one into
# a question that stands alone: training data and goldens for the first small model.
#
# The two parts are separate jobs (`PART`), so one that fails can't cost the other its time.
#
# Everything recorded is synthetic. Some messages carry invented personal details, planted to test the scrubber.
# Without a GPU this is a small rehearsal with a tiny model. With one, the job stops within minutes when the model is
# not really running on it. With `SCRIPT` a few lines of code stand in for the model: a rehearsal of everything else at
# full size, for free. What it records says so and can't become a result.
#
# `ONLY_EXAM` records more questions for the second round's exam and nothing to learn from: the same way of making them,
# other people (another `SEED`), and documents of their own. `rewrite_prepare` adds them to the finished set. No line of
# it is printed.

# %%
PART = "both"  # "agent", "followups" or "both"
DISTILL = "main"
DOCUMIND = "304672c"
CONVERSATIONS = 330
SEED = 1
PEOPLE = 8
MINUTES = 90  # the agent's questions stop here, counted from the start, and so does the writing for `ONLY_EXAM`
FOLLOWUPS = 2400
ROUND = 1  # of the follow-ups. 2: other people, new documents for the exam, and earlier questions that point back more
ONLY_EXAM = False  # more questions for the exam of round 2 (ADR-0027): `FOLLOWUPS` conversations, all of them goldens
WRITING = 75  # minutes at most for writing the conversations with follow-ups
LLAMA = "b13683"
SCRIPT = False

# %%
import json, os, shutil, subprocess, sys, time, urllib.request
from pathlib import Path

START = time.time()
OUT = Path("/kaggle/working")
W = Path("/tmp/w")
CURL = "curl -sSfL --retry 8 --retry-all-errors"  # a server hangs up now and then, and a card costs hours
W.mkdir(exist_ok=True)
GPUS = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("Tesla T4")
if SCRIPT and GPUS:
    raise SystemExit("a rehearsal without a model needs no card")
if ONLY_EXAM and (PART, ROUND) != ("followups", 2):
    raise SystemExit("more questions for the exam are follow-ups of round 2")
if not GPUS and not SCRIPT:
    CONVERSATIONS, PEOPLE, MINUTES, FOLLOWUPS, WRITING = 4, 2, 45, 6, 20
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"}
print("GPUs:", GPUS, "| part:", PART)


def run(cmd, fatal=True):
    t = time.time()
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=ENV)
    print(f"$ {cmd[:140]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode:
        print((r.stdout + r.stderr)[-2500:])
        if fatal:
            raise SystemExit("the setup failed, so nothing was recorded")
    return r.stdout


def follow(cmd, cwd=W, **env):
    """Runs a step and prints what it says as it says it: a job that is cut off has still told us how far it got."""
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV | env)
    for line in p.stdout:
        print(line, end="", flush=True)
    code = p.wait()
    print(f"  exit {code}, {(time.time() - START) / 60:.0f} minutes so far", flush=True)
    return code == 0


def up(url, process, log, seconds=600):
    for _ in range(seconds):
        try:
            if urllib.request.urlopen(url, timeout=3).status == 200:
                return True
        except Exception:
            pass
        if process.poll() is not None:
            break
        time.sleep(1)
    print(f"{url} did not come up:", Path(log).read_text()[-3000:])
    return False


def start(cmd, log, **env):
    return subprocess.Popen(cmd, shell=True, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=ENV | env)


# %% [markdown]
# ## Install

# %%
from concurrent.futures import ThreadPoolExecutor

GH = "https://github.com"
KIND = "ubuntu-cuda-12.8-x64" if GPUS else "ubuntu-x64"
REPO, FILE = (
    ("ggml-org/gpt-oss-20b-GGUF", "gpt-oss-20b-MXFP4.gguf")
    if GPUS
    else ("Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf")
)
run(f"{sys.executable} -m pip install -q uv")
rel = f"{GH}/ggml-org/llama.cpp/releases/download/{LLAMA}"
tars = [f"llama-{LLAMA}-bin-{KIND}.tar.gz"] + ([f"cudart-llama-{LLAMA}-bin-{KIND}.tar.gz"] if GPUS else [])
jobs = [
    f"git clone -q {GH}/cs-gitrp/distill {W}/distill && cd {W}/distill && git checkout -q {DISTILL} "
    f"&& cd backend && uv sync -q --frozen --python 3.12",
    f"git clone -q {GH}/cs-gitrp/documind-backend {W}/documind && cd {W}/documind && git checkout -q {DOCUMIND} "
    f"&& uv venv -q -p 3.11 {W}/dm && uv pip install -q -p {W}/dm/bin/python -r requirements.txt",
]
if SCRIPT:
    REPO, FILE = "none", "scripted"
else:
    jobs += [
        f"mkdir -p {W}/llama && "
        + " && ".join(f"{CURL} -o {W}/{t} {rel}/{t} && tar xzf {W}/{t} -C {W}/llama" for t in tars),
        f"{CURL} -o {W}/model.gguf https://huggingface.co/{REPO}/resolve/main/{FILE}",
    ]
with ThreadPoolExecutor(4) as pool:
    list(pool.map(run, jobs))
SERVER = "" if SCRIPT else run(f"find {W}/llama -name llama-server -type f | head -1").strip()
LIBS = ":".join(sorted({str(p.parent) for p in Path(f"{W}/llama").rglob("*.so*")}))
# Kaggle keeps the driver in a folder of its own and names it in this variable. Without that folder llama.cpp finds no
# card, says nothing and answers from the processor, sixty times slower: that cost us 2.75 GPU hours on 25 December.
LIBS = ":".join(filter(None, [LIBS, os.environ.get("LD_LIBRARY_PATH"), "/usr/local/nvidia/lib64"]))
print(SERVER, LIBS)
if GPUS:
    seen = run(f"LD_LIBRARY_PATH={LIBS} {SERVER} --list-devices 2>&1")
    print(seen)
    if seen.count("CUDA") < GPUS:
        raise SystemExit("llama.cpp does not see the cards, so nothing was recorded")

# %% [markdown]
# ## The model
# One copy on each card, with a small balancer in front. If a card can't hold a copy, one copy is split over both.

# %% file: /tmp/w/balance.py
"""Sends each request to the copy of the model with the least to do."""

import json
import os

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

COPIES = json.loads(os.environ["COPIES"])
busy = dict.fromkeys(COPIES, 0)
http = httpx.AsyncClient(timeout=900, limits=httpx.Limits(max_connections=200))
app = FastAPI()


@app.get("/health")
async def health():
    return {"ok": True}


@app.post("/v1/{path:path}")
async def forward(path: str, request: Request):
    to = min(COPIES, key=busy.get)
    busy[to] += 1
    try:
        sent = http.build_request(
            "POST", f"{to}/v1/{path}", content=await request.body(), headers={"Content-Type": "application/json"}
        )
        reply = await http.send(sent, stream=True)
    except BaseException:
        busy[to] -= 1
        raise

    async def relay():
        try:
            async for chunk in reply.aiter_raw():
                yield chunk
        finally:
            busy[to] -= 1
            await reply.aclose()

    return StreamingResponse(relay(), reply.status_code, {"Content-Type": reply.headers.get("content-type", "")})


# %% file: /tmp/w/script.py
"""Stands in for the model in a rehearsal at full size: the right form, made of the words it was given."""

import json
import random
import re

from fastapi import FastAPI, Request

app = FastAPI()


def words(text, n=3):
    return " ".join([w for w in re.findall(r"[^\W\d_]+", text) if len(w) > 4][:n])


def sentences(prompt):
    part = prompt.partition("<<<\n")[2].partition("\n>>>")[0]
    some = [s for s in re.split(r"(?<=[.;])\s+", part) if 8 <= len(s.split()) <= 40 and words(s).count(" ") == 2]
    return [s for s in some if not re.search("passage|excerpt", s, re.I)]


def chat(prompt, r):
    n = int(re.search(r"There are (\d) questions", prompt)[1])
    some = sentences(prompt)
    if len(some) < n:
        return "no"
    some, turns = r.sample(some, n), []
    asks = "{} के बारे में बताइए" if "writes in Hindi" in prompt else "and {}?"
    for i, s in enumerate(some):
        turns += [{"person": asks.format(words(s)) if i else f"What does it say about {words(s)}?"}, {"app": s}]
    return json.dumps({"chat": turns[:-1]}, ensure_ascii=False)


def notes(prompt):
    asked = prompt.partition("The last message: ")[2].partition("\n")[0]
    found = next((s for s in sentences(prompt) if words(s) in asked), "")
    return json.dumps({"means": f"What does the document say about {words(found, 6)}?", "found_in": found})


def rewrite(prompt, r):
    if r.random() < 0.03:
        return "I am not sure."
    talk, _, asked = prompt.partition("Latest message: ")
    asked = asked.partition("\n\nReturn ONLY JSON")[0]
    about = f"What does the document say about {words(asked)} and {words(talk.rpartition('user: ')[2], 5)}?"
    return json.dumps({"question": about, "asks_for_opinion": r.random() < 0.1})


@app.get("/health")
async def health():
    return {"ok": True}


@app.post("/v1/chat/completions")
async def answer(request: Request):
    prompt = (await request.json())["messages"][-1]["content"]
    r = random.Random(prompt)
    if prompt.startswith("Write a realistic chat"):
        said = chat(prompt, r)
    elif prompt.startswith("A person is chatting"):
        said = notes(prompt)
    elif "Latest message: " in prompt:
        said = rewrite(prompt, r)
    else:
        said = f"What does the document say about {words(prompt.rpartition(':')[2], 5)}?"
    reply = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": said}}
    used = {"prompt_tokens": len(prompt) // 4, "completion_tokens": len(said) // 4}
    return {"choices": [reply], "usage": used}


# %%
PY = f"{W}/distill/backend/.venv/bin/python"
low = '--chat-template-kwargs \'{"reasoning_effort": "low"}\'' if GPUS else ""


def model(port, slots, context, cards, extra=""):
    log = OUT / f"llama-{port}.log"
    cmd = (
        f"{SERVER} -m {W}/model.gguf --host 127.0.0.1 --port {port} -np {slots} -c {slots * context} --jinja "
        f"{low} {extra}"
    )
    p = start(cmd, log, LD_LIBRARY_PATH=LIBS, CUDA_VISIBLE_DEVICES=cards)
    return p if up(f"http://127.0.0.1:{port}/health", p, log) else None


def speed(port, patience):
    """Tokens a second for one short answer."""
    body = {"messages": [{"role": "user", "content": "Count from 1 to 60 in words."}], "max_tokens": 120}
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=patience) as r:
        return round(json.load(r)["usage"]["completion_tokens"] / (time.time() - t), 1)


def on_the_cards(ports):
    """The first answer of a fresh server took over a minute on a T4, the next words of it none: it isn't judged."""
    used = run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").split()
    try:
        with ThreadPoolExecutor(len(ports)) as pool:
            first = list(pool.map(lambda p: speed(p, 420), ports))
        rates = [speed(p, 60) for p in ports]
    except OSError as e:
        first, rates = [], [0.0, str(e)]
    print("card memory in MB:", used, "| tokens a second, first answer:", first, "| then:", rates, flush=True)
    return sum(map(int, used)) > 10_000 and all(isinstance(r, float) and r > 15 for r in rates)


def serve(slots, context):
    """One copy for each card, or one over both when a card is too small. Returns the processes and their ports."""
    if SCRIPT:
        log = OUT / "script.log"
        p = start(f"cd {W} && {PY} -m uvicorn --port 8101 --log-level warning script:app", log)
        return ([p], [8101]) if up("http://127.0.0.1:8101/health", p, log, 60) else ([], [])
    if not GPUS:
        p = model(8101, 2, context, "", "")
        return ([p], [8101]) if p else ([], [])
    with ThreadPoolExecutor(2) as pool:
        some = list(pool.map(lambda i: model(8101 + i, slots, context, str(i), "-ngl 99"), range(GPUS)))
    if all(some):
        return some, [8101 + i for i in range(GPUS)]
    for p in filter(None, some):
        p.terminate()
        p.wait(60)
    p = model(8103, 2 * slots, context, "0,1", "-ngl 99")
    return ([p], [8103]) if p else ([], [])


# the agent's prompts are long; the follow-up questions are short, so more of them fit at once
AGENT, SHORT = (4, 10240), (12, 3072)
copies, PORTS = serve(*(SHORT if PART == "followups" else AGENT))
if not PORTS:
    raise SystemExit("the model did not start")
print("model copies:", PORTS)
if GPUS and not on_the_cards(PORTS):
    raise SystemExit("the model is not running on the cards, so nothing was recorded")

# %% [markdown]
# ## The gateway and DocuMind
# The gateway is Distill's own; only its sink is different: it writes the raw calls to a file, because this data is made
# up. DocuMind runs unchanged from its public repository. The wrapper points its Groq address at the gateway and adds
# the headers that say which run a call belongs to: the truth the run stitcher is scored against.

# %% file: /tmp/w/gateway.py
import json
import os
import threading
from dataclasses import asdict

from distill_gateway.app import create_app
from distill_gateway.config import App, Settings, key_digest


class File:
    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()

    def write(self, events):
        with self.lock, open(self.path, "a", encoding="utf-8") as f:
            for e in events:
                row = asdict(e) | {"keep": e.keep.value}
                for k in ("request_body", "response_body", "usage_tail"):
                    row[k] = None if row[k] is None else row[k].decode("utf-8", "replace")
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


from distill_core.events import Keep

documind = App(
    tenant="synthetic",
    name="documind",
    base_url="http://127.0.0.1:8100/v1",
    upstream_key="none",
    keep=Keep.CONTENT,
    explicit_content=False,  # nobody's real words are in here, so calls that name no document may be kept too
)
settings = Settings({key_digest("local"): documind}, os.urandom(32), read_timeout_s=900.0)
app = create_app(settings, File(os.environ["RECORD"]))

# %% file: /tmp/w/documind_app.py
import contextvars
import os
import sys
import uuid
from dataclasses import replace

sys.path.insert(0, os.getcwd())
from services import llm_router, tracing

llm_router.PROVIDERS["groq"] = replace(llm_router.PROVIDERS["groq"], base_url="http://127.0.0.1:9000/v1")
real_init, real_create = tracing.RequestTrace.__init__, llm_router._create


def init(self, name, *, user_id=None, session_id=None, **more):
    real_init(self, name, user_id=user_id, session_id=session_id, **more)
    self.for_distill = {
        "X-Distill-Run": uuid.uuid4().hex,
        "X-Distill-User": user_id or "",
        "X-Distill-Conversation": session_id or "",
    }


def create(role, messages, stream, **kwargs):
    trace = tracing.current()
    headers = {"X-Distill-Capture": "content", "X-Distill-Task": role} | getattr(trace, "for_distill", {})
    return real_create(role, messages, stream, **kwargs, extra_headers=headers)


tracing.RequestTrace.__init__ = init
llm_router._create = create
from main import app

# %%
gw_log, dm_log, bal_log = W / "gateway.log", OUT / "documind.log", W / "balance.log"
uv = f"cd {W} && {PY} -m uvicorn --host 127.0.0.1 --log-level warning"
urls = json.dumps([f"http://127.0.0.1:{p}" for p in PORTS])
balance = start(f"{uv} --port 8100 balance:app", bal_log, COPIES=urls)
gateway = start(f"{uv} --port 9000 gateway:app", gw_log, RECORD=str(OUT / "calls.jsonl"))
gateway2 = start(f"{uv} --port 9001 gateway:app", W / "gateway2.log", RECORD=str(OUT / "rewrites.jsonl"))
DM = {
    "GROQ_API_KEY": "local",
    "GROQ_MODEL": "openai/gpt-oss-20b" if GPUS else "rehearsal",
    "LLM_PROVIDERS": "groq",
    "LLM_TIMEOUT_S": "600",
    "LIMITS_ENABLED": "0",
    "QUOTA_TOKENS_GROQ": "1000000000",
    "FEATURE_ANSWER_CACHE": "0",
    "FEATURE_WEB_LOOKUP": "0",
    "FEATURE_BRIEF": "0",
    "FEATURE_PRIVACY": "0",
    "FEATURE_ENTITIES": "0",
    "DATABASE_URL": f"sqlite:///{W}/dm.db",
    "UPLOAD_DIR": f"{W}/uploads",
    "INDEX_DIR": f"{W}/indexes",
    "ARTIFACT_DIR": f"{W}/artifacts",
    "PYTHONPATH": str(W),
}
documind = start(
    f"cd {W}/documind && mkdir -p {W}/uploads {W}/indexes {W}/artifacts && "
    f"{W}/dm/bin/python -m uvicorn --host 127.0.0.1 --port 8000 --log-level info documind_app:app",
    dm_log,
    **DM,
)
ok = [
    up("http://127.0.0.1:8100/health", balance, bal_log, 60),
    up("http://127.0.0.1:9000/v1/health", gateway, gw_log, 60),
    up("http://127.0.0.1:9001/v1/health", gateway2, W / "gateway2.log", 60),
    up("http://127.0.0.1:8000/health", documind, dm_log, 400),
]
if not all(ok):
    raise SystemExit("a server did not start")

# %% [markdown]
# ## Documents
# Works of the US government, free to use. A file that can't be fetched is left out and named.

# %% file: /tmp/w/read.py
import json
import sys

import pymupdf

out, *paths = sys.argv[1:]
with open(out, "w") as f:
    json.dump({p: "\n".join(page.get_text() for page in pymupdf.open(p)) for p in paths}, f)

# %% file: /tmp/w/traffic.py
import json
import os
import sqlite3
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import httpx
from distill_learning.traffic import Source, drive, passages, write

W, OUT = Path("/tmp/w"), Path("/kaggle/working")
wanted, seed, people, minutes = (int(x) for x in sys.argv[1:5])
docs = json.loads((W / "docs.json").read_text())
APP = "http://127.0.0.1:8000/api"
api = httpx.Client(timeout=900)


def complete(prompt):
    body = {"model": "writer", "messages": [{"role": "user", "content": prompt}], "temperature": 0.9, "max_tokens": 900}
    r = api.post("http://127.0.0.1:8100/v1/chat/completions", json=body)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


t = time.time()
sources = [Source(d["id"], d["title"], passages(d["text"])) for d in docs]
sources = [s for s in sources if s.passages]
print({s.id: len(s.passages) for s in sources})
left = max(0, minutes * 60 - (time.time() - float(os.environ["STARTED"])))
until = time.monotonic() + left
half = until - left / 2  # the other half is for asking them
talks = write(complete, sources, wanted, seed, {"agent": 4, "auto": 1}, people=max(2, wanted // 2), until=half)
with open(OUT / "conversations.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps(asdict(c), ensure_ascii=False) + "\n" for c in talks)
print(f"wrote {len(talks)} of {wanted} conversations in {time.time() - t:.0f} s", Counter(c.kind for c in talks))
for c in talks[:4]:
    print(" ", c.kind, c.language, c.messages)

# one copy of each document, shown to everyone the way DocuMind shows its sample documents
ids = {}
for source in sorted({c.source for c in talks}):
    path = W / "docs" / f"{source}.pdf"
    files = {"file": (path.name, path.read_bytes(), "application/pdf")}
    r = api.post(f"{APP}/documents/upload", files=files, headers={"X-Client-Id": "synthetic-library"})
    r.raise_for_status()
    ids[source] = r.json()["id"]
limit = time.time() + 1500
state = {}
while time.time() < limit:
    rows = api.get(f"{APP}/documents/", headers={"X-Client-Id": "synthetic-library"}).json()
    state = {d["id"]: d["status"] for d in rows}
    if all(state.get(i) in ("indexed", "failed") for i in ids.values()):
        break
    time.sleep(3)
print("documents:", Counter(state.get(i) for i in ids.values()), f"{time.time() - t:.0f} s", flush=True)
with sqlite3.connect(W / "dm.db", timeout=60) as db:
    db.execute("UPDATE documents SET client_id = '__demo__' WHERE client_id = 'synthetic-library'")
talks = [c for c in talks if state.get(ids[c.source]) == "indexed"]


def ask(c, message, session):
    body = {"query": message, "document_id": ids[c.source], "session_id": session, "mode": c.mode}
    r = api.post(f"{APP}/chat/", json=body, headers={"X-Client-Id": f"synthetic-{seed}-{c.person}"})
    r.raise_for_status()
    text, _, tail = r.text.partition("__SESSION_ID__")
    return text, tail.partition("__SOURCES__")[0] or None


log = open(OUT / "answers.jsonl", "a", encoding="utf-8")


def note(d):
    log.write(json.dumps(asdict(d), ensure_ascii=False) + "\n")
    log.flush()


t = time.time()
done = drive(talks, ask, people, until, note)
print(f"{len(done)} questions in {(time.time() - t) / 60:.1f} min, failed: {[d.error for d in done if d.error][:5]}")

# %%
NIST, IRS, EPA = (
    "https://nvlpubs.nist.gov/nistpubs",
    "https://www.irs.gov/pub/irs-pdf",
    "https://www.epa.gov/sites/default/files",
)
DOCS = {
    "zero-trust": ("Zero Trust Architecture (NIST SP 800-207)", f"{NIST}/SpecialPublications/NIST.SP.800-207.pdf"),
    "phish-scale": ("NIST Phish Scale User Guide", f"{NIST}/TechnicalNotes/NIST.TN.2276.pdf"),
    "small-business": ("Cybersecurity for small businesses (NIST)", f"{NIST}/SpecialPublications/NIST.SP.1300.pdf"),
    "privacy": ("Privacy engineering and risk management (NIST)", f"{NIST}/ir/2017/NIST.IR.8062.pdf"),
    "travel": ("IRS Publication 463: travel, gift and car expenses", f"{IRS}/p463.pdf"),
    "medical": ("IRS Publication 502: medical and dental expenses", f"{IRS}/p502.pdf"),
    "rental": ("IRS Publication 527: residential rental property", f"{IRS}/p527.pdf"),
    "home-office": ("IRS Publication 587: business use of your home", f"{IRS}/p587.pdf"),
    "small-tax": ("IRS Publication 334: tax guide for small business", f"{IRS}/p334.pdf"),
    "child-care": ("IRS Publication 503: child and dependent care", f"{IRS}/p503.pdf"),
    "investing": ("Saving and Investing (SEC)", "https://www.investor.gov/sites/investorgov/files/2019-02/Saving-and-Investing.pdf"),
    "radon": ("A Citizen's Guide to Radon (EPA)", f"{EPA}/2016-12/documents/2016_a_citizens_guide_to_radon.pdf"),
    "mold": ("A Brief Guide to Mold, Moisture and Your Home (EPA)", f"{EPA}/2016-10/documents/moldguide12.pdf"),
}  # fmt: skip
# Only for the follow-up questions. The last ones here become the goldens: documents the training data never touches.
# NIST's Cybersecurity Framework and AI RMF are DocuMind's benchmark, so they and papers built on them stay out.
MORE = {
    "dependents": ("IRS Publication 501: dependents and standard deduction", f"{IRS}/p501.pdf"),
    "charity": ("IRS Publication 526: charitable contributions", f"{IRS}/p526.pdf"),
    "records": ("IRS Publication 583: starting a business and keeping records", f"{IRS}/p583.pdf"),
    "lead": ("Protect Your Family From Lead in Your Home (EPA)", "https://www.epa.gov/sites/default/files/2020-04/documents/lead-in-your-home-portrait-color-2020-508.pdf"),
    "mobile": (
        "Managing the security of mobile devices (NIST SP 800-124)",
        f"{NIST}/SpecialPublications/NIST.SP.800-124r2.pdf",
    ),
    "diet": ("Dietary Guidelines for Americans 2020-2025", "https://www.dietaryguidelines.gov/sites/default/files/2020-12/Dietary_Guidelines_for_Americans_2020-2025.pdf"),
    "casualty": ("IRS Publication 547: casualties, disasters and thefts", f"{IRS}/p547.pdf"),
    "home-sale": ("IRS Publication 523: selling your home", f"{IRS}/p523.pdf"),
    "medicare": ("Medicare and You", "https://www.medicare.gov/Pubs/pdf/10050-Medicare-and-You.pdf"),
    "activity": ("Physical Activity Guidelines for Americans", "https://health.gov/sites/default/files/2019-09/Physical_Activity_Guidelines_2nd_edition.pdf"),
    "energy": ("Energy Saver Guide (Department of Energy)", "https://www.energy.gov/sites/default/files/2022-08/energy-saver-guide-2022.pdf"),
    "ready": ("Are You Ready? Guide to emergencies (FEMA)", "https://www.ready.gov/sites/default/files/2021-11/are-you-ready-guide.pdf"),
    "learning": (
        "Building a cybersecurity learning program (NIST SP 800-50)",
        f"{NIST}/SpecialPublications/NIST.SP.800-50r1.pdf",
    ),
    "education": ("IRS Publication 970: tax benefits for education", f"{IRS}/p970.pdf"),
}  # fmt: skip
# The exam of the second round (ADR-0027): no training and no earlier exam has seen these.
EXAM = {
    "estate": ("IRS Publication 559: survivors, executors and administrators", f"{IRS}/p559.pdf"),
    "retirement": ("IRS Publication 590-B: distributions from retirement accounts", f"{IRS}/p590b.pdf"),
    "mortgage": ("IRS Publication 936: home mortgage interest deduction", f"{IRS}/p936.pdf"),
    "employer": ("IRS Publication 15: employer's tax guide", f"{IRS}/p15.pdf"),
    "sleep": ("Your Guide to Healthy Sleep (NIH)", "https://www.nhlbi.nih.gov/files/docs/public/sleep/healthy_sleep.pdf"),
    "pool": ("Safety Barrier Guidelines for Pools (CPSC)", "https://www.cpsc.gov/s3fs-public/362%20Safety%20Barrier%20Guidelines%20for%20Pools.pdf"),
    "well": ("Home Water Testing (EPA)", "https://www.epa.gov/sites/default/files/2015-11/documents/2005_09_14_faq_fs_homewatertesting.pdf"),
    "incident": ("Computer security incidents (NIST SP 800-61)", f"{NIST}/SpecialPublications/NIST.SP.800-61r2.pdf"),
}  # fmt: skip
# More of that exam (decided on 29 Dec 2026, before any training of the second round). The same kinds of documents, each
# with at least 19 pieces to talk about, and none repeats more of the training documents than those above do.
MORE_EXAM = {
    "income": ("IRS Publication 525: taxable and nontaxable income", f"{IRS}/p525.pdf"),
    "securities": ("IRS Publication 550: investment income and expenses", f"{IRS}/p550.pdf"),
    "abroad": ("IRS Publication 54: tax guide for citizens and residents abroad", f"{IRS}/p54.pdf"),
    "appeals": ("IRS Publication 556: examination of returns, appeal rights and refunds", f"{IRS}/p556.pdf"),
    "blood-pressure": ("Lowering Your Blood Pressure With DASH (NIH)", "https://www.nhlbi.nih.gov/files/docs/public/heart/new_dash.pdf"),
    "older-people": ("Home safety checklist for older consumers (CPSC)", "https://www.cpsc.gov/s3fs-public/701.pdf"),
    "pests": ("Citizen's Guide to Pest Control (EPA)", "https://www.epa.gov/sites/default/files/2017-08/documents/citizens_guide_to_pest_control_and_pesticide_safety.pdf"),
    "erasing": ("Guidelines for erasing media (NIST SP 800-88)", f"{NIST}/SpecialPublications/NIST.SP.800-88r1.pdf"),
}  # fmt: skip
if ONLY_EXAM:
    DOCS, MORE, EXAM, LATE = {}, MORE_EXAM, MORE_EXAM, 0.0
elif ROUND == 1:
    EXAM, LATE = {}, 0.38
else:
    MORE, LATE = MORE | EXAM, 0.43
if not GPUS and not SCRIPT:
    DOCS, MORE = (
        {k: v for k, v in d.items() if k in ("small-business", "mold", "lead", "pests")} for d in (DOCS, MORE)
    )
ALL = DOCS | MORE
folder = W / "docs"
folder.mkdir(exist_ok=True)
for name, (_, url) in ALL.items():
    run(
        f"curl -sSfL -m 120 -A Mozilla/5.0 -o {folder}/{name}.pdf '{url}'",
        fatal=False,
    )
have = [k for k in ALL if (folder / f"{k}.pdf").exists() and (folder / f"{k}.pdf").read_bytes()[:4] == b"%PDF"]
print("missing:", sorted(set(ALL) - set(have)))
run(f"{W}/dm/bin/python {W}/read.py {W}/texts.json " + " ".join(f"{folder}/{k}.pdf" for k in have))
texts = json.loads((W / "texts.json").read_text())
for name, some in {"docs.json": DOCS, "all.json": ALL}.items():
    # three stretches for each document of the second exam: eight of them are to get half of the conversations
    often = {k: 3 if k in EXAM and name == "all.json" else 1 for k in have if k in some}
    rows = [
        {"id": k, "title": ALL[k][0], "text": texts[f"{folder}/{k}.pdf"]} for k, n in often.items() for _ in range(n)
    ]
    (W / name).write_text(json.dumps(rows))
shutil.copytree(folder, OUT / "docs", dirs_exist_ok=True)


def about(**more):
    """Written before the first question too: a recording that was cut off can still say what it is."""
    info = {
        "distill": run(f"git -C {W}/distill rev-parse HEAD").strip(),
        "documind": run(f"git -C {W}/documind rev-parse HEAD").strip(),
        "model": f"{REPO}/{FILE}",
        "llama_cpp": LLAMA,
        "part": PART,
        "copies": len(PORTS),
        "seed": SEED,
        "round": ROUND,
        "only_exam": ONLY_EXAM,
        "exam": sorted(EXAM),  # the documents only the exam is about. Empty in the first round: it was the last third
    } | more
    info["minutes"] = round((time.time() - START) / 60, 1)
    (OUT / "about.json").write_text(json.dumps(info, indent=1))
    return info


about(finished=False)

# %% [markdown]
# ## Ask

# %%
if PART != "followups":
    follow([PY, f"{W}/traffic.py", *map(str, (CONVERSATIONS, SEED, PEOPLE, MINUTES))], STARTED=str(START))
    print(urllib.request.urlopen("http://127.0.0.1:9000/v1/health").read().decode())
documind.terminate()

# %% [markdown]
# ## Follow-up questions
# Short prompts, so more of them fit on a card at once. How many conversations fit in the time is worked out from a
# first few, which are thrown away (not for `ONLY_EXAM`: there `FOLLOWUPS` says it, and time only stops a slow card).
# For the conversations models will be judged on, a second call then notes what the last message means and which words
# of the document answer it. DocuMind's own code asks for each rewrite.

# %% file: /tmp/w/dialogues.py
import json
import os
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import httpx
from distill_learning.dialogues import annotate, left_out, plan, write
from distill_learning.traffic import Source, passages

W, OUT = Path("/tmp/w"), Path("/kaggle/working")
most, seed, at_once, seconds = (int(x) for x in sys.argv[1:5])
second, late, exam = os.environ["ROUND"] == "2", float(os.environ["LATE"]), set(os.environ["EXAM"].split())
# longer pieces than the agent's: about three of DocuMind's own, so a wrong question can find the wrong one
sources = [Source(d["id"], d["title"], passages(d["text"], 2600)) for d in json.loads((W / "all.json").read_text())]
sources = [s for s in sources if s.passages]
api = httpx.Client(timeout=900, limits=httpx.Limits(max_connections=100))


asked = []


def complete(prompt):
    asked.append(1)
    body = {"model": "writer", "messages": [{"role": "user", "content": prompt}], "temperature": 0.9}
    r = api.post("http://127.0.0.1:8100/v1/chat/completions", json=body | {"max_tokens": 1000})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


t = time.time()
until = time.monotonic() + seconds
first, n = [], most
if late:
    tries = min(most, 3 * at_once)
    first = write(complete, plan(sources, tries, seed + 1000), at_once)
    each = (time.time() - t) / tries
    n = max(1, min(most, int(0.85 * (seconds - (time.time() - t)) / each)))
    print(f"{len(first)} of {tries} usable, {each:.2f} s for each: writing {n}", flush=True)
    asked.clear()
late = int(late * n)  # from here on only the last question of each conversation: every golden is a separate one
talks = write(complete, plan(sources, n, seed, lessons=late if second else 0), at_once, until)
if not talks and "CPU" in os.environ:  # the tiny model of the rehearsal may not manage one
    talks = first
print(f"{len(talks)} of {len(asked)} asked for, {n} planned, in {time.time() - t:.0f} s", flush=True)
print(Counter(k for d in talks for k in d.leans), Counter(d.language for d in talks), Counter(d.source for d in talks))
judged = [d for d in talks if int(d.id.split("-")[1]) >= late]
notes = {d.id: d for d in annotate(complete, judged, at_once)}
print(f"notes after {time.time() - t:.0f} s", flush=True)
talks = [notes.get(d.id, d) for d in talks]
lean = sorted(left_out(d) for d in notes.values())
print(len(notes), "to be judged,", sum(bool(d.answer) for d in notes.values()), "with an answer in the document;")
print(
    "  share of the question left to the chat, by tenths:",
    [round(lean[len(lean) * k // 10], 2) for k in range(10)] if lean else lean,
)
with open(OUT / "dialogues.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps(asdict(d), ensure_ascii=False) + "\n" for d in talks)
with open(W / "asks.jsonl", "w", encoding="utf-8") as f:
    for d in talks:
        rows = list(enumerate(d.followups(), 1))
        for i, (before, question, _) in rows if int(d.id.split("-")[1]) < late else rows[-1:]:
            row = {"run": f"{d.id}-{i}", "talk": d.id, "person": d.person, "source": d.source}
            row["part"] = "golden" if d.source in exam else "train" if int(d.id.split("-")[1]) < late else "dev"
            f.write(json.dumps(row | {"before": before, "question": question}, ensure_ascii=False) + "\n")

# %% file: /tmp/w/rewrites.py
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

sys.path.insert(0, os.getcwd())
from services import conversation, llm_router

llm_router.PROVIDERS["groq"] = replace(llm_router.PROVIDERS["groq"], base_url="http://127.0.0.1:9001/v1")
real, now = llm_router._create, threading.local()


def create(role, messages, stream, **kwargs):
    a = now.ask
    headers = {
        "X-Distill-Capture": "content",
        "X-Distill-Task": role,
        "X-Distill-Run": a["run"],
        "X-Distill-User": a["person"],
        "X-Distill-Conversation": a["talk"],
        "X-Distill-Sources": a["source"],
    }
    return real(role, messages, stream, **kwargs, extra_headers=headers)


llm_router._create = create


def one(a):
    now.ask = a
    turn = conversation._prepare(a["question"], conversation.clean_history(a["before"]))
    return "same" if turn.question == a["question"] else "rewritten"


asks = [json.loads(line) for line in open("/tmp/w/asks.jsonl", encoding="utf-8")]
t = time.time()
done = []
for part in (
    "train",
    "dev",
    "golden",
):  # one after the other: what a model is judged on comes after what it learns from
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        done += pool.map(one, [a for a in asks if a["part"] == part])
if os.environ["ROUND"] == "2":
    with open("/kaggle/working/parts.json", "w") as f:
        json.dump({a["run"]: a["part"] for a in asks}, f)
print(len(asks), "asked in", round(time.time() - t), "s:", {k: done.count(k) for k in sorted(set(done))})

# %%
if PART == "both":
    for p in copies:
        p.terminate()
        p.wait(60)
    copies, PORTS = serve(*SHORT)
    print("model copies again:", PORTS)
if PART != "agent" and PORTS:
    at_once = str(SHORT[0] * 2 if GPUS or SCRIPT else 2)
    more = {} if GPUS or SCRIPT else {"CPU": "1"}
    more |= {"ROUND": str(ROUND), "LATE": str(LATE), "EXAM": " ".join(EXAM)}
    seconds = int(MINUTES * 60 - (time.time() - START)) if ONLY_EXAM else WRITING * 60
    if follow([PY, f"{W}/dialogues.py", str(FOLLOWUPS), str(SEED), at_once, str(seconds)], **more):
        follow([f"{W}/dm/bin/python", f"{W}/rewrites.py", at_once], W / "documind", **DM, ROUND=str(ROUND))
time.sleep(5)
for g in (gateway, gateway2):
    g.terminate()
    g.wait(30)

# %%
from collections import Counter, defaultdict

path = OUT / "calls.jsonl"
calls = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
runs = defaultdict(list)
for c in calls:
    runs[c["run_id"]].append(c["task"])
print("calls with their text:", sum(bool(c["request_body"] and c["response_body"]) for c in calls))
print("calls:", len(calls), "without a run:", len(runs.get(None, [])), "status:", Counter(c["status"] for c in calls))
print("runs:", len([r for r in runs if r]), Counter(tuple(v) for k, v in runs.items() if k).most_common(12))
path2 = OUT / "rewrites.jsonl"
again = [json.loads(line) for line in path2.read_text(encoding="utf-8").splitlines()] if path2.exists() else []
print("rewrites:", len(again), Counter(c["status"] for c in again))
for c in [] if ONLY_EXAM else again[:3]:  # from the beginning: the last ones are the exam's, and people read logs
    print(c["request_body"][-300:], "\n ->", (c["response_body"] or "")[:400])
print(about(finished=True, calls=len(calls), rewrites=len(again)))
subprocess.run("pkill llama-server; pkill -f uvicorn", shell=True)
if (PART != "followups" and not calls) or (PART != "agent" and not again):
    raise SystemExit("a part of this recording is empty")
