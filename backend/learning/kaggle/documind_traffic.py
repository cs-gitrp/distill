# %% [markdown]
# # Synthetic traffic: the real DocuMind agent, recorded by the real Distill gateway
#
# DocuMind ([source](https://github.com/cs-gitrp/documind-backend)) answers made-up questions about public documents.
# Its model calls go through [Distill](https://github.com/cs-gitrp/distill)'s gateway to gpt-oss-20b, served here by
# llama.cpp, so no hosted model's quota or terms are involved. None of the documents is in DocuMind's benchmarks.
#
# Everything recorded is synthetic. Some messages carry invented personal details, planted to test the scrubber.
# Without a GPU this is a small rehearsal with a tiny model.

# %%
DISTILL = "main"
DOCUMIND = "304672c"
CONVERSATIONS = 260
SEED = 1
PEOPLE = 8
MINUTES = 100
LLAMA = "b13683"

# %%
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

START = time.time()
OUT = Path("/kaggle/working")
W = Path("/tmp/w")
W.mkdir(exist_ok=True)
GPUS = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("Tesla T4")
if not GPUS:
    CONVERSATIONS, PEOPLE, MINUTES = 5, 2, 25
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"HF_HOME": "/tmp/hf"}
print("GPUs:", GPUS)


def run(cmd, fatal=True):
    t = time.time()
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=ENV)
    print(f"$ {cmd[:140]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode:
        print((r.stdout + r.stderr)[-2500:])
        if fatal:
            raise SystemExit("the setup failed, so nothing was recorded")
    return r.stdout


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
    f"mkdir -p {W}/llama && " + " && ".join(f"curl -sSfL {rel}/{t} | tar xz -C {W}/llama" for t in tars),
    f"curl -sSfL -o {W}/model.gguf https://huggingface.co/{REPO}/resolve/main/{FILE}",
]
with ThreadPoolExecutor(4) as pool:
    list(pool.map(run, jobs))
SERVER = run(f"find {W}/llama -name llama-server -type f | head -1").strip()
LIBS = ":".join(sorted({str(p.parent) for p in Path(f"{W}/llama").rglob("*.so*")}))
print(SERVER, LIBS)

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


if GPUS:
    with ThreadPoolExecutor(2) as pool:
        copies = list(pool.map(lambda i: model(8101 + i, 4, 10240, str(i), "-ngl 99"), range(GPUS)))
    PORTS = [8101 + i for i, p in enumerate(copies) if p]
    if not PORTS:
        PORTS = [8103] if model(8103, 8, 10240, "0,1", "-ngl 99") else []
else:
    PORTS = [8101] if model(8101, 2, 8192, "", "") else []
if not PORTS:
    raise SystemExit("the model did not start")
print("model copies:", PORTS)
print(subprocess.run("nvidia-smi", shell=True, capture_output=True, text=True).stdout if GPUS else "")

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
talks = write(complete, sources, wanted, seed, {"agent": 4, "auto": 1}, people=max(2, wanted // 2))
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
until = time.monotonic() + max(0, minutes * 60 - (time.time() - float(os.environ["STARTED"])))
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
if not GPUS:
    DOCS = {k: DOCS[k] for k in ("small-business", "mold")}
folder = W / "docs"
folder.mkdir(exist_ok=True)
for name, (_, url) in DOCS.items():
    run(
        f"curl -sSfL -m 120 -A Mozilla/5.0 -o {folder}/{name}.pdf '{url}'",
        fatal=False,
    )
have = [k for k in DOCS if (folder / f"{k}.pdf").exists() and (folder / f"{k}.pdf").read_bytes()[:4] == b"%PDF"]
print("missing:", sorted(set(DOCS) - set(have)))
run(f"{W}/dm/bin/python {W}/read.py {W}/texts.json " + " ".join(f"{folder}/{k}.pdf" for k in have))
texts = json.loads((W / "texts.json").read_text())
(W / "docs.json").write_text(
    json.dumps([{"id": k, "title": DOCS[k][0], "text": texts[f"{folder}/{k}.pdf"]} for k in have])
)

# %% [markdown]
# ## Ask

# %%
r = subprocess.run(
    [PY, f"{W}/traffic.py", *map(str, (CONVERSATIONS, SEED, PEOPLE, MINUTES))],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV | {"STARTED": str(START)},
)  # fmt: skip
print(r.stdout[-6000:])
print(urllib.request.urlopen("http://127.0.0.1:9000/v1/health").read().decode())
time.sleep(5)
gateway.terminate()
gateway.wait(30)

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
info = {
    "distill": run(f"git -C {W}/distill rev-parse HEAD").strip(),
    "documind": run(f"git -C {W}/documind rev-parse HEAD").strip(),
    "model": f"{REPO}/{FILE}",
    "llama_cpp": LLAMA,
    "copies": len(PORTS),
    "seed": SEED,
    "calls": len(calls),
    "minutes": round((time.time() - START) / 60, 1),
}
(OUT / "about.json").write_text(json.dumps(info, indent=1))
print(info)
subprocess.run("pkill llama-server; pkill -f uvicorn", shell=True)
