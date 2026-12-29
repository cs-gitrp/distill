# %% [markdown]
# # Who can check a claim?
#
# DocuMind asks a large model whether the document supports what an answer says. That is two fifths of its bill, and the
# large model is no safe teacher for it: it called true sentences unsupported because they lacked a citation. So before
# anything is trained, everybody sits one exam whose truth doesn't come from any of them (ADR-0026):
#
# - **certain**: sentences copied from a document, and the same with another number, a "not", or from another page.
#   They come from [DocuMind's own tests](https://github.com/cs-gitrp/documind-backend), from four documents that its
#   small checker never saw.
# - **people**: claims of Wikipedia about the pages they cite, and what people said of them
#   ([WiCE](https://github.com/ryokamoi/wice), ODC-BY; with the passages people found their evidence in, which its
#   authors call oracle retrieval), and 72 claims about DocuMind's documents that were labelled by hand.
#
# Who sits it: DocuMind's checker as it is (gpt-oss-20b, its own prompt, its own check of the quote), DocuMind's small
# model, four small open ones made for this, and one that is wrong on purpose and only counts words. The small ones give
# a score; from where on it means yes is chosen on other claims, by a rule that is in the code.
#
# What each of them said is written down when it is done, and a run takes what the earlier runs attached to it have
# written. So whoever needs no card sits it on a machine without one, and a run that ends early costs only what it was
# at. The one that has them all, its own and the earlier ones, says what came out.
#
# FactCG was first asked in MiniCheck's words instead of its makers' own, and was near chance. That was our mistake, so
# what it said then doesn't count and it is asked again (`evals/bars/2026-12-29-phase2-verify-added-1.json`).
#
# Without a card for those that need one, or without a plan in the ledger, it is a `REHEARSAL`, which can't become a
# result.

# %%
DISTILL = "main"
DOCUMIND = "a77a17c"  # the first with the repaired comparison of quotes (ADR-0026)
WICE = "ddeb6c183665e2a20c5f03c5aa07f03888b9870f"
BIG, BIG_REVISION = "ggml-org/gpt-oss-20b-GGUF", "41e8a94d15d62070b36cf4553a0250717ecf46b8"
SMALL = {  # name: (repository, revision, how it wants to be asked)
    "minicheck-t5": ("lytang/MiniCheck-Flan-T5-Large", "96eafd01cee2d16cf81aaa2fb226b14f422a37b3", "t5"),
    "minicheck-deberta": ("lytang/MiniCheck-DeBERTa-v3-Large", "2f2d01a54fa022a7ffadb76260e1ea8bc88c82bb", "pair"),
    "factcg": ("yaxili96/FactCG-DeBERTa-v3-Large", "0430e3509dbd28d2dff7a117c0eae25359ff3e80", "choose"),
    "hhem": ("vectara/hallucination_evaluation_model", "de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8", "hhem"),
}
LLAMA = "b13683"
PARTS = "minicheck-t5 minicheck-deberta factcg hhem documind-large documind-small"  # who sits it here, or "none"
SLOTS = 4  # questions at once on each card
MINUTES = 60  # that the large model gets for its questions
ENDS = 150  # minutes from the start: Kaggle keeps nothing of a run that it has to stop
REHEARSAL = False

# %%
import gzip, hashlib, json, os, random, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

START = time.time()
OUT, W = Path("/kaggle/working"), Path("/tmp/w")
W.mkdir(exist_ok=True)
GPUS = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("Tesla T4")
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"}
LARGE, OWN = "documind-large", "documind-small"
EVERYBODY = [*SMALL, LARGE, OWN]
HERE = [] if PARTS == "none" else PARTS.split()
if strange := set(HERE) - set(EVERYBODY):
    raise SystemExit(f"nobody is called {strange}")
CARDS = bool(set(HERE) - {OWN})  # whether somebody here needs one
REHEARSAL |= CARDS and not GPUS
if CARDS and GPUS == 1:
    raise SystemExit("this needs both cards")
print("GPUs:", GPUS, "| rehearsal:", REHEARSAL, "| here:", HERE)


def left():
    """Seconds."""
    return max(1.0, START + 60 * ENDS - time.time())


def run(cmd, env=ENV):
    t = time.time()
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    print(f"$ {cmd[:150]}\n{r.stdout[-2500:]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode:
        raise SystemExit("stopped")
    return r.stdout


for repo, folder, at in (("distill", "distill", DISTILL), ("documind-backend", "documind", DOCUMIND)):
    run(f"git clone -q https://github.com/cs-gitrp/{repo} {W}/{folder} && cd {W}/{folder} && git checkout -q {at}")
sys.path[:0] = [f"{W}/distill/backend/{part}/src" for part in ("core", "evals", "learning")]

# %% [markdown]
# ## The exam, and the claims that only choose the cut

# %%
from distill_evals import claims as C
from distill_evals.ledger import read

for kind in ("claim", "subclaim"):
    for part in ("dev", "test"):
        url = f"https://raw.githubusercontent.com/ryokamoi/wice/{WICE}/data/entailment_retrieval/{kind}/{part}.jsonl"
        urllib.request.urlretrieve(url, W / f"{kind}-{part}.jsonl")
DATA = W / "documind" / "training" / "m2_verifier" / "data"


def rows_of(path):
    opened = gzip.open if path.suffix == ".gz" else open
    with opened(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def wice(part):
    whole = C.from_wice(rows_of(W / f"claim-{part}.jsonl"), "claim")
    return whole + C.from_wice(rows_of(W / f"subclaim-{part}.jsonl"), "part of a claim")


by_hand = [r | {"kind": "answer"} for r in rows_of(DATA / "human_test.jsonl")]
by_hand = [replace(c, part="people") for c in C.from_pairs(by_hand, "hand", "human_label", "kind")]
EXAM = [*C.from_pairs(rows_of(DATA / "held.jsonl.gz"), "certain", "label", "kind"), *wice("test"), *by_hand]
other = rows_of(DATA / "augmented.jsonl.gz")
random.Random(0).shuffle(other)
CHOOSING = [*C.from_pairs(other[:900], "choosing", "label", "kind"), *wice("dev")]


def name_of(calls):
    return "sha256:" + hashlib.sha256(repr(calls).encode()).hexdigest()


def of(calls, part=None):
    return [s for c in calls if part in (None, c.part) for s in c.statements]


NAME = name_of(EXAM)
sizes = {p: {t: sum(s.truth == t for s in of(EXAM, p)) for t in ("yes", "partial", "no")} for p in C.PARTS}
print(NAME, len(EXAM), "calls", sizes, "| to choose the cut:", len(of(CHOOSING)))
PLAN = None
if not REHEARSAL:
    entries = read(W / "distill" / "results" / "ledger.jsonl")
    ended = {e.body["of"] for e in entries if e.kind == "result"}
    plans = [e for e in entries if e.kind == "preregister" and e.body.get("dataset") == NAME and e.seq not in ended]
    if len(plans) != 1:
        raise SystemExit(f"{len(plans)} open plans in the ledger for this exam")
    PLAN = plans[0]
    mine = {"big": f"{BIG}@{BIG_REVISION}", "small": {n: f"{r}@{v}" for n, (r, v, _) in SMALL.items()}, "app": DOCUMIND}
    if other := {k: (v, PLAN.body["who"][k]) for k, v in mine.items() if PLAN.body["who"][k] != v}:
        raise SystemExit(f"the plan is for others: {other}")
    print("plan: entry", PLAN.seq, "of", PLAN.at)
else:  # a few of every kind
    few = random.Random(1)
    kinds = [[c for c in EXAM if c.id.startswith(k)] for k in ("certain-", "claim-", "part", "hand-")]
    EXAM = [c for kind in kinds for c in few.sample(kind, 4)]
    CHOOSING = few.sample(CHOOSING, 16)
for name, calls in (("exam", EXAM), ("choosing", CHOOSING)):
    asked = [(c.id, c.passages, [[s.id, s.text, s.cites] for s in c.statements]) for c in calls]
    asked = [dict(zip(("id", "passages", "statements"), a, strict=True)) for a in asked]
    (W / f"{name}.json").write_text(json.dumps(asked))
WHO_IS = {n: f"{r}@{v}" for n, (r, v, _) in SMALL.items()} | {LARGE: f"{BIG}@{BIG_REVISION}, {DOCUMIND}", OWN: DOCUMIND}
ASKED = {"exam": name_of(EXAM), "choosing": name_of(CHOOSING), "rehearsal": REHEARSAL}
HOW = {"factcg": SMALL["factcg"][2]}  # its first answers were to another question and don't count
DONE = {}


def keep(name, said):
    """Beside the others in the output, with what was asked and who it was."""
    DONE[name] = said
    part = {"who": WHO_IS[name], "asked": ASKED, "how": HOW.get(name), "said": said}
    (OUT / f"part-{name}.json").write_text(json.dumps(part))
    print(f"{name} is done after {(time.time() - START) / 60:.1f} min", flush=True)


for name in EVERYBODY:
    found = {p.read_bytes() for p in Path("/kaggle/input").rglob(f"part-{name}.json")}
    found = {b for b in found if json.loads(b).get("how") == HOW.get(name)}
    if not found:
        continue
    if len(found) > 1:
        raise SystemExit(f"{name} sat it twice, with different answers: attach one of them")
    part = json.loads(found.pop())
    if (part["who"], part["asked"]) != (WHO_IS[name], ASKED):
        raise SystemExit(f"{name} was asked something else, or was somebody else: {part['who']} {part['asked']}")
    keep(name, part["said"])
HERE = [n for n in HERE if n not in DONE]
print("from earlier runs:", list(DONE), "| to do:", HERE)

# %% [markdown]
# ## The small ones
# Each is asked the way its makers do it. They read a few hundred words at a time, so a claim gets the best score of any
# piece of the passages it cites.

# %% file: /tmp/w/small.py
"""python small.py <name> <repository> <revision> <t5|pair|choose|hhem> <out.json>: a score for every statement."""

import json
import sys
import time

import torch
from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer

name, repo, revision, how, out = sys.argv[1:]
device = "cuda" if torch.cuda.is_available() else "cpu"
at = {"revision": revision}
if how == "hhem":
    tok = AutoTokenizer.from_pretrained("google/flan-t5-base", revision="7bcac572ce56db69c1ea7c8af255c5d7c9672fc2")
    model = AutoModelForSequenceClassification.from_pretrained(repo, trust_remote_code=True, **at)
elif how == "t5":
    tok = AutoTokenizer.from_pretrained(repo, **at)
    model = AutoModelForSeq2SeqLM.from_pretrained(repo, **at)
else:
    tok = AutoTokenizer.from_pretrained(repo, **at)
    config = AutoConfig.from_pretrained(repo, num_labels=2, **at)
    model = AutoModelForSequenceClassification.from_pretrained(repo, config=config, **at)
model = model.float().to(device).eval()
# words read at once; 400 tokens for those that read pairs
MOST = {"t5": 500, "pair": 300, "choose": 300, "hhem": 500}[how]


def pieces(passages):
    """Passages one after the other, up to that many words. A longer one is cut."""
    now, size = [], 0
    for p in passages:
        words = p.split()
        for part in [words[i : i + MOST] for i in range(0, len(words), MOST)]:
            if now and size + len(part) > MOST:
                yield " ".join(now)
                now, size = [], 0
            now.append(" ".join(part))
            size += len(part)
    if now:
        yield " ".join(now)


@torch.no_grad()
def score(texts):
    x = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
    if how == "t5":
        start = torch.zeros((len(texts), 1), dtype=torch.long, device=device)
        logits = model(**x, decoder_input_ids=start).logits[:, 0, [3, 209]]  # its words for no and yes
    else:
        logits = model(**x).logits
        if how == "hhem" and logits.dim() == 3:
            logits = logits[:, 0, :]
    return logits.float().softmax(-1)[:, 1].tolist()


def ask(piece, claim):
    if how == "hhem":
        question = "<pad> Determine if the hypothesis is true given the premise?"
        return f"{question}\n\nPremise: {piece}\n\nHypothesis: {claim}"
    if how == "choose":
        question = f'Choose your answer: based on the paragraph above can we conclude that "{claim}"?'
        return f"{piece}\n\n{question}\n\nOPTIONS:\n- Yes\n- No\nI think the answer is "
    return ("predict: " if how == "t5" else "") + piece + tok.eos_token + claim


def batches(todo):
    """At most 16 at once, and fewer long ones: what they take grows with the square of the longest. 300 words can be
    1,800 tokens, and 16 of those don't fit on the card."""
    now, longest = [], 0
    for i, text in todo:
        size = min(2048, len(tok(text).input_ids))
        if now and (len(now) == 16 or (len(now) + 1) * max(longest, size) ** 2 > 16 * 700**2):
            yield now
            now, longest = [], 0
        now.append((i, text))
        longest = max(longest, size)
    if now:
        yield now


scores, took = {}, []
for part in ("choosing", "exam"):
    for call in json.load(open(f"/tmp/w/{part}.json")):
        began = time.perf_counter()
        cited = [(i, text, [call["passages"][c - 1] for c in cites]) for i, text, cites in call["statements"]]
        todo = [(i, ask(p, text)) for i, text, passages in cited for p in pieces(passages)]
        for batch in batches(todo):
            for (i, _), s in zip(batch, score([t for _, t in batch]), strict=True):
                scores[i] = max(s, scores.get(i, 0.0))
        took.append(time.perf_counter() - began)
size = sum(p.numel() for p in model.parameters())
json.dump({"scores": scores, "seconds": took, "parameters": size, "on": device}, open(out, "w"))
print(name, len(scores), "scores,", round(sum(took)), "s on", device, "|", f"{size / 1e6:.0f}M parameters")

# %%
FAILED = {}


def sits(name, cmd, env, out, cwd=None):
    """Lets one of them answer everything, and keeps it."""
    try:
        r = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=cwd, timeout=left()
        )
    except subprocess.TimeoutExpired:
        FAILED[name] = "stopped for time"
        return
    print(r.stdout[-1500:], flush=True)
    if r.returncode:
        FAILED[name] = r.stdout.strip().splitlines()[-1][:300]
    else:
        keep(name, json.loads(out.read_text()))


def small(card):
    """Whoever is next, until nobody is left."""
    while waiting:
        name = waiting.pop(0)
        cmd = [sys.executable, f"{W}/small.py", name, *SMALL[name], f"{W}/{name}.json"]
        sits(name, cmd, ENV | {"CUDA_VISIBLE_DEVICES": str(card)}, W / f"{name}.json")


# DocuMind and the large model are fetched meanwhile
LL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA}"
TARS = [f"llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"cudart-llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64.tar.gz"]
fetch = [
    f"{sys.executable} -m pip install -q uv && cd {W}/documind && uv venv -q -p 3.11 {W}/dm && "
    f"uv pip install -q -p {W}/dm/bin/python -r requirements.txt",
]
fetch = fetch if {LARGE, OWN} & set(HERE) else []
if GPUS and LARGE in HERE:
    fetch += [
        f"mkdir -p {W}/llama && " + " && ".join(f"curl -sSfL {LL}/{t} | tar xz -C {W}/llama" for t in TARS),
        f"curl -sSfL -o {W}/big.gguf https://huggingface.co/{BIG}/resolve/{BIG_REVISION}/gpt-oss-20b-MXFP4.gguf",
    ]
waiting = [n for n in SMALL if n in HERE]
with ThreadPoolExecutor(5) as pool:
    jobs = [pool.submit(run, cmd) for cmd in fetch] + [pool.submit(small, c) for c in range(max(1, GPUS))]
    for job in jobs:
        job.result()
print("not done:", FAILED or "none")

# %% [markdown]
# ## DocuMind's own two
# Its small model on this machine's processor, as the app runs it. Its large one behind the app's own prompt and its own
# reading of the reply, where a yes needs a quote that really is in the passages.

# %% file: /tmp/w/app.py
"""python app.py small|big: DocuMind's code, pinned, with its answers written down."""

import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.getcwd())
ports = [int(p) for p in os.environ["PORTS"].split(",")]
until = time.time() + float(os.environ["SECONDS"])
calls = {name: json.load(open(f"/tmp/w/{name}.json")) for name in ("exam", "choosing")}


def small():
    from services import verifier

    model = verifier.get_model()
    if model is None:
        raise SystemExit("DocuMind's small model did not load")
    yes, out = model.labels.index("yes"), {"scores": {}, "said": {}, "seconds": []}
    for name in ("choosing", "exam"):
        for call in calls[name]:
            began = time.perf_counter()
            for i, text, cites in call["statements"]:
                passages = [call["passages"][c - 1] for c in cites]
                p = model.probs([(" ".join(x.split()), text) for x in passages])
                out["scores"][i], out["said"][i] = float(p[:, yes].max()), model.judge(text, passages).label
            out["seconds"].append(time.perf_counter() - began)
    return out | {"yes_at": model.yes_at}


def big():
    from services import structured

    here, turn, lock = threading.local(), iter(range(10**9)), threading.Lock()

    def complete(role, messages, temperature=0.0, max_tokens=3000, **_):
        with lock:
            port = ports[next(turn) % len(ports)]
        body = {"model": "big", "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        url, kind = f"http://127.0.0.1:{port}/v1/chat/completions", {"content-type": "application/json"}
        req = urllib.request.Request(url, json.dumps(body).encode(), kind)
        with urllib.request.urlopen(req, timeout=900) as r:
            d = json.load(r)
        here.used = [here.used[0] + d["usage"]["prompt_tokens"], here.used[1] + d["usage"]["completion_tokens"]]
        return d["choices"][0]["message"]["content"] or "", None

    structured.complete = complete

    def one(call):
        if time.time() > until:
            return None
        began, here.used = time.perf_counter(), [0, 0]
        passages = [{"page": n, "chunk": p} for n, p in enumerate(call["passages"], start=1)]
        labels = structured.llm_verify_statements([(text, cites) for _, text, cites in call["statements"]], passages)
        took = time.perf_counter() - began
        return {"id": call["id"], "said": dict(zip([s[0] for s in call["statements"]], labels or [], strict=False)),
                "seconds": round(took, 3), "tokens": here.used}  # fmt: skip

    with ThreadPoolExecutor(int(os.environ["AT_ONCE"])) as pool:
        return list(pool.map(one, calls["exam"]))


json.dump({"small": small, "big": big}[sys.argv[1]](), open(f"/tmp/w/app-{sys.argv[1]}.json", "w"))
print(sys.argv[1], "done")

# %% file: /tmp/w/script.py
"""Stands in for the large model in a check without a card. It quotes the first words of the first passage."""

import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Answer(BaseHTTPRequestHandler):
    def do_POST(self):
        prompt = json.loads(self.rfile.read(int(self.headers["content-length"])))["messages"][-1]["content"]
        quote = " ".join(re.search(r">>>\n(.*?)<<<END", prompt, re.S)[1].split()[:12])
        numbers = re.findall(r"^(\d+)\. .*\(cites: ", prompt, re.M)
        said = json.dumps({"results": [{"id": int(n), "supported": "yes", "evidence": quote} for n in numbers]})
        usage = {"prompt_tokens": len(prompt) // 4, "completion_tokens": len(said) // 4}
        body = json.dumps({"choices": [{"message": {"content": said}}], "usage": usage}).encode()
        self.send_response(200)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Answer).serve_forever()

# %%
PORTS, servers = [8100, 8101], []
LOGS = {p: W / f"big-{p}.log" for p in PORTS}
APP = ENV | {
    "PORTS": ",".join(map(str, PORTS)), "AT_ONCE": str(SLOTS * len(PORTS)), "SECONDS": str(60 * MINUTES),
    "VERIFIER_THREADS": "3", "DATABASE_URL": "sqlite:////tmp/w/app.db",
}  # fmt: skip


def app(part, name):
    sits(name, [f"{W}/dm/bin/python", f"{W}/app.py", part], APP, W / f"app-{part}.json", f"{W}/documind")


def answers(port, seconds=600):
    """A real question: a server can say it is well while its model is not on the card."""
    say = "Say yes.\n<<<PASSAGE [1] page 1 x>>>\nyes yes yes\n<<<END x>>>\n1. yes (cites: 1)"
    body = {"model": "big", "messages": [{"role": "user", "content": say}], "max_tokens": 200}
    url, since = f"http://127.0.0.1:{port}/v1/chat/completions", time.time()
    while True:
        try:
            req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
            t = time.perf_counter()
            with urllib.request.urlopen(req, timeout=300) as r:
                words = json.load(r)["usage"]["completion_tokens"]
            return words / (time.perf_counter() - t)
        except OSError:
            if time.time() - since > seconds or any(p.poll() is not None for p in servers):
                raise SystemExit(f"no answer on {port}\n" + LOGS[port].read_text()[-3000:]) from None
            time.sleep(3)


if OWN in HERE:
    app("small", OWN)
if LARGE in HERE:
    if GPUS:
        server = run(f"find {W}/llama -name llama-server -type f | head -1").strip()
        libs = [*sorted({str(p.parent) for p in (W / "llama").rglob("*.so*")}), os.environ.get("LD_LIBRARY_PATH", "")]
        libs = ":".join(filter(None, [*libs, "/usr/local/nvidia/lib64"]))
        asks = ["-np", str(SLOTS), "-c", str(8192 * SLOTS), "--jinja", "-ngl", "99"]
        asks += ["--chat-template-kwargs", '{"reasoning_effort": "low"}']  # as DocuMind asks Groq for it
        cmds = [[server, "-m", f"{W}/big.gguf", "--port", str(p), *asks] for p in PORTS]
        envs = [ENV | {"CUDA_VISIBLE_DEVICES": str(c), "LD_LIBRARY_PATH": libs} for c in (0, 1)]
    else:
        cmds, envs = [[sys.executable, f"{W}/script.py", str(p)] for p in PORTS], [ENV, ENV]
    for port, cmd, env in zip(PORTS, cmds, envs, strict=True):
        servers.append(subprocess.Popen(cmd, stdout=open(LOGS[port], "w"), stderr=subprocess.STDOUT, env=env))
    first = [answers(p) for p in PORTS]  # the first answer of a fresh server is slow, once
    speed = [answers(p) for p in PORTS]
    print("tokens a second, alone:", [round(s, 1) for s in speed])
    if GPUS and min(speed) < 15:
        raise SystemExit("too slow: the model is not on the cards")
    app("big", LARGE)
    for p in servers:
        p.terminate()

# %% [markdown]
# ## What came out


# %%
def middle(seconds):
    s = sorted(seconds)
    return {"p50": round(s[len(s) // 2], 4), "p95": round(s[min(len(s) - 1, int(len(s) * 0.95))], 4)}


def conclude():
    app_small, asked = DONE[OWN], DONE[LARGE]
    left_out = {c.id for c, a in zip(EXAM, asked, strict=True) if a is None}
    SAT = [c for c in EXAM if c.id not in left_out]
    print(len(left_out), "calls left out for time")
    ORIGINAL = {i: label for a in asked if a for i, label in a["said"].items()}
    SCORES = {"documind-small": app_small["scores"]}
    SCORES |= {n: DONE[n]["scores"] for n in SMALL}
    SCORES[C.COUNTER] = {
        s.id: C.overlap(s.text, [c.passages[n - 1] for n in s.cites]) for c in [*EXAM, *CHOOSING] for s in c.statements
    }
    SAID, CUTS = {C.ORIGINAL: ORIGINAL}, {}
    for name, scores in SCORES.items():
        CUTS[name] = {"yes_from": C.cut(scores, of(CHOOSING)), "sure_from": C.sure(scores, of(CHOOSING))}
        SAID[name] = {s.id: "yes" if scores[s.id] >= CUTS[name]["yes_from"] else "no" for s in of(SAT)}
        SAID[C.then(name)] = C.first_then({s.id: scores[s.id] for s in of(SAT)}, CUTS[name]["sure_from"], ORIGINAL)
    sure_yes = {i: score if app_small["said"][i] == "yes" else 0.0 for i, score in SCORES["documind-small"].items()}
    SAID["as the app runs it"] = C.first_then({s.id: sure_yes[s.id] for s in of(SAT)}, app_small["yes_at"], ORIGINAL)

    WHO = C.compare(SAID, SAT)
    # a call that was left out for time is as good as one without an answer
    MISSING = sum(s.id not in ORIGINAL for s in of(EXAM)) / len(of(EXAM))
    small = [n for n in SCORES if n != C.COUNTER]
    VERDICT = C.decide(WHO, small, MISSING)
    STRICTER = C.decide(WHO, small, MISSING, [n for n in small if CUTS[n]["sure_from"] is None])

    took = {n: middle(DONE[n]["seconds"]) | {"on": DONE[n]["on"], "parameters": DONE[n]["parameters"]} for n in SMALL}
    took |= {"documind-small": middle(app_small["seconds"]) | {"on": "cpu"}}
    took |= {"original": middle([a["seconds"] for a in asked if a]) | {"on": f"{SLOTS} at once on each card"}}
    report = {
        "rehearsal": REHEARSAL,
        "plan": PLAN and PLAN.hash,
        "exam": NAME,
        "distill": run(f"git -C {W}/distill rev-parse HEAD").strip(),
        "documind": DOCUMIND,
        "wice": WICE,
        "sizes": sizes,
        "calls": len(EXAM),
        "left_out_for_time": len(left_out),
        "cuts": CUTS,
        "documind_small_yes_at": app_small["yes_at"],
        "no_answer_of_the_original": round(MISSING, 4),
        "verdict": {"outcome": "rehearsal"} if REHEARSAL else VERDICT,
        "verdict_without_pairs_that_change_nothing": {"outcome": "rehearsal"} if REHEARSAL else STRICTER,
        "calls_saved": {n: round(C.calls_saved(s, CUTS[n]["sure_from"], SAT), 4) for n, s in SCORES.items()},
        "tokens_a_call": [round(sum(a["tokens"][k] for a in asked if a) / len(SAT), 1) for k in (0, 1)],
        "seconds_a_call": took,
        "who": WHO,
    }
    with open(OUT / "said.jsonl", "w", encoding="utf-8") as f:  # ids and verdicts, without the texts
        for c in SAT:
            for s in c.statements:
                row = {"id": s.id, "call": c.id, "part": c.part, "kind": s.kind, "group": s.group, "truth": s.truth}
                row |= {"original": ORIGINAL.get(s.id), "scores": {n: round(x[s.id], 5) for n, x in SCORES.items()}}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (OUT / "summary.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    for name, parts in report["who"].items():
        print(f"{name:44}", {p: {k: v["value"] for k, v in x["alone"].items()} for p, x in parts.items()})
    print("calls saved:", report["calls_saved"], "\ncuts:", CUTS, "\nverdict:", report["verdict"])
    print(f"{(time.time() - START) / 60:.1f} min")


if missing := [n for n in EVERYBODY if n not in DONE]:
    print("still to sit it:", missing, "| not done here:", FAILED or "none")
else:
    conclude()
