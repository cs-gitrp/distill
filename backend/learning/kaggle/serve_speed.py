# %% [markdown]
# # Which way of serving a small model is quick enough?
#
# Before anything is trained: can a Qwen3.5 student answer one question on one T4 within the time that was registered
# (`limits` in the plan, `results/ledger.jsonl` of [cs-gitrp/distill](https://github.com/cs-gitrp/distill)), and what
# does a question cost when many come at once? **This measures speed only, with models as they were published. It says
# nothing about how good an answer is, and moves no bar.**
#
# - The questions are real development questions, asked as in the exam. The goldens lie in the same folder and are never
#   opened.
# - An untrained model writes other replies than a trained one, and shorter or longer ones. So each setup is also timed
#   with replies exactly as long as the teacher's. Where words are guessed ahead ("drafts"), the words matter too: vLLM
#   can be held to the teacher's very words, which is as near to a trained student as this gets. llama.cpp can't
#   without slowing down, so there it is the length only.
# - Every setup is a server of its own. One that fails leaves its reason behind, and the others go on.
# - Two cards work side by side, one server on each. At the end the reference and the quickest are timed again with the
#   other card empty: those are the numbers to go by, and they show what a neighbour does.
#
# What has to be known about the setups:
#
# - **Other weights give other answers**: 8 bits, 4 bits, and the 0.8B, which is another model. Such a student would sit
#   the exam in exactly that form. Drafts are checked against the model itself and are meant to change nothing; how many
#   replies stay the same is counted.
# - **MTP** drafts with a small extra head that Qwen trained along. Training by LoRA leaves it as it was, and
#   transformers drops it when it loads a model, so it would have to be put back into a trained student's files.
# - Without a card, stand-ins answer, and only the way through is checked.

# %%
DISTILL = "main"
VLLM = "0.34.0"
LLAMA = "b13683"
TWO = ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc")
SMALLER = ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17")
FOUR_BIT = ("cyankiwi/Qwen3.5-2B-AWQ-4bit", "1dce6b2185f80493552999bc739e923db9f73240")
TWO_GGUF = ("unsloth/Qwen3.5-2B-MTP-GGUF", "e05864f8066d874d5f85aaff007ae57a2a7d1efe")
SMALLER_GGUF = ("unsloth/Qwen3.5-0.8B-MTP-GGUF", "cf8a611f6ed2c2060046219a19f12cd3d5ecd67c")
LOADS = (1, 2, 4, 8, 16, 32)  # questions in flight
ASKED = 100  # questions at each load, at least
FEWER = 30  # questions for a look at one thing with one question in flight
AGAIN = 2  # the quickest with the 2B and as many with the 0.8B are timed again alone, after the reference
LAST = 34  # minutes from the start of the job: no setup begins after this side by side,
END = 45  # and none alone that would not be over by then

# %%
import http.client, json, os, re, shutil, signal, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from itertools import zip_longest
from pathlib import Path

START = time.time()
OUT, W = Path("/kaggle/working"), Path("/tmp/w")
CURL = "curl -sSfL --retry 8 --retry-all-errors"  # a server hangs up now and then, and a card costs hours
W.mkdir(exist_ok=True)
GPUS = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("Tesla T4")
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"}
if not GPUS:
    LOADS, ASKED, FEWER = (1, 2, 4), 12, 6  # and only a few questions
elif GPUS < 2:
    raise SystemExit("this needs both cards")
print("GPUs:", GPUS, "| processors:", os.cpu_count())


def minutes():
    return (time.time() - START) / 60


def only(name):
    """The one file with this name. Two different ones: nobody knows which was meant."""
    found = {p.read_bytes(): p for p in Path("/kaggle/input").rglob(name)}
    if len(found) != 1:
        raise SystemExit(f"{name}: {len(found)} different ones attached")
    return next(iter(found.values()))


def rows_of(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


DATASET, DEV = json.loads(only("dataset.json").read_text(encoding="utf-8")), rows_of(only("dev.jsonl"))
if {source for part in DATASET["by_source"].values() for source in part} != {"synthetic"}:
    raise SystemExit("real people's conversations: this job writes down what it is told")


def run(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV)
    print(f"$ {cmd[:150]}\n{r.stdout[-1500:]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode:
        raise SystemExit("stopped in the setup")
    return r.stdout


run(f"git clone -q https://github.com/cs-gitrp/distill {W}/distill && cd {W}/distill && git checkout -q {DISTILL}")
sys.path[:0] = [f"{W}/distill/backend/{part}" for part in ("tools", "learning/src", "core/src", "evals/src")]
from distill_evals.ledger import read
from distill_evals.rungs import INSTRUCTIONS, plan_of
from distill_learning.rewrite import ASKS
from make_card import costs, running_at

PLAN = plan_of(read(W / "distill" / "results" / "ledger.jsonl"), "documind/rewrite", DATASET["id"], INSTRUCTIONS).body
LIMITS, TOKENS, PRICES = PLAN["limits"], PLAN["original"]["tokens"], PLAN["prices"]
print("limits:", LIMITS, "| machine:", PRICES["machine"]["usd_per_hour"], "USD an hour")

# %% [markdown]
# ## Install

# %%
PY = "/tmp/vllm/bin/python"
LL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA}"
TARS = [f"llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"cudart-llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64.tar.gz"]
FILES = [(*repo, f"{name}-{bits}.gguf") for repo, name, bits in (
    (TWO_GGUF, "Qwen3.5-2B", "Q8_0"), (TWO_GGUF, "Qwen3.5-2B", "Q4_K_M"),
    (SMALLER_GGUF, "Qwen3.5-0.8B", "Q8_0"), (SMALLER_GGUF, "Qwen3.5-0.8B", "Q4_K_M"),
)]  # fmt: skip
if GPUS:
    run(f"{sys.executable} -m pip install -q uv")
    jobs = [
        f"uv venv -q -p {sys.executable} /tmp/vllm && uv pip install -q -p {PY} vllm=={VLLM} "
        f"--extra-index-url https://wheels.vllm.ai/{VLLM}/cu130 --torch-backend=cu130",
        f"mkdir -p {W}/llama && "
        + " && ".join(f"{CURL} -o {W}/{t} {LL}/{t} && tar xzf {W}/{t} -C {W}/llama" for t in TARS),
        *(f"{CURL} -o {W}/{name} https://huggingface.co/{repo}/resolve/{at}/{name}" for repo, at, name in FILES),
    ]
    with ThreadPoolExecutor(len(jobs)) as pool:
        list(pool.map(run, jobs))
    # Qwen3.5's kernels are linked with -lcuda; Kaggle has the driver under another name (see spike_a_serve)
    found = subprocess.run(
        "find / -name 'libcuda.so.1' -not -path '/proc/*' 2>/dev/null", shell=True, capture_output=True, text=True
    ).stdout.split()
    lib = Path("/tmp/lib")
    lib.mkdir(exist_ok=True)
    (lib / "libcuda.so").unlink(missing_ok=True)
    (lib / "libcuda.so").symlink_to(found[0])
    ENV["LIBRARY_PATH"] = f"{lib}:{ENV.get('LIBRARY_PATH', '')}".rstrip(":")

# %% [markdown]
# ## The kernels that a T4 has to build
# vLLM's Qwen3.5 takes its norms from FlashInfer, which publishes them ready-made from the next generation of cards on.
# For a T4 they are built at the first start of a server, which took 8 minutes in spike A. They are built here instead,
# before anything is timed, and kept: a later job that attaches this one's output finds them there.

# %% file: /tmp/w/norms.py
import shutil
from pathlib import Path

import flashinfer
from flashinfer.jit import env
from flashinfer.jit.norm import gen_norm_module

name = f"flashinfer-{flashinfer.__version__}-norm-sm75.so"
ready = env.FLASHINFER_AOT_DIR / "norm" / "norm.so"  # what lies here is loaded as it is
ready.parent.mkdir(parents=True, exist_ok=True)
if kept := list(Path("/kaggle/input").rglob(name)):
    built = kept[0]
else:
    norms = gen_norm_module()
    norms.build()
    built = norms.jit_library_path
    shutil.copy(built, f"/kaggle/working/{name}")
shutil.copy(built, ready)
gen_norm_module().build_and_load()
print("norms from", built)

# %%
if GPUS:
    get = "from huggingface_hub import snapshot_download as get; get('{}', revision='{}')"
    jobs = [f"CUDA_VISIBLE_DEVICES=0 {PY} {W}/norms.py"]
    jobs += [f'{PY} -c "{get.format(*weights)}"' for weights in (TWO, SMALLER, FOUR_BIT)]
    with ThreadPoolExecutor(len(jobs)) as pool:
        list(pool.map(run, jobs))
print(f"ready after {minutes():.1f} min")

# %% [markdown]
# ## The setups
# How far ahead to guess was worked out before, on paper: the teacher's replies to these questions, in Qwen's tokens,
# would take 25 steps of the model in the middle case and 37 in the 95% one. Copying from the chat as vLLM does it,
# after 1 to 3 words that were there before, takes 12 and 20. Its default, 5 words, takes 20 and 32.
#
# llama.cpp has to go back to a saved state when a draft was only partly right, which costs a second step, so there it
# copies only after 3 words. With MTP next to it, it can step back up to `--spec-draft-n-max` words for free.

# %%
DRAFTS = {
    "mtp-1": {"method": "mtp", "num_speculative_tokens": 1},
    "mtp-2": {"method": "mtp", "num_speculative_tokens": 2},
    "copy": {"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_min": 1, "prompt_lookup_max": 3},
    "llama-copy": "--spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 8",
    "llama-copy+mtp": "--spec-type ngram-simple,draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.5 "
    "--spec-ngram-simple-size-n 2 --spec-ngram-simple-size-m 4",
}
DRAFTS["llama-copy+mtp, picked on the card"] = DRAFTS["llama-copy+mtp"] + " --backend-sampling"
Q8, Q4, SMALLER_Q8, SMALLER_Q4 = FILES


@dataclass(frozen=True)
class Setup:
    name: str
    server: str
    weights: tuple
    drafts: str = ""  # one of DRAFTS, or "best": the quickest of those that this server was tried with
    changes: str = ""  # why its answers are not those of the reference


EIGHT, FOUR, OTHER = "8-bit weights", "4-bit weights", "another, smaller model"
SETUPS = [  # in this order, as cards get free: what comes last is dropped first when time runs out
    Setup("2b", "vllm", TWO),  # the reference: the exam's
    Setup("2b-q8", "llama", Q8, changes=EIGHT),
    Setup("2b-q8-copy", "llama", Q8, "llama-copy", EIGHT),
    Setup("2b-q4", "llama", Q4, changes=FOUR),
    Setup("2b-q4-copy", "llama", Q4, "llama-copy", FOUR),
    Setup("2b-q4-copy-mtp", "llama", Q4, "llama-copy+mtp", FOUR),
    Setup("2b-q4-copy-mtp-card", "llama", Q4, "llama-copy+mtp, picked on the card", FOUR),
    Setup("2b-copy", "vllm", TWO, "copy"),
    Setup("2b-mtp1", "vllm", TWO, "mtp-1"),
    Setup("0.8b-q4-best", "llama", SMALLER_Q4, "best", f"{OTHER}, {FOUR}"),
    Setup("0.8b-q8-best", "llama", SMALLER_Q8, "best", f"{OTHER}, {EIGHT}"),
    Setup("2b-mtp2", "vllm", TWO, "mtp-2"),
    Setup("2b-4bit", "vllm", FOUR_BIT, changes=FOUR),
    Setup("0.8b", "vllm", SMALLER, changes=OTHER),
    Setup("0.8b-best", "vllm", SMALLER, "best", OTHER),
    Setup("2b-4bit-best", "vllm", FOUR_BIT, "best", FOUR),
]


def needs(setup):
    """What has to be over before this one can begin."""
    if setup.drafts != "best":
        return []
    return [s.name for s in SETUPS if s.server == setup.server and s.drafts not in ("", "best")]


def with_best(setup, results):
    """The way of drafting that was quickest with this server so far, for one question at a time."""
    if setup.drafts != "best":
        return setup
    tried = [results[n] for n in needs(setup) if "judged_at" in results[n]]
    if not tried:
        raise RuntimeError("no way of drafting worked with this server, so there is no best one")
    return replace(setup, drafts=min(tried, key=lambda r: r["p95_s"])["drafts"])


# %% [markdown]
# ## Stand-ins, for a check without a card

# %% file: /tmp/w/script.py
"""Stands in for both servers. It takes less time where a setup should be quicker, one setup doesn't start at all, and
one loses a question."""

import itertools
import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BROKEN, LOSES = "2b-4bit", "2b-q8"
turn, kept = itertools.count(), []


def pieces(text):
    return re.findall(r"\w+|[^\w\s]", text)


def reply(body, name):
    """What it says, in how many tokens, and how many of those came from drafts."""
    prompt = body["messages"][-1]["content"]
    asked = prompt.partition("Latest message: ")[2].partition("\n\n")[0]
    said = json.dumps({"question": asked[:400], "asks_for_opinion": False}, ensure_ascii=False)
    if choice := body.get("structured_outputs", {}).get("choice"):
        said = choice[0]
    many = body["max_tokens"] if body.get("ignore_eos") else min(len(pieces(said)) + 1, body["max_tokens"])
    return said, many, many // 2 if re.search("copy|mtp|best", name) else 0


class Answer(BaseHTTPRequestHandler):
    def send(self, status, body):
        self.send_response(status)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        lines = f'vllm:spec_decode_num_accepted_tokens_total{{engine="0"}} {float(sum(kept))}\n'
        self.send(200, lines.encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path.endswith("tokenize"):
            tokens = pieces(body.get("prompt") or body["content"])
            return self.send(200, json.dumps({"tokens": tokens}).encode())
        if NAME == LOSES and next(turn) == 80:
            return self.send(500, b"{}")
        said, many, drafted = reply(body, NAME)
        kept.append(drafted)
        time.sleep(0.002 + (0.0002 if NAME.startswith("0.8b") else 0.001) * (many - drafted))
        choice = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": said}}
        answer = {"choices": [choice], "usage": {"prompt_tokens": 300, "completion_tokens": many}}
        answer |= {"timings": {"draft_n": 2 * drafted, "draft_n_accepted": drafted}}
        self.send(200, json.dumps(answer).encode())

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    request_queue_size = 64


if __name__ == "__main__":
    NAME = sys.argv[2]
    if NAME.startswith(BROKEN):
        sys.exit("no kernel for these weights on this card")
    Server(("127.0.0.1", int(sys.argv[1])), Answer).serve_forever()

# %% [markdown]
# ## One server on one card
# vLLM's settings are the exam's. The cache of prompt beginnings is off in both servers, as there: every question here
# starts with the same words, and real traffic would find them in the cache less often than a test does.

# %%
if GPUS:
    LLAMA_SERVER = run(f"find {W}/llama -name llama-server -type f | head -1").strip()
    libs = [*sorted({str(p.parent) for p in (W / "llama").rglob("*.so*")}), os.environ.get("LD_LIBRARY_PATH", "")]
    LIBS = ":".join(filter(None, [*libs, "/usr/local/nvidia/lib64"]))


def command(setup, port):
    if not GPUS:
        return [sys.executable, f"{W}/script.py", str(port), setup.name]
    if setup.server == "llama":
        many = max(LOADS)
        return [
            LLAMA_SERVER, "-m", f"{W}/{setup.weights[2]}", "--port", str(port), "-np", str(many),
            "-c", str(many * 1024), "--jinja", "-ngl", "99",
            "--no-cache-prompt", "--cache-ram", "0", "--ctx-checkpoints", "0",
            *(DRAFTS[setup.drafts].split() if setup.drafts else []),
        ]  # fmt: skip
    model, revision = setup.weights
    return [
        PY, "-m", "vllm.entrypoints.cli.main", "serve", model, "--revision", revision, "--tokenizer-revision", revision,
        "--port", str(port), "--served-model-name", "small",
        "--dtype", "float16", "--max-model-len", "2048", "--max-num-seqs", str(max(LOADS)),
        "--max-num-batched-tokens", "4096", "--limit-mm-per-prompt", '{"image": 0, "video": 0}',
        "--no-enable-prefix-caching", "--generation-config", "vllm",
        *(["--speculative-config", json.dumps(DRAFTS[setup.drafts])] if setup.drafts else []),
    ]  # fmt: skip


def memory(card):
    """Megabytes in use on a card."""
    if not GPUS:
        return 0
    ask = ["nvidia-smi", "-i", str(card), "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.run(ask, capture_output=True, text=True, check=True).stdout)


def until(true, seconds, why):
    since = time.time()
    while not true():
        if time.time() - since > seconds:
            raise RuntimeError(why)
        time.sleep(1 if GPUS else 0.05)
    return time.time() - since


def stop(process):
    """The server and everything it started: a helper that stays keeps the card's memory."""
    for how in (signal.SIGTERM, signal.SIGKILL):
        with suppress(ProcessLookupError):
            os.killpg(process.pid, how)
        with suppress(subprocess.TimeoutExpired):
            process.wait(20)


@contextmanager
def served(setup, card, log):
    until(lambda: memory(card) < 500, 60, f"card {card} is not empty, and two servers would slow each other down")
    port = 8100 + card
    env = (
        ENV
        | {"CUDA_VISIBLE_DEVICES": str(card)}
        | ({"LD_LIBRARY_PATH": LIBS} if GPUS and setup.server == "llama" else {})
    )
    with open(log, "w") as f:
        process = subprocess.Popen(
            command(setup, port), stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )

    def up():
        if process.poll() is not None:
            raise RuntimeError("it has stopped")
        try:
            return urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200
        except OSError:
            return False

    try:
        took = until(up, 600, "no answer in 10 minutes")
        if GPUS and memory(card) < 400:
            raise RuntimeError("it answers, but the model is not on the card")
        yield port, round(took, 1)
    finally:
        stop(process)


# %% [markdown]
# ## Timing it
# The seconds are those of a whole reply, as in the exam. The first token is timed by asking for one token.


# %%
def post(port, path, body):
    url, head = f"http://127.0.0.1:{port}/{path}", {"content-type": "application/json"}
    with urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), head), timeout=120) as r:
        return json.load(r)


def teacher(row):
    return row["completion"][0]["content"]


def length(setup, port, text):
    """Tokens of a text, and the one that ends a reply."""
    body = {"model": "small", "prompt": text, "add_special_tokens": False}
    if setup.server == "llama":
        body = {"content": text}
    return len(post(port, "tokenize", body)["tokens"]) + 1


def ask(setup, port, row, way):
    body = {"model": "small", "messages": row["prompt"], "temperature": 0, "max_tokens": 400} | ASKS | way
    if setup.server == "llama":  # the likeliest word, as with temperature 0, without sorting all the others first
        body |= {"samplers": ["top_k"], "top_k": 1}
    t = time.perf_counter()
    try:
        d = post(port, "v1/chat/completions", body)
    except (OSError, http.client.HTTPException, ValueError) as e:
        return {"failed": f"{type(e).__name__}: {e}"}
    return {
        "seconds": time.perf_counter() - t, "text": d["choices"][0]["message"]["content"] or "",
        "in": d["usage"]["prompt_tokens"], "out": d["usage"]["completion_tokens"],
        "from_drafts": (d.get("timings") or {}).get("draft_n_accepted", 0),
    }  # fmt: skip


def accepted(setup, port):
    """vLLM counts for all questions together how many tokens came from drafts."""
    if setup.server == "llama" or not setup.drafts:
        return 0
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as r:
        said = r.read().decode()
    return sum(float(x) for x in re.findall(r"^vllm:spec_decode_num_accepted_tokens_total\S* (\S+)$", said, re.M))


def middle(xs, share):
    return round(sorted(xs)[min(len(xs) - 1, int(len(xs) * share))], 4)


def timed(setup, port, rows, way, load):
    """The same questions, `load` at a time. `way` says how the reply to a question is asked for."""
    before = accepted(setup, port)
    with ThreadPoolExecutor(load) as pool:
        t = time.perf_counter()
        said = list(pool.map(lambda r: ask(setup, port, r, way(r)), rows))
        took = time.perf_counter() - t
    good = [a for a in said if "failed" not in a]
    if not good:
        raise RuntimeError(f"every question failed: {said[0]['failed']}")
    seconds, out = [a["seconds"] for a in good], sum(a["out"] for a in good)
    drafted = sum(a["from_drafts"] for a in good) if setup.server == "llama" else accepted(setup, port) - before
    row = {
        "in_flight": load, "questions": len(rows), "failures": len(rows) - len(good),
        "p50_s": middle(seconds, 0.5), "p95_s": middle(seconds, 0.95),
        "questions_per_s": round(len(good) / took, 3), "tokens_per_s": round(out / took, 1),
        "tokens_in": round(sum(a["in"] for a in good) / len(good), 1), "tokens_out": round(out / len(good), 1),
        "share_from_drafts": round(drafted / out, 3),
    }  # fmt: skip
    price = costs(row["questions_per_s"], TOKENS, PRICES["original"], PRICES["machine"]["usd_per_hour"])
    return row | {"usd_for_a_million_questions": round(price["student"] * 1e6, 2)}, said


def own(row):
    return {}


def one_token(row):
    return {"max_tokens": 1}


def its_words(row):
    return {"structured_outputs": {"choice": [teacher(row)]}}


def measured(setup, port, loads, alone):
    rows = DEV[:ASKED]
    long = {r["request_id"]: length(setup, port, teacher(r)) for r in rows}

    def as_long(row):
        return {"max_tokens": long[row["request_id"]], "ignore_eos": True}

    timed(setup, port, (rows * 2)[:64], own, max(LOADS))  # the first questions wait for kernels that are built late
    timed(setup, port, rows[:2], own, 1)
    out = {"first_token": timed(setup, port, rows[:FEWER], one_token, 1)[0]}
    if not alone:
        out["own_reply"], said = timed(setup, port, rows[:FEWER], own, 1)
        out["replies"] = {r["request_id"]: a.get("text") for r, a in zip(rows, said, strict=False)}
    if setup.server == "vllm" and (setup.drafts or not alone):  # without drafts it shows what the holding costs
        some = rows if setup.drafts else rows[:FEWER]
        timed(setup, port, rows[:2], its_words, 1)
        out["teacher_words"], said = timed(setup, port, some, its_words, 1)
        other = sum("failed" not in a and a["text"].strip() != teacher(r) for r, a in zip(some, said, strict=True))
        out["teacher_words"]["other_words"] = other
    out["teacher_tokens"] = round(sum(long.values()) / len(long), 1)  # what `tokens_out` has to be in `loads`
    out["loads"] = []
    for load in loads:
        if load in (2, 4) and out["p95_s"] > 2 * LIMITS["p95_s"]:
            continue  # too slow for one question: these two loads can't be quick enough, the higher ones show the cost
        many = max(ASKED, 5 * load)
        out["loads"].append(timed(setup, port, (rows * (1 + many // len(rows)))[:many], as_long, load)[0])
        if load == 1:  # with drafts the slower of the two ways: neither may flatter it
            ways = [out["loads"][0], *([out["teacher_words"]] if setup.drafts and "teacher_words" in out else [])]
            out["p95_s"] = max(way["p95_s"] for way in ways)
    at = running_at([x for x in out["loads"] if not x["failures"]] or out["loads"], LIMITS["p95_s"])
    out["judged_at"] = at["in_flight"]
    out["quick_enough"] = max(at["p95_s"], out["p95_s"]) <= LIMITS["p95_s"] and not at["failures"]
    out["cheap_enough"] = at["usd_for_a_million_questions"] <= LIMITS["usd_for_a_million_questions"]
    return out


# %% [markdown]
# ## All of them, two at a time

# %%
RESULTS, ALONE, BUSY = {}, {}, threading.Lock()
NO_TIME = {"failed": "not begun: no time left"}


def save(**last):
    """After every setup: a job that Kaggle stops keeps what it had."""
    about = {
        "what": "speed only, with models as they were published: nothing here says how good an answer is",
        "limits": LIMITS, "dataset": DATASET["id"], "stand_ins": not GPUS, "asks": ASKS, "loads": LOADS,
        "weights": {s.name: s.weights for s in SETUPS}, "drafts": DRAFTS,
        "made_with": {"distill": DISTILL, "vllm": VLLM, "llama.cpp": LLAMA},
        "machine": {"card": "Tesla T4", "processors": os.cpu_count()},
        "side_by_side": RESULTS, "alone": ALONE, "minutes": round(minutes(), 1),
    } | last  # fmt: skip
    new = OUT / "speeds.json.new"
    new.write_text(json.dumps(about, indent=1, ensure_ascii=False), encoding="utf-8")
    new.replace(OUT / "speeds.json")


def tried(setup, card, loads, results, alone=False):
    """One setup from its start to its last number. What goes wrong is its result, and nobody else's."""
    log = OUT / f"{setup.name}{'-alone' if alone else ''}.log"
    out, began = {"changes": setup.changes, "card": card}, minutes()
    try:
        setup = with_best(setup, results)
        out["drafts"] = setup.drafts
        with served(setup, card, log) as (port, took):
            out |= {"start_s": took, "card_mb": memory(card)}
            out |= measured(setup, port, loads, alone)
        if weights := re.search(r"Model loading took ([\d.]+) GiB", log.read_text(errors="replace")):
            out["weights_gib"] = float(weights[1])  # vLLM fills the card with its cache, whatever the model needs
    except Exception as e:
        out["failed"] = f"{type(e).__name__}: {e}"[-600:]
        out["log"] = log.read_text(errors="replace")[-1500:] if log.exists() else ""
    out |= {"began_min": round(began, 1), "took_min": round(minutes() - began, 2)}
    said = {k: out[k] for k in ("failed", "p95_s", "quick_enough", "cheap_enough", "card_mb") if k in out}
    print(f"{minutes():5.1f} min  card {card}  {setup.name}{' alone' if alone else ''}: {said}", flush=True)
    return out


def work(card, todo):
    """Takes the next setup that can begin until none is left."""
    while True:
        with BUSY:
            setup = next((s for s in todo if all(n in RESULTS for n in needs(s))), None)
            if setup:
                todo.remove(setup)
            elif not todo:
                return
        if not setup:  # the other card is still at one that this waits for
            time.sleep(0.5)
            continue
        found = NO_TIME if minutes() > LAST else tried(setup, card, LOADS, RESULTS)
        with BUSY:
            RESULTS[setup.name] = found
            save()


todo = list(SETUPS)
with ThreadPoolExecutor(2) as pool:
    for card in [pool.submit(work, card, todo) for card in (0, 1)]:
        card.result()

# %% [markdown]
# ## The reference and the quickest once more, with the other card empty

# %%


def once_more(results):
    """The reference, then the quickest of each size in turn: the 2B is the one we'd rather have."""
    quick = sorted((n for n in results if "judged_at" in results[n]), key=lambda n: results[n]["p95_s"])
    sizes = [[n for n in quick if n.startswith(size) and n != SETUPS[0].name][:AGAIN] for size in ("2b", "0.8b")]
    return [SETUPS[0].name, *(n for pair in zip_longest(*sizes) for n in pair if n)]


for name in once_more(RESULTS):
    before = RESULTS[name]  # it took longer then: more was asked, next to a neighbour
    setup = next(s for s in SETUPS if s.name == name)
    fits = minutes() + before.get("took_min", END) <= END
    setup = replace(setup, drafts=before.get("drafts", ""))
    ALONE[name] = tried(setup, 0, LOADS[:3], RESULTS, alone=True) if fits else NO_TIME
    save()

# %% [markdown]
# ## What came out
# `p95` is the slower of two ways to ask: a reply as long as the teacher's, or with the teacher's words. A setup may be
# quick enough and still have to sit the exam itself: see `changes`.

# %%
base = RESULTS[SETUPS[0].name].get("replies", {})
for found in RESULTS.values():
    if base and "replies" in found:
        same = [found["replies"].get(k) == text for k, text in base.items() if text is not None]
        found["replies_like_the_reference"] = round(sum(same) / len(same), 3)
neighbour = {
    n: round(RESULTS[n]["p95_s"] / ALONE[n]["p95_s"], 3) for n in ALONE if "p95_s" in ALONE[n] and "p95_s" in RESULTS[n]
}
save(p95_with_a_neighbour_against_alone=neighbour, finished=True)
head = ("setup", "p95", "first", "tok/s", "quick", "USD/M", "at", "same", "MB", "changes")
print(("{:28}" + "{:>8}" * 8 + "  {}").format(*head))
for name, found in [*RESULTS.items(), *((f"{n} (alone)", r) for n, r in ALONE.items())]:
    if "judged_at" not in found:  # it may have got as far as its first numbers: they are in speeds.json
        print(f"{name:28} {found['failed'][:120]}")
        continue
    at = next(x for x in found["loads"] if x["in_flight"] == found["judged_at"])
    cells = (found["p95_s"], found["first_token"]["p50_s"], found["loads"][0]["tokens_per_s"])
    cells += ("yes" if found["quick_enough"] else "no", at["usd_for_a_million_questions"], at["in_flight"])
    cells += (found.get("replies_like_the_reference", ""), found["card_mb"])
    print(("{:28}" + "{:>8}" * 8 + "  {}").format(name, *cells, found["changes"] or "-"))
print("limits:", LIMITS)
print("a neighbour on the other card makes the p95 this many times as long:", neighbour)

# %% [markdown]
# ## A check that this check checks something

# %%
if not GPUS:
    failed = {n for n, r in RESULTS.items() if "failed" in r}
    assert failed == {"2b-4bit", "2b-4bit-best"} and len(RESULTS) == len(SETUPS), failed
    lost = {n for n, r in RESULTS.items() if any(x["failures"] for x in r.get("loads", []))}
    assert lost == {"2b-q8"}, lost
    assert RESULTS["0.8b-best"]["drafts"] in DRAFTS and RESULTS["0.8b-best"]["p95_s"] < RESULTS["2b"]["p95_s"]
    assert (
        not RESULTS["2b-copy"]["teacher_words"]["other_words"] and RESULTS["2b-copy"]["loads"][0]["share_from_drafts"]
    )
    assert len(ALONE) == 1 + 2 * AGAIN and all("judged_at" in r for r in ALONE.values())
    print("the whole way works: nothing here says anything about a model")
print(f"{minutes():.1f} min")
