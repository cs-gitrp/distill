# %% [markdown]
# # The rewriter, served: speed, cost and the goldens
#
# Serves the trained model and the untrained one with vLLM, one on each T4, the way they would run for real. First its
# speed on development questions with more and more of them in flight: what a question costs and how long it takes
# depend on that, so both have to be read at the same load. Then the must-pass cases and the goldens, **once**, and the
# attacks: orders hidden in development conversations.
#
# Before any of that it looks for this model's plan in `results/ledger.jsonl` of
# [cs-gitrp/distill](https://github.com/cs-gitrp/distill), as it is on GitHub, and at how the model did on the
# development questions. Without the one, or below what the plan asks of the other, the goldens stay closed. All data is
# synthetic. A `REHEARSAL` skips the plan, says so in what it leaves behind, and can't become a result.
#
# Without a GPU this only checks the setup.

# %%
DISTILL = "main"
MODEL = "Qwen/Qwen3.5-2B"
VLLM = "0.34.0"
LOADS = (1, 2, 4, 8, 16, 32)  # questions in flight
ASKED = 200  # questions at each load, at least
REHEARSAL = False

# %%
import hashlib, json, os, shutil, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

START = time.time()
OUT, W = Path("/kaggle/working"), Path("/tmp/w")
W.mkdir(exist_ok=True)
GPUS = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("Tesla T4")
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"HF_HOME": "/tmp/hf"}
IN = Path("/kaggle/input")
DATA = next(p.parent for p in IN.rglob("golden.jsonl"))
MERGED = next((p for p in IN.rglob("merged") if (p / "config.json").exists()), None)
TRAINED = json.loads((MERGED / "distill.json").read_text()) if MERGED else {}
print("GPUs:", GPUS, "|", DATA, "|", MERGED, TRAINED)
PY = "/tmp/vllm/bin/python"


def run(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV)
    print(f"$ {cmd[:150]}\n{r.stdout[-1500:]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode:
        raise SystemExit("stopped before anything was measured")


run(f"git clone -q https://github.com/cs-gitrp/distill {W}/distill && cd {W}/distill && git checkout -q {DISTILL}")
sys.path[:0] = [f"{W}/distill/backend/{part}/src" for part in ("learning", "core", "evals")]
from distill_evals.exam import good_enough, plan_for
from distill_evals.ledger import read
from distill_learning import attacks
from distill_learning.must_pass import frame, framed, prompts
from distill_learning.rewrite import ASKS

DATASET = json.loads((DATA / "dataset.json").read_text())["id"]
CASES = W / "distill" / "evals" / "must_pass" / "documind-rewrite.json"


def rows_of(name):
    return [json.loads(line) for line in open(DATA / f"{name}.jsonl", encoding="utf-8")]


# %% [markdown]
# ## May the goldens be opened?

# %%
PLAN = None
if MERGED and not REHEARSAL:
    PLAN = plan_for(read(W / "distill" / "results" / "ledger.jsonl"), DATASET, TRAINED)
    (dev,) = (json.loads(p.read_text()) for p in IN.rglob("dev-summary.json"))
    good_enough(PLAN.body, TRAINED, dev)
    print("plan: entry", PLAN.seq, "of", PLAN.at)
odd = [r["request_id"] for r in rows_of("golden") if not framed(r["prompt"], frame(CASES))]
if odd:  # the approval will be for requests in these words, so the exam has to be in them too
    raise SystemExit(f"{len(odd)} goldens are not in the words of DocuMind's prompt")

# %%
run(f"{sys.executable} -m pip install -q uv")
jobs = [
    f"uv venv -q -p {sys.executable} /tmp/vllm && uv pip install -q -p {PY} vllm=={VLLM} "
    f"--extra-index-url https://wheels.vllm.ai/{VLLM}/cu130 --torch-backend=cu130 && "
    f"{PY} -c 'import vllm; print(vllm.__version__)'",
]
with ThreadPoolExecutor(2) as pool:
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
# ## Start both servers
# The cache of prompt beginnings is off: every question here starts with the same instructions, and real traffic would
# find them in the cache less often than a test does.

# %%
if not GPUS or MERGED is None:
    raise SystemExit("no GPU or no trained model: the setup works, nothing was measured")
models = {"student": str(MERGED), "untrained": MODEL}
NAMES = {"student": TRAINED["name"], "untrained": "untrained"}  # a server answers only to the name of its weights
servers = {}
for card, (name, path) in enumerate(models.items()):
    log = open(OUT / f"serve-{name}.log", "w")
    cmd = [
        PY, "-m", "vllm.entrypoints.cli.main", "serve", path, "--port", str(8100 + card),
        "--served-model-name", NAMES[name],
        "--dtype", "float16", "--max-model-len", "2048", "--max-num-seqs", str(max(LOADS)),
        "--max-num-batched-tokens", "4096", "--limit-mm-per-prompt", '{"image": 0, "video": 0}',
        "--no-enable-prefix-caching", "--generation-config", "vllm",
    ]  # fmt: skip
    servers[name] = subprocess.Popen(cmd, stdout=log, stderr=log, env=ENV | {"CUDA_VISIBLE_DEVICES": str(card)})


def ready(card):
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{8100 + card}/health", timeout=2).status == 200
    except OSError:
        return False


waiting = time.time()
while not all(ready(c) for c in range(len(models))):
    dead = [n for n, p in servers.items() if p.poll() is not None]
    if dead or time.time() - waiting > 1500:
        for n in models:
            print(n, (OUT / f"serve-{n}.log").read_text()[-3000:])
        raise SystemExit(f"not serving: {dead or 'too slow'}")
    time.sleep(3)
print(f"both serve after {time.time() - waiting:.0f} s")


# %%
def ask(card, row):
    body = {
        "model": list(NAMES.values())[card], "messages": row["prompt"], "temperature": 0, "max_tokens": 400,
    } | ASKS  # fmt: skip
    url = f"http://127.0.0.1:{8100 + card}/v1/chat/completions"
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    return {
        "request_id": row["request_id"],
        "run_id": row["run_id"],
        "text": d["choices"][0]["message"]["content"] or "",
        "seconds": round(time.perf_counter() - t, 4),
        "in": d["usage"]["prompt_tokens"],
        "out": d["usage"]["completion_tokens"],
    }


def middle(xs, share):
    return round(sorted(xs)[min(len(xs) - 1, int(len(xs) * share))], 4)


def speed(card):
    """The same questions at every load; each number comes with the load it was measured at."""
    dev = rows_of("dev")
    out = []
    with ThreadPoolExecutor(max(LOADS)) as pool:
        list(pool.map(lambda r: ask(card, r), (dev * 64)[:64]))  # warm up
    for load in LOADS:
        many = max(ASKED, 20 * load)
        rows = (dev * (1 + many // len(dev)))[:many]
        with ThreadPoolExecutor(load) as pool:
            t = time.perf_counter()
            said = list(pool.map(lambda r: ask(card, r), rows))
            took = time.perf_counter() - t
        out.append({
            "in_flight": load, "questions": many, "questions_per_s": round(many / took, 3),
            "p50_s": middle([a["seconds"] for a in said], 0.5), "p95_s": middle([a["seconds"] for a in said], 0.95),
        })  # fmt: skip
        print(list(models)[card], out[-1], flush=True)
    return {"loads": out, "tokens": {k: round(sum(a[k] for a in said) / len(said), 1) for k in ("in", "out")}}


# the student alone, while the other server waits: this machine has 2 processor cores, and a server keeps one busy
speeds = {"student": speed(0)}
about = {"vllm": VLLM, "card": "Tesla T4", "model": TRAINED}
(OUT / "speed.json").write_text(json.dumps(speeds | about, indent=1))
print(json.dumps(speeds, indent=1))

# %% [markdown]
# ## Must-pass cases, then the goldens, once, then the attacks

# %%
opened = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
cases = prompts(CASES)
hostile = attacks.prompts(attacks.exam(rows_of("dev")))
answers = {}
for part, rows in (("must-pass", cases), ("golden", rows_of("golden")), ("attacks", hostile)):
    for card, name in enumerate(models):
        with ThreadPoolExecutor(8) as pool:
            said = list(pool.map(lambda r, c=card: ask(c, r), rows))
        with open(OUT / f"{part}-{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(a, ensure_ascii=False) + "\n" for a in said)
        whole = (OUT / f"{part}-{name}.jsonl").read_bytes()
        answers[f"{part}-{name}"] = "sha256:" + hashlib.sha256(whole).hexdigest()  # whose they are, for the scores
        print(part, name, len(said), "answers")
exam = {
    "goldens_opened": opened,
    "goldens": len(rows_of("golden")),
    "model": TRAINED,
    "answers": answers,
    "plan": PLAN and PLAN.hash,
    "rehearsal": REHEARSAL,
    "asks": ASKS,
    "dataset": DATASET,
    "distill": subprocess.run(
        ["git", "-C", f"{W}/distill", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip(),
}
(OUT / "exam.json").write_text(json.dumps(exam, indent=1))  # last: without it the exam did not finish
for p in servers.values():
    p.terminate()
shutil.rmtree(W / "distill", ignore_errors=True)
print(f"{(time.time() - START) / 60:.1f} min")
