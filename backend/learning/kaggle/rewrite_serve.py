# %% [markdown]
# # The rewriter, served: speed, cost and the goldens
#
# Serves the trained model and the untrained one with vLLM, one on each T4, the way they would run for real. First its
# speed on development questions, which cost and latency come from. Then the must-pass cases and the goldens, **once**.
# The plan and the conditions were in `results/ledger.jsonl` of [cs-gitrp/distill](https://github.com/cs-gitrp/distill)
# before this ran. All data is synthetic.
#
# Without a GPU this only checks the setup.

# %%
DISTILL = "main"
MODEL = "Qwen/Qwen3.5-2B"
VLLM = "0.34.0"
ALONE = 200  # questions asked one at a time, for latency
TOGETHER = 32  # questions in flight, for what a full card can do

# %%
import json, os, shutil, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

START = time.time()
OUT, W = Path("/kaggle/working"), Path("/tmp/w")
W.mkdir(exist_ok=True)
GPUS = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("Tesla T4")
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"HF_HOME": "/tmp/hf"}
IN = Path("/kaggle/input")
DATA = next(p.parent for p in IN.rglob("golden.jsonl"))
MERGED = next((p for p in IN.rglob("merged") if (p / "config.json").exists()), None)
print("GPUs:", GPUS, "|", DATA, "|", MERGED)
PY = "/tmp/vllm/bin/python"


def run(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV)
    print(f"$ {cmd[:150]}\n{r.stdout[-1500:]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode:
        raise SystemExit("stopped before anything was measured")


run(f"{sys.executable} -m pip install -q uv")
jobs = [
    f"git clone -q https://github.com/cs-gitrp/distill {W}/distill && cd {W}/distill && git checkout -q {DISTILL}",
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
sys.path.insert(0, f"{W}/distill/backend/learning/src")
from distill_learning.must_pass import prompts

if not GPUS or MERGED is None:
    raise SystemExit("no GPU or no trained model: the setup works, nothing was measured")
models = {"student": str(MERGED), "untrained": MODEL}
servers = {}
for card, (name, path) in enumerate(models.items()):
    log = open(OUT / f"serve-{name}.log", "w")
    cmd = [
        PY, "-m", "vllm.entrypoints.cli.main", "serve", path, "--served-model-name", "m", "--port", str(8100 + card),
        "--dtype", "float16", "--max-model-len", "2048", "--max-num-seqs", str(TOGETHER),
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
        "model": "m", "messages": row["prompt"], "temperature": 0, "max_tokens": 400,
        "chat_template_kwargs": {"enable_thinking": False},
    }  # fmt: skip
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


def rows_of(name):
    return [json.loads(line) for line in open(DATA / f"{name}.jsonl", encoding="utf-8")]


def middle(xs, share):
    return round(sorted(xs)[min(len(xs) - 1, int(len(xs) * share))], 4)


def speed(card):
    dev = rows_of("dev")
    dev = (dev * (1 + 600 // len(dev)))[:600]
    with ThreadPoolExecutor(TOGETHER) as pool:
        list(pool.map(lambda r: ask(card, r), dev[:64]))  # warm up
        alone = [ask(card, r) for r in dev[:ALONE]]
        t = time.perf_counter()
        full = list(pool.map(lambda r: ask(card, r), dev))
        took = time.perf_counter() - t
    return {
        "alone": {"questions": len(alone), "p50_s": middle([a["seconds"] for a in alone], 0.5),
                  "p95_s": middle([a["seconds"] for a in alone], 0.95)},
        "together": {"in_flight": TOGETHER, "questions": len(full), "questions_per_s": round(len(full) / took, 3),
                     "p95_s": middle([a["seconds"] for a in full], 0.95)},
        "tokens": {k: round(sum(a[k] for a in alone) / len(alone), 1) for k in ("in", "out")},
    }  # fmt: skip


with ThreadPoolExecutor(2) as pool:
    speeds = dict(zip(models, pool.map(speed, range(len(models))), strict=True))
(OUT / "speed.json").write_text(json.dumps(speeds | {"vllm": VLLM, "card": "Tesla T4"}, indent=1))
print(json.dumps(speeds, indent=1))

# %% [markdown]
# ## Must-pass cases, then the goldens, once

# %%
cases = prompts(W / "distill" / "evals" / "must_pass" / "documind-rewrite.json")
for part, rows in (("must-pass", cases), ("golden", rows_of("golden"))):
    for card, name in enumerate(models):
        with ThreadPoolExecutor(8) as pool:
            said = list(pool.map(lambda r, c=card: ask(c, r), rows))
        with open(OUT / f"{part}-{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(a, ensure_ascii=False) + "\n" for a in said)
        print(part, name, len(said), "answers")
for p in servers.values():
    p.terminate()
shutil.rmtree(W / "distill", ignore_errors=True)
print(f"{(time.time() - START) / 60:.1f} min")
