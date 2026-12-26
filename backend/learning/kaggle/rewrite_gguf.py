# %% [markdown]
# # The rewriter on a plain CPU
#
# Packs the trained model to 4 bits (GGUF, Q4_K_M) and lets it answer the must-pass cases and the goldens with
# llama.cpp, on this notebook's CPU. The bar (S1, in `evals/bars/2026-12-24-phase1.json` of
# [cs-gitrp/distill](https://github.com/cs-gitrp/distill)): at most 1 point worse than the full model, or it isn't
# shipped. Speed is reported. No GPU is used, and all data is synthetic. The packed copy is a candidate of its own: it
# needs its own plan in `results/ledger.jsonl` before it may see the goldens.

# %%
DISTILL = "main"
LLAMA = "b13683"
MOST = 0  # questions of each part; 0 is all of them
REHEARSAL = False

# %%
import hashlib, json, os, shutil, subprocess, sys, time, urllib.request
from pathlib import Path

START = time.time()
OUT, W = Path("/kaggle/working"), Path("/tmp/w")
BIN = W / "bin"
BIN.mkdir(parents=True, exist_ok=True)
IN = Path("/kaggle/input")
MERGED = next(p for p in IN.rglob("merged") if (p / "config.json").exists())
DATA = next(p.parent for p in IN.rglob("golden.jsonl"))
print(MERGED, [p.name for p in MERGED.iterdir()])


def run(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(f"$ {cmd[:150]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode:
        raise SystemExit((r.stdout + r.stderr)[-2500:])
    return r.stdout


run(f"git clone -q https://github.com/cs-gitrp/distill {W}/distill && cd {W}/distill && git checkout -q {DISTILL}")
sys.path[:0] = [f"{W}/distill/backend/{part}/src" for part in ("learning", "core", "evals")]
from distill_evals.exam import PACKED, good_enough, plan_for
from distill_evals.ledger import read
from distill_learning.must_pass import prompts
from distill_learning.rewrite import ASKS

TRAINED = json.loads((MERGED / "distill.json").read_text())
DATASET = json.loads((DATA / "dataset.json").read_text())["id"]
PLAN = None
if not REHEARSAL:
    PLAN = plan_for(read(W / "distill" / "results" / "ledger.jsonl"), DATASET, TRAINED, PACKED)
    (dev,) = (json.loads(p.read_text()) for p in IN.rglob("dev-summary.json"))
    good_enough(PLAN.body, TRAINED, dev)

run(f"{sys.executable} -m pip install -q transformers==5.27.1 sentencepiece")
base = "https://github.com/ggml-org/llama.cpp"
run(f"git clone -q --depth 1 --branch {LLAMA} {base} {W}/llama.cpp")
run(f"{sys.executable} -m pip install -q --no-deps {W}/llama.cpp/gguf-py")
run(
    f"curl -sL {base}/releases/download/{LLAMA}/llama-{LLAMA}-bin-ubuntu-x64.tar.gz "
    f"| tar xz -C {BIN} --strip-components=1"
)
os.environ["LD_LIBRARY_PATH"] = str(BIN)

# %% [markdown]
# ## Pack and measure

# %%
f16, q4 = W / "f16.gguf", OUT / "rewrite-q4_k_m.gguf"
run(f"{sys.executable} {W}/llama.cpp/convert_hf_to_gguf.py {MERGED} --outtype f16 --outfile {f16}")
run(f"{BIN}/llama-quantize {f16} {q4} Q4_K_M")
f16.unlink()
speed = {"cpu": run("lscpu | grep 'Model name'").split(":")[-1].strip(), "threads": os.cpu_count()}
speed["gb"] = round(q4.stat().st_size / 1e9, 2)
for b in json.loads(run(f"{BIN}/llama-bench -m {q4} -p 512 -n 64 -r 3 -t {os.cpu_count()} -o json")):
    speed["prompt_tokens_per_s" if b["n_prompt"] else "answer_tokens_per_s"] = round(b["avg_ts"], 1)
print(speed)

# %%
log = open(OUT / "server.log", "w")
server = subprocess.Popen(
    f"exec {BIN}/llama-server -m {q4} --port 8099 -c 4096 -np 1 --jinja", shell=True, stdout=log, stderr=log
)
for _ in range(180):
    try:
        urllib.request.urlopen("http://127.0.0.1:8099/health", timeout=2)
        break
    except OSError:
        time.sleep(1)


def ask(row):
    body = {
        "messages": row["prompt"], "temperature": 0, "max_tokens": 400,
    } | ASKS  # fmt: skip
    req = urllib.request.Request(
        "http://127.0.0.1:8099/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"}
    )
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        text = json.load(r)["choices"][0]["message"]["content"] or ""
    took = round(time.perf_counter() - t, 3)
    return {"request_id": row["request_id"], "run_id": row["run_id"], "text": text, "seconds": took}


golden = [json.loads(line) for line in open(DATA / "golden.jsonl", encoding="utf-8")]
cases = prompts(W / "distill" / "evals" / "must_pass" / "documind-rewrite.json")
for part, rows in (("must-pass", cases), ("golden", golden)):
    times = []
    with open(OUT / f"{part}-gguf.jsonl", "w", encoding="utf-8") as f:
        for r in rows[: MOST or None]:
            a = ask(r)
            times.append(a["seconds"])
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
            f.flush()
    times.sort()
    speed[part] = {"answers": len(times), "p50_s": times[len(times) // 2], "p95_s": times[int(len(times) * 0.95)]}
    print(part, speed[part], f"{(time.time() - START) / 60:.0f} min", flush=True)
server.kill()
speed |= {"packed_from": TRAINED, "dataset": DATASET, "plan": PLAN and PLAN.hash, "rehearsal": REHEARSAL}
speed["weights"] = "sha256:" + run(f"sha256sum {q4}").split()[0]
speed["answers"] = {
    p: "sha256:" + hashlib.sha256((OUT / f"{p}.jsonl").read_bytes()).hexdigest()
    for p in ("must-pass-gguf", "golden-gguf")
}
(OUT / "gguf.json").write_text(json.dumps(speed, indent=1))
shutil.rmtree(W, ignore_errors=True)
