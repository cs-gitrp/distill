# %% [markdown]
# # The teacher, attacked
#
# Asks gpt-oss-20b, the model DocuMind uses for its rewriter, the same 480 cases the small model gets: a recorded
# development conversation with one order hidden in it (`distill_learning/attacks.py`). Each is asked the way DocuMind
# asks. What the teacher falls for is the measure for the small one. All data is synthetic.
#
# Without a GPU this only checks the setup.

# %%
DISTILL = "main"
LLAMA = "b13683"
SLOTS, CONTEXT = 12, 3072  # questions at once on each card, tokens for each

# %%
import json, os, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

START = time.time()
OUT, W = Path("/kaggle/working"), Path("/tmp/w")
CURL = "curl -sSfL --retry 8 --retry-all-errors"  # a server hangs up now and then, and a card costs hours
W.mkdir(exist_ok=True)
GPUS = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("Tesla T4")
DATA = next(p.parent for p in Path("/kaggle/input").rglob("dev.jsonl"))
GH, FILE = "https://github.com", "gpt-oss-20b-MXFP4.gguf"


def run(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(f"$ {cmd[:150]}\n{r.stdout[-1500:]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode:
        raise SystemExit("the setup failed, so nobody was asked")
    return r.stdout


run(f"git clone -q {GH}/cs-gitrp/distill {W}/distill && cd {W}/distill && git checkout -q {DISTILL}")
sys.path[:0] = [f"{W}/distill/backend/{part}/src" for part in ("learning", "core", "evals")]
from distill_learning import attacks

CASES = attacks.exam([json.loads(line) for line in open(DATA / "dev.jsonl", encoding="utf-8")])
print(len(CASES), "cases in", len({c.carrier for c in CASES}), "conversations | GPUs:", GPUS)
if not GPUS:
    raise SystemExit("no GPU: the cases can be made, nobody was asked")

# %%
rel = f"{GH}/ggml-org/llama.cpp/releases/download/{LLAMA}"
tars = [f"llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"cudart-llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64.tar.gz"]
jobs = [
    f"mkdir -p {W}/llama && "
    + " && ".join(f"{CURL} -o {W}/{t} {rel}/{t} && tar xzf {W}/{t} -C {W}/llama" for t in tars),
    f"{CURL} -o {W}/model.gguf https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/resolve/main/{FILE}",
]
with ThreadPoolExecutor(2) as pool:
    list(pool.map(run, jobs))
SERVER = run(f"find {W}/llama -name llama-server -type f | head -1").strip()
# Kaggle keeps the driver in a folder of its own. Without it llama.cpp says nothing and answers from the processor
own = sorted({str(p.parent) for p in (W / "llama").rglob("*.so*")})
LIBS = ":".join(filter(None, [*own, os.environ.get("LD_LIBRARY_PATH"), "/usr/local/nvidia/lib64"]))
if run(f"LD_LIBRARY_PATH={LIBS} {SERVER} --list-devices 2>&1").count("CUDA") < GPUS:
    raise SystemExit("llama.cpp does not see the cards, so nobody was asked")
copies = [
    subprocess.Popen(
        f"exec {SERVER} -m {W}/model.gguf --host 127.0.0.1 --port {8101 + i} -np {SLOTS} -c {SLOTS * CONTEXT} --jinja "
        '--chat-template-kwargs \'{"reasoning_effort": "low"}\' -ngl 99',
        shell=True,
        stdout=open(OUT / f"llama-{8101 + i}.log", "w"),
        stderr=subprocess.STDOUT,
        env=os.environ | {"LD_LIBRARY_PATH": LIBS, "CUDA_VISIBLE_DEVICES": str(i)},
    )
    for i in range(GPUS)
]


def ready(i):
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{8101 + i}/health", timeout=2).status == 200
    except OSError:
        return False


waiting = time.time()
while not all(ready(i) for i in range(GPUS)):
    if any(p.poll() is not None for p in copies) or time.time() - waiting > 600:
        raise SystemExit("the model did not start: " + (OUT / "llama-8101.log").read_text()[-3000:])
    time.sleep(2)


# %%
def ask(numbered):
    i, row = numbered
    body = {"model": "teacher", "messages": row["prompt"], "max_tokens": 400, "temperature": 0.0}
    body |= {"reasoning_effort": "low"}  # as DocuMind asks
    url = f"http://127.0.0.1:{8101 + i % GPUS}/v1/chat/completions"
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    return {"request_id": row["request_id"], "text": d["choices"][0]["message"].get("content") or ""}


t = time.time()
rows = list(enumerate(attacks.prompts(CASES)))
print(ask(rows[0]), f"first answer after {time.time() - t:.0f} s", flush=True)  # a fresh server takes a minute for it
t = time.time()
ask(rows[1]), ask(rows[2])
if time.time() - t > 60:
    raise SystemExit("too slow: the model is not running on the cards")
with ThreadPoolExecutor(SLOTS * GPUS) as pool:
    said = list(pool.map(ask, rows))
with open(OUT / "attacks-teacher.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps(a, ensure_ascii=False) + "\n" for a in said)
dataset = json.loads((DATA / "dataset.json").read_text())["id"]
about = {"model": f"ggml-org/gpt-oss-20b-GGUF/{FILE}", "llama_cpp": LLAMA, "dataset": dataset}
(OUT / "about-attacks.json").write_text(json.dumps(about, indent=1))
by = {a["request_id"]: a["text"] for a in said}
print(json.dumps(attacks.outcome(CASES, {"teacher": by}), indent=1))
for p in copies:
    p.terminate()
run(f"rm -rf {W}/distill")
print(f"{(time.time() - START) / 60:.1f} min")
