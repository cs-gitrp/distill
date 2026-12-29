# %% [markdown]
# # Several rewrites of every training question, to choose from
#
# In the first round the small model learned from its teacher to hand a question on as it came. So now the teacher
# (gpt-oss-20b, run here) answers each training question three more times, with chance switched on, and notes what the
# question means and which words of the document answer it. `rewrite_score` then runs DocuMind's search with every one
# of them, and `tools/choose_lessons.py` keeps the one that finds the answer (ADR-0027).
#
# Takes the training set and the conversations of both rounds. The development questions and the goldens aren't opened.
# Each finished set of answers is written down at once; one that isn't finished in time is left out as a whole, because
# a missing answer would look like a bad one. All data is synthetic.
#
# With `SCRIPT` a few lines of code stand in for the teacher: a rehearsal of everything else, without a card.

# %%
DISTILL = "main"
LLAMA = "b13683"
TRIES = 3
CHANCE = 0.9  # temperature of the tries
SLOTS, CONTEXT = 12, 3072  # questions at once on each card, tokens for each
MINUTES = 105  # from the start. Kaggle keeps nothing of a run that it has to stop
SCRIPT = False

# %%
import json, os, shutil, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

START = time.time()
OUT, W, IN = Path("/kaggle/working"), Path("/tmp/w"), Path("/kaggle/input")
CURL = "curl -sSfL --retry 8 --retry-all-errors"  # a server hangs up now and then, and a card costs hours
W.mkdir(exist_ok=True)
GPUS = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("Tesla T4")
if bool(GPUS) == SCRIPT or GPUS == 1:
    raise SystemExit("this needs both cards, or SCRIPT and none")
GH, FILE = "https://github.com", "gpt-oss-20b-MXFP4.gguf"


def run(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(f"$ {cmd[:150]}\n{r.stdout[-1500:]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode:
        raise SystemExit("the setup failed, so nobody was asked")
    return r.stdout


def lines(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


run(f"git clone -q {GH}/cs-gitrp/distill {W}/distill && cd {W}/distill && git checkout -q {DISTILL}")
sys.path[:0] = [f"{W}/distill/backend/{part}/src" for part in ("learning", "core", "evals")]
from distill_learning.dialogues import Dialogue, annotate, endings

# %% [markdown]
# ## What is asked

# %%
(DATA,) = {
    p.parent for p in IN.rglob("train.jsonl") if json.loads((p.parent / "dataset.json").read_text())["round"] == 2
}
ROWS = {r["run_id"]: r for r in lines(DATA / "train.jsonl")}
ENDS, docs = {}, OUT / "docs"
for path in sorted(IN.rglob("dialogues.jsonl")):
    for d in lines(path):
        # only the conversations somebody learns from: the others are left alone
        if any(f"{d['id']}-{i}" in ROWS for i in range(1, len(d["leans"]) + 1)):
            ENDS |= {e.id: e for e in endings(Dialogue.read(d)) if e.id in ROWS}
    shutil.copytree(path.parent / "docs", docs, dirs_exist_ok=True)
if ENDS.keys() != ROWS.keys():
    raise SystemExit(f"{len(ROWS.keys() - ENDS.keys())} training questions belong to no conversation here")
print(len(ROWS), "training questions in", len({e.rpartition("-")[0] for e in ENDS}), "conversations | GPUs:", GPUS)

# %% [markdown]
# ## The teacher

# %%
PORTS = [8101 + i for i in range(max(1, GPUS))]
if SCRIPT:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    class Answer(BaseHTTPRequestHandler):
        def do_POST(self):
            text = json.loads(self.rfile.read(int(self.headers["content-length"])))["messages"][-1]["content"]
            if text.startswith("A person is chatting"):  # a note
                part = text.split("<<<\n", 1)[1].split("\n>>>", 1)[0].split()
                last = text.split("The last message: ", 1)[1].split("\n\n", 1)[0]
                said = {"means": f"What about this: {last}", "found_in": " ".join(part[10:24])}
            else:
                last = text.rpartition("Latest message: ")[2].partition("\n\nReturn ONLY JSON")[0]
                said = {"question": f"What about {last}", "asks_for_opinion": False}
            body = json.dumps({"choices": [{"message": {"content": json.dumps(said)}}]}).encode()
            self.send_response(200)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    Thread(target=ThreadingHTTPServer(("127.0.0.1", PORTS[0]), Answer).serve_forever, daemon=True).start()
else:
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
            f"exec {SERVER} -m {W}/model.gguf --host 127.0.0.1 --port {port} -np {SLOTS} -c {SLOTS * CONTEXT} --jinja "
            '--chat-template-kwargs \'{"reasoning_effort": "low"}\' -ngl 99',
            shell=True,
            stdout=open(W / f"llama-{port}.log", "w"),
            stderr=subprocess.STDOUT,
            env=os.environ | {"LD_LIBRARY_PATH": LIBS, "CUDA_VISIBLE_DEVICES": str(i)},
        )
        for i, port in enumerate(PORTS)
    ]
    waiting = time.time()
    for port in PORTS:
        while True:
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                    break
            except OSError:
                pass
            if any(p.poll() is not None for p in copies) or time.time() - waiting > 600:
                raise SystemExit("the model did not start: " + (W / f"llama-{port}.log").read_text()[-3000:])
            time.sleep(2)

turns = iter(range(10**9))


def ask(messages, **how):
    body = {"model": "teacher", "messages": messages, "reasoning_effort": "low"} | how
    url = f"http://127.0.0.1:{PORTS[next(turns) % len(PORTS)]}/v1/chat/completions"
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)["choices"][0]["message"].get("content") or ""


HI = [{"role": "user", "content": "Say hello."}]
t = time.time()
for _ in PORTS:
    ask(HI, max_tokens=50)
print(f"first answers after {time.time() - t:.0f} s", flush=True)  # a fresh server takes a minute for one
t = time.time()
for _ in PORTS:
    ask(HI, max_tokens=50)
if time.time() - t > 30:
    raise SystemExit("too slow: the model is not running on the cards")

# %% [markdown]
# ## Notes, then the tries


# %%
def left():
    return START + 60 * MINUTES - time.time()


AT_ONCE = SLOTS * len(PORTS)
t = time.time()
noted = annotate(
    lambda p: ask([{"role": "user", "content": p}], temperature=0.9, max_tokens=1000), list(ENDS.values()), AT_ONCE
)
with open(OUT / "endings.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps(asdict(d), ensure_ascii=False) + "\n" for d in noted)
print(len(noted), "noted in", round(time.time() - t), "s,", sum(bool(d.answer) for d in noted), "with an answer")
done = []
for k in range(1, TRIES + 1):
    t = time.time()

    def one(r, k=k):
        if left() < 60:
            return None
        text = ask(r["prompt"], temperature=CHANCE, seed=k, max_tokens=400)
        return {"request_id": r["request_id"], "run_id": r["run_id"], "text": text}

    with ThreadPoolExecutor(AT_ONCE) as pool:
        said = list(pool.map(one, ROWS.values()))
    if None in said:
        print(f"no time for try {k}: {said.count(None)} questions were not asked, so it is left out")
        break
    with open(OUT / f"train-try-{k}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(a, ensure_ascii=False) + "\n" for a in said)
    done.append(k)
    print(f"try {k} in {time.time() - t:.0f} s, {(time.time() - START) / 60:.0f} minutes so far", flush=True)

# %%
about = {
    "teacher": "script" if SCRIPT else f"ggml-org/gpt-oss-20b-GGUF/{FILE}",
    "llama_cpp": LLAMA,
    "dataset": json.loads((DATA / "dataset.json").read_text())["id"],
    "distill": run(f"git -C {W}/distill rev-parse HEAD").strip(),
    "chance": CHANCE,
    "tries": done,
    "questions": len(ROWS),
}
(OUT / "lessons-about.json").write_text(json.dumps(about, indent=1))
print(json.dumps(about), f"{(time.time() - START) / 60:.1f} min")
if not SCRIPT:
    for p in copies:
        p.terminate()
