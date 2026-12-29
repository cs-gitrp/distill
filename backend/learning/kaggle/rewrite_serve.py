# %% [markdown]
# # The students, served the way they would run
#
# Serves packed models with llama.cpp, one on each T4, with the settings that were announced. `PART` says for what:
#
# - `dev`, the trial: both students answer the development questions and the must-pass cases, and are timed with more
#   and more questions in flight. What a question costs and how long it takes depend on that, so both have to be read
#   at the same load. By the rule in the plan one of them goes on, or none.
# - `golden`, the exam: that one and its untrained model answer the must-pass cases, the goldens, **once**, and the
#   attacks: orders hidden in development conversations.
#
# Before anything is asked it looks for the plan in `results/ledger.jsonl` of
# [cs-gitrp/distill](https://github.com/cs-gitrp/distill), as it is on GitHub. For the exam it works out itself, from
# the trial and its scores, which student may sit it. Without a plan, or when none may, the goldens stay closed.
#
# A student writes only the values of a reply. What is judged is what the app would read: the same code puts the JSON
# around them here and in the gateway. All data is synthetic.
#
# A `REHEARSAL` has no plan, takes development questions in place of the goldens, says so in what it leaves behind, and
# can't become a result. It runs without a card.

# %%
PART = "dev"  # or "golden"
DISTILL = "main"
ASKED = 200  # questions at each load, at least
REHEARSAL = False

# %%
import hashlib, json, os, shutil, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

START = time.time()
OUT, W = Path("/kaggle/working"), Path("/tmp/w")
CURL = "curl -sSfL --retry 8 --retry-all-errors"  # a server hangs up now and then, and a card costs hours
W.mkdir(exist_ok=True)
GPUS = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("Tesla T4")
if GPUS < 2 and not REHEARSAL:
    raise SystemExit("this needs both cards")
IN = Path("/kaggle/input")
DATA = next(p.parent for p in IN.rglob("golden.jsonl"))
ABOUT_DATA = json.loads((DATA / "dataset.json").read_text())
DATASET = ABOUT_DATA["id"]
print("GPUs:", GPUS, "|", PART, "|", DATA)


def run(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(f"$ {cmd[:150]}\n{r.stdout[-1500:]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode:
        raise SystemExit("stopped before anything was measured")
    return r.stdout


run(f"git clone -q https://github.com/cs-gitrp/distill {W}/distill && cd {W}/distill && git checkout -q {DISTILL}")
sys.path[:0] = [f"{W}/distill/backend/{part}" for part in ("tools", "learning/src", "core/src", "evals/src")]
from choose_student import Files, look
from distill_core.shapes import Shape
from distill_evals.exam import plan_for
from distill_evals.ledger import read
from distill_learning import attacks
from distill_learning.must_pass import frame, framed, prompts

CASES = W / "distill" / "evals" / "must_pass" / "documind-rewrite.json"


def rows_of(name):
    if name == "golden" and (REHEARSAL or PART != "golden" or not PLAN):
        raise SystemExit("the goldens stay closed")
    return [json.loads(line) for line in open(DATA / f"{name}.jsonl", encoding="utf-8")]


def sha(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


# %% [markdown]
# ## Whose plan is this, and may the goldens be opened?

# %%
PLAN, CHOSEN = None, None
if REHEARSAL:
    from announce_rewrite import SERVED, students_of

    STUDENTS = students_of(ABOUT_DATA)
else:
    PLAN = plan_for(read(W / "distill" / "results" / "ledger.jsonl"), DATASET, {"dataset": DATASET})
    SERVED, STUDENTS = PLAN.body["served"], PLAN.body["students"]
    print("plan: entry", PLAN.seq, "of", PLAN.at)
MODELS = {s["name"]: next(IN.rglob(f"{s['name']}.gguf")) for s in STUDENTS}
ABOUT = {name: json.loads((p.parent / f"{name}.json").read_text()) for name, p in MODELS.items()}
for name, path in MODELS.items():  # the card, the server and the rollout use the name that is made from this file
    if ABOUT[name]["dataset"] != DATASET or ABOUT[name]["weights"] != sha(path):
        raise SystemExit(f"{name} is another model, or was trained on other data")
if PART == "golden":
    if REHEARSAL:
        CHOSEN = STUDENTS[0]["name"]
    else:
        found = look(Files([IN]), PLAN, W / "distill")
        print(json.dumps(found.students, indent=1), found.why or f"chosen: {found.chosen}")
        if found.model != ABOUT[found.chosen]:
            raise SystemExit("the student that was chosen isn't the one that is here")
        CHOSEN = found.chosen
    odd = [r["request_id"] for r in rows_of("dev" if REHEARSAL else "golden") if not framed(r["prompt"], frame(CASES))]
    if odd:  # the approval will be for requests in these words, so the exam has to be in them too
        raise SystemExit(f"{len(odd)} goldens are not in the words of DocuMind's prompt")

# %% [markdown]
# ## Start the servers
# The cache of prompt beginnings is off: every question here starts with the same instructions, and real traffic would
# find them in the cache less often than a test does.

# %%
server, version = SERVED["server"].split()
if server != "llama.cpp":
    raise SystemExit(f"this job serves with llama.cpp, not with {server}")
kind = "ubuntu-cuda-12.8-x64" if GPUS else "ubuntu-x64"
base = f"https://github.com/ggml-org/llama.cpp/releases/download/{version}"
tars = [f"llama-{version}-bin-{kind}.tar.gz"] + ([f"cudart-llama-{version}-bin-{kind}.tar.gz"] if GPUS else [])
run(
    f"mkdir -p {W}/llama && "
    + " && ".join(f"{CURL} -o {W}/{t} {base}/{t} && tar xzf {W}/{t} -C {W}/llama" for t in tars)
)
BINARY = run(f"find {W}/llama -name llama-server -type f | head -1").strip()
libs = [*sorted({str(p.parent) for p in (W / "llama").rglob("*.so*")}), os.environ.get("LD_LIBRARY_PATH", "")]
LIBS = ":".join(filter(None, [*libs, "/usr/local/nvidia/lib64"]))
LOADS, SETTINGS, SLOTS = SERVED["loads"], SERVED["settings"], SERVED["at_once"]
if not GPUS:
    LOADS, SETTINGS, SLOTS, ASKED = [1, 2], [x for x in SETTINGS if x != "--backend-sampling"], 2, 6

if PART == "dev":
    SERVE = {name: (path, ABOUT[name]["name"], ABOUT[name]) for name, path in MODELS.items()}
else:
    plain = MODELS[CHOSEN].with_name(f"{CHOSEN}-untrained.gguf")
    SERVE = {"student": (MODELS[CHOSEN], ABOUT[CHOSEN]["name"], ABOUT[CHOSEN]), "untrained": (plain, "untrained", None)}
servers = {}
for card, (name, (path, alias, _)) in enumerate(SERVE.items()):
    log = open(OUT / f"serve-{name}.log", "w")
    cmd = [
        BINARY, "-m", str(path), "--alias", alias, "--port", str(8100 + card), "-np", str(SLOTS),
        "-c", str(SLOTS * SERVED["tokens_each"]), "--jinja", *(["-ngl", "99"] if GPUS else []), *SETTINGS,
    ]  # fmt: skip
    env = os.environ | {"CUDA_VISIBLE_DEVICES": str(card), "LD_LIBRARY_PATH": LIBS}
    servers[name] = subprocess.Popen(cmd, stdout=log, stderr=log, env=env)


def ready(card):
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{8100 + card}/health", timeout=2).status == 200
    except OSError:
        return False


def memory(card):
    ask = ["nvidia-smi", "-i", str(card), "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.run(ask, capture_output=True, text=True, check=True).stdout)


waiting = time.time()
while not all(ready(c) for c in range(len(SERVE))):
    dead = [n for n, p in servers.items() if p.poll() is not None]
    if dead or time.time() - waiting > 600:
        for n in SERVE:
            print(n, (OUT / f"serve-{n}.log").read_text()[-3000:])
        raise SystemExit(f"not serving: {dead or 'too slow'}")
    time.sleep(1)
if GPUS and min(memory(c) for c in range(len(SERVE))) < 400:
    raise SystemExit("a server answers, but its model is not on the card")
print(f"both serve after {time.time() - waiting:.0f} s")


# %%
def ask(card, row):
    alias, about = list(SERVE.values())[card][1:]
    body = {"model": alias, "messages": row["prompt"], "temperature": 0, "max_tokens": 400} | SERVED["asks"]
    url = f"http://127.0.0.1:{8100 + card}/v1/chat/completions"
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    took, wrote = time.perf_counter() - t, d["choices"][0]["message"]["content"] or ""
    if d["choices"][0]["finish_reason"] != "stop":
        wrote = ""  # cut off: the gateway would throw it away
    return {
        "request_id": row["request_id"], "run_id": row["run_id"],
        "text": Shape.load(about["shape"]).expand(wrote) if about else wrote, "wrote": wrote,
        "seconds": round(took, 4), "in": d["usage"]["prompt_tokens"], "out": d["usage"]["completion_tokens"],
        "guessed": (d.get("timings") or {}).get("draft_n_accepted", 0),
    }  # fmt: skip


def middle(xs, share):
    return round(sorted(xs)[min(len(xs) - 1, int(len(xs) * share))], 4)


def speed(card):
    """The same questions at every load; each number comes with the load it was measured at."""
    dev = rows_of("dev")
    out = []
    with ThreadPoolExecutor(max(LOADS)) as pool:
        list(pool.map(lambda r: ask(card, r), (dev * 64)[: 64 if GPUS else 2]))  # warm up
    for load in LOADS:
        many = max(ASKED, 20 * load) if GPUS else ASKED
        rows = (dev * (1 + many // len(dev)))[:many]
        with ThreadPoolExecutor(load) as pool:
            t = time.perf_counter()
            said = list(pool.map(lambda r: ask(card, r), rows))
            took = time.perf_counter() - t
        seconds, words = [a["seconds"] for a in said], sum(a["out"] for a in said)
        out.append({
            "in_flight": load, "questions": many, "questions_per_s": round(many / took, 3),
            "p50_s": middle(seconds, 0.5), "p95_s": middle(seconds, 0.95),
            "share_guessed": round(sum(a["guessed"] for a in said) / words, 3),
        })  # fmt: skip
        print(list(SERVE)[card], out[-1], flush=True)
    return {"loads": out, "tokens": {k: round(sum(a[k] for a in said) / len(said), 1) for k in ("in", "out")}}


# one after the other: this machine has few processor cores, and a server keeps one busy
STUDENTS_HERE = [card for card, (_, _, about) in enumerate(SERVE.values()) if about]
SPEEDS = {list(SERVE)[card]: speed(card) for card in STUDENTS_HERE}
machine = {"server": SERVED["server"], "card": "Tesla T4" if GPUS else None, "processors": os.cpu_count()}

# %% [markdown]
# ## The answers


# %%
def answered(part, rows):
    """Everybody's answers to one set of questions, and whose they are: the scores name them by this hash."""
    out = {}
    for card, name in enumerate(SERVE):
        with ThreadPoolExecutor(min(8, SLOTS)) as pool:
            said = list(pool.map(lambda r, c=card: ask(c, r), rows))
        path = OUT / f"{part}-{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(a, ensure_ascii=False) + "\n" for a in said)
        out[name] = sha(path)
        # nobody reads an exam's questions or answers, and people read logs
        shown = [] if part == "golden" else [a["text"] for a in said[:2]]
        print(part, name, len(said), "answers; for example:", shown, flush=True)
    return out


made_with = {"plan": PLAN and PLAN.hash, "rehearsal": REHEARSAL, "dataset": DATASET, "asks": SERVED["asks"]}
made_with["distill"] = run(f"git -C {W}/distill rev-parse HEAD").strip()
cases = prompts(CASES)
if PART == "dev":
    hashes = {"must-pass": answered("must-pass", cases), "dev": answered("dev", rows_of("dev"))}
    students = {
        name: {"model": ABOUT[name], **SPEEDS[name], "answers": {part: h[name] for part, h in hashes.items()}}
        for name in SERVE
    }
    (OUT / "trial.json").write_text(json.dumps(made_with | {"machine": machine, "students": students}, indent=1))
else:
    (OUT / "speed.json").write_text(json.dumps(SPEEDS | machine | {"model": ABOUT[CHOSEN]}, indent=1))
    opened = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    goldens = rows_of("dev")[:12] if REHEARSAL else rows_of("golden")
    hostile = attacks.prompts(attacks.exam(rows_of("dev")))[: 12 if REHEARSAL else None]
    hashes = {p: answered(p, rows) for p, rows in (("must-pass", cases), ("golden", goldens), ("attacks", hostile))}
    exam = made_with | {
        "goldens_opened": opened, "goldens": len(goldens), "chosen": CHOSEN, "model": ABOUT[CHOSEN],
        "answers": {f"{part}-{name}": h[name] for part, h in hashes.items() for name in SERVE},
    }  # fmt: skip
    (OUT / "exam.json").write_text(json.dumps(exam, indent=1))  # last: without it the exam did not finish
for p in servers.values():
    p.terminate()
shutil.rmtree(W / "distill", ignore_errors=True)
print(f"{(time.time() - START) / 60:.1f} min")
