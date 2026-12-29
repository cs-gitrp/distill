# %% [markdown]
# # An agent serves simulated customers: tau2's telecom tasks, recorded by the Distill gateway
#
# [tau2-bench](https://github.com/sierra-research/tau2-bench) is a public exam for agents. A customer whose phone
# doesn't work writes to an agent. The agent has a policy and tools, the customer has the phone in hand, and at the end
# the state of phone and account says whether the trouble is gone. No model is asked for a mark. Its code runs here
# unchanged.
#
# `PART` says which tasks: `train` (to learn from), `practice` (for every choice before the exam) or `exam` (once for
# each agent). No trouble is in two of them. `WHO` plays the agent: `teacher` is gpt-oss-20b, any other name a small
# model that `tau2_sft.py` left behind, trained (`2b`) or not (`2b-untrained`). The customer is always gpt-oss-20b, with
# the same seeds for every agent
# ([ADR-0028](https://github.com/cs-gitrp/distill/blob/main/adr/0028-a-public-agent-exam-on-tau2-telecom.md)).
#
# For the exam `WHO` is `teacher`, `student` or `student-untrained`. Which student that is, how long the teacher thinks
# and how often a task is tried isn't set here: it follows from the plan in `results/ledger.jsonl` and the practice.
# Without an open plan, or with another game than the plan's, the exam stays closed (`tools/tau2_exam.py`).
#
# The agent's calls go through Distill's gateway like those of any app. Each finished conversation is written down at
# once. A run that is out of time stops by itself, and the next one goes on from what it left (`--from`).
#
# With `SCRIPT` a few lines of code play both sides, from the solution of each task: a rehearsal of everything else,
# without a card. It never touches the exam's tasks. Without a card and without `SCRIPT` a tiny model talks to itself.

# %%
PART = "practice"  # "train", "practice" or "exam"
WHO = "teacher"
EFFORT = "low"  # how long the teacher thinks
TRIES = 1
MINUTES = 60  # from the start: no conversation begins after this, and those under way get a quarter of an hour more
SCRIPT = False
DISTILL = "main"
TAU2 = "989d3285ae669e49503324bdb9981bf14fccedeb"  # version 2.0.0
LLAMA = "b13683"
PEOPLE = 8  # conversations at once
ROOM = 81920  # tokens that all conversations on a card share
ROOM_SMALL = 163840  # the same for a small model
MOST = 2048  # tokens of one reply

# %%
import hashlib, json, os, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

START = time.time()
OUT, W, IN = Path("/kaggle/working"), Path("/tmp/w"), Path("/kaggle/input")
CURL = "curl -sSfL --retry 8 --retry-all-errors"  # a server hangs up now and then, and a card costs hours
W.mkdir(exist_ok=True)
GPUS = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("Tesla T4")
if SCRIPT and (GPUS or PART == "exam"):
    raise SystemExit("a rehearsal needs no card and never sees the exam")
if GPUS == 1 or (PART == "exam" and not GPUS):
    raise SystemExit("this needs both cards")
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
people = PEOPLE if GPUS or SCRIPT else 2
print("GPUs:", GPUS, "|", PART, WHO)


def run(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV)
    print(f"$ {cmd[:150]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode:
        print(r.stdout[-3000:])
        raise SystemExit("the setup failed, so nobody has played")
    return r.stdout


def start(cmd, log, **env):
    return subprocess.Popen(cmd, shell=True, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=ENV | env)


def up(url, process, log, seconds=600):
    until = time.time() + seconds
    while time.time() < until and process.poll() is None:
        try:
            if urllib.request.urlopen(url, timeout=3).status == 200:
                return True
        except OSError:
            pass
        time.sleep(1)
    print(f"{url} did not come up:", Path(log).read_text()[-3000:])
    return False


# %% [markdown]
# ## Install
# tau2 is installed from its own lock file, so everybody who checks out this version plays the same game.

# %%
GH = "https://github.com"
KIND = "ubuntu-cuda-12.8-x64" if GPUS else "ubuntu-x64"
TEACHER = ("ggml-org/gpt-oss-20b-GGUF", "gpt-oss-20b-MXFP4.gguf")
CUSTOMER = TEACHER if GPUS else ("Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf")
run(f"{sys.executable} -m pip install -q uv")
rel = f"{GH}/ggml-org/llama.cpp/releases/download/{LLAMA}"
tars = [f"llama-{LLAMA}-bin-{KIND}.tar.gz"] + ([f"cudart-llama-{LLAMA}-bin-{KIND}.tar.gz"] if GPUS else [])
keep = ("/pyproject.toml", "/uv.lock", "/README.md", "/LICENSE", "/src/")
keep += ("/data/tau2/domains/telecom/", "/data/tau2/multilingual/en/")
jobs = [
    f"git clone -q {GH}/cs-gitrp/distill {W}/distill && cd {W}/distill && git checkout -q {DISTILL} "
    "&& cd backend && uv sync -q --frozen --python 3.12",
    f"git clone -q --filter=blob:none --no-checkout {GH}/sierra-research/tau2-bench {W}/tau2 && cd {W}/tau2 "
    f"&& git sparse-checkout set --no-cone {' '.join(map(repr, keep))} && git checkout -q {TAU2} "
    "&& uv sync -q --frozen --no-dev --python 3.12",
]
if not SCRIPT:
    jobs += [
        f"mkdir -p {W}/llama && "
        + " && ".join(f"{CURL} -o {W}/{t} {rel}/{t} && tar xzf {W}/{t} -C {W}/llama" for t in tars),
        f"{CURL} -o {W}/customer.gguf https://huggingface.co/{CUSTOMER[0]}/resolve/main/{CUSTOMER[1]}",
    ]
with ThreadPoolExecutor(4) as pool:
    list(pool.map(run, jobs))
PY, TAU = f"{W}/distill/backend/.venv/bin/python", f"{W}/tau2/.venv/bin/python"
print(f"installed after {(time.time() - START) / 60:.1f} min")

# %% [markdown]
# ## Who plays, and may the exam be opened?

# %%
LOW = {"chat_template_kwargs": {"reasoning_effort": "low"} if GPUS else {"enable_thinking": False}}
GAME = {
    "customer": {"model": "gpt-oss-20b", "args": {"temperature": 0.7, "extra_body": {} if SCRIPT else LOW}},
    "task": "telecom", "tau2": TAU2, "llama_cpp": LLAMA, "most_tokens": MOST, "people": people,
}  # fmt: skip
PLAN = None
if PART == "exam":
    (W / "game.json").write_text(json.dumps(GAME))
    said = run(f"cd {W}/distill/backend && {PY} tools/tau2_exam.py sit {IN} {WHO} {W}/game.json")
    seat = json.loads(said.splitlines()[-1])
    WHO, EFFORT, TRIES, PLAN = seat["who"], seat["effort"], seat["tries"], seat["plan"]


def sha(path):
    whole = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(1 << 22):
            whole.update(part)
    return f"sha256:{whole.hexdigest()}"


STUDENT = TEMPLATE = None
if SCRIPT:
    GAME["agent"] = {"model": "scripted", "weights": None, "args": {"temperature": 0.0}}
elif WHO == "teacher":
    asks = {"chat_template_kwargs": {"reasoning_effort": EFFORT} if GPUS else {"enable_thinking": False}}
    GAME["agent"] = {
        "model": TEACHER[1].removesuffix("-MXFP4.gguf"), "weights": CUSTOMER[1],
        "args": {"temperature": 0.0, "extra_body": asks},
    }  # fmt: skip
else:
    (STUDENT,), name = IN.rglob(f"{WHO}.gguf"), WHO.removesuffix("-untrained")
    model = json.loads((STUDENT.parent / f"{name}.json").read_text())
    TEMPLATE = STUDENT.parent / f"run-{name}" / "chat_template.jinja"  # earlier turns stay as they were
    weights = model["weights" if WHO == name else "untrained"]
    if (sha(STUDENT), sha(TEMPLATE)) != (weights, model["template"]):
        raise SystemExit(f"{WHO} isn't the model that was packed")
    GAME["agent"] = {
        "model": f"{'tau2' if WHO == name else 'untrained'}-{weights[7:19]}", "weights": weights,
        "args": {"temperature": 0.0, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
    }  # fmt: skip
GAME |= {"part": PART, "who": "scripted" if SCRIPT else WHO if GPUS or STUDENT else "rehearsal", "plan": PLAN}
print(json.dumps(GAME, indent=1), "| tries:", TRIES)

# %% [markdown]
# ## Who talks to whom
# The teacher and the customers are the same model, so both cards hold it: an agent on one card serves customers on the
# other, and the other way round. A small model has a card for itself, and all customers sit on the other one.

# %% file: /tmp/w/script.py
"""Plays both sides from the solution of the task, which the player leaves in a file: some conversations go well, some
are given up, and now and then a side breaks. Only for rehearsals."""

import json
import os
import re
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app, STEPS = FastAPI(), Path(os.environ["STEPS"])


@app.get("/health")
async def health():
    return {"ok": True}


def calls(name, arguments, n):
    call = {"id": f"call_{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    return {"role": "assistant", "content": None, "tool_calls": [call]}


def says(text):
    return {"role": "assistant", "content": text}


def agent(messages, steps, luck):
    mine = [m for m in messages if m["role"] == "assistant"][1:]  # without the greeting
    if luck % 11 == 5 and len(mine) == 1:
        return None
    if len(mine) >= len(steps) or (luck % 3 == 0 and mine):
        return says("That is all.")
    step = steps[len(mine)]
    if step["requestor"] == "assistant":
        return calls(step["name"], step["arguments"], len(mine))
    return says(f"Please do {step['name']} {json.dumps(step['arguments'])}")


def customer(messages, talk, luck, again):
    last = messages[-1]
    if luck % 13 == 7 and not again and len(messages) > 3:
        return None
    if last["role"] == "tool":
        return says("Done.")
    if asked := re.match(r"Please do (\w+) (.*)", last.get("content") or ""):
        return calls(asked[1], json.loads(asked[2]), len(messages))
    return says("###STOP###" if last.get("content") == "That is all." else f"[talk {talk}] My phone doesn't work.")


@app.post("/v1/chat/completions")
async def answer(request: Request):
    messages = (await request.json())["messages"]
    if talk := request.headers.get("x-talk"):
        about = json.loads((STEPS / f"{talk}.json").read_text())
        said = customer(messages, talk, about["luck"], about["again"])
    else:
        talk = re.search(r"\[talk (\w+)\]", " ".join(m.get("content") or "" for m in messages))[1]
        about = json.loads((STEPS / f"{talk}.json").read_text())
        said = agent(messages, about["steps"], about["luck"])
    if said is None:
        return JSONResponse({"error": {"message": "the reply can't be read", "type": "server_error"}}, 500)
    n, out = sum(len(json.dumps(m)) for m in messages) // 4, len(json.dumps(said)) // 4
    why = "tool_calls" if said.get("tool_calls") else "stop"
    used = {"prompt_tokens": n, "completion_tokens": out, "total_tokens": n + out}
    choice = {"index": 0, "finish_reason": why, "message": said}
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "scripted",
        "choices": [choice],
        "usage": used,
    }


# %% file: /tmp/w/gateway.py
"""Distill's own gateway. Only its sink is different: it writes the raw calls to a file, because nobody real is in them.
One key for each card an agent can sit on."""

import json
import os
import threading
from dataclasses import asdict

from distill_core.events import Keep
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


def app_at(url):
    return App("synthetic", "tau2", f"{url}/v1", "none", Keep.CONTENT, explicit_content=False)


apps = {key_digest(f"agent-{i}"): app_at(url) for i, url in enumerate(json.loads(os.environ["AGENTS"]))}
app = create_app(Settings(apps, os.urandom(32), read_timeout_s=900.0), File(os.environ["RECORD"]))

# %%
LIBS, SERVER = "", ""
if not SCRIPT:
    SERVER = run(f"find {W}/llama -name llama-server -type f | head -1").strip()
    own = sorted({str(p.parent) for p in (W / "llama").rglob("*.so*")})
    # Kaggle keeps the driver in a folder of its own. Without it llama.cpp says nothing and answers from the processor
    LIBS = ":".join(filter(None, [*own, os.environ.get("LD_LIBRARY_PATH"), "/usr/local/nvidia/lib64"]))
    if run(f"LD_LIBRARY_PATH={LIBS} {SERVER} --list-devices 2>&1").count("CUDA") < GPUS:
        raise SystemExit("llama.cpp does not see the cards, so nobody has played")


def serve(port, file, card, room, *more):
    """A model on a card, with as much room for conversations as fits beside it."""
    sizes = ((people, room), (people, room * 3 // 4), (people * 3 // 4, room // 2)) if GPUS else ((2, 24576),)
    for slots, room in sizes:
        log = OUT / f"llama-{port}.log"
        cmd = (
            f"exec {SERVER} -m {file} --host 127.0.0.1 --port {port} -np {slots} -c {room} --kv-unified --jinja "
            f"-n {MOST} {'-ngl 99' if GPUS else ''} {' '.join(more)}"
        )
        p = start(cmd, log, LD_LIBRARY_PATH=LIBS, CUDA_VISIBLE_DEVICES=str(card))
        if up(f"http://127.0.0.1:{port}/health", p, log):
            print(f"port {port}: {slots} conversations share {room} tokens", flush=True)
            return p, slots, room
        p.kill()
        p.wait()
    raise SystemExit("the model did not start")


def small():
    return serve(8101, STUDENT, 0, ROOM_SMALL, "--chat-template-file", str(TEMPLATE))


if SCRIPT:
    (W / "steps").mkdir(exist_ok=True)
    log = OUT / "script.log"
    p = start(f"cd {W} && {PY} -m uvicorn --port 8101 --log-level warning script:app", log, STEPS=str(W / "steps"))
    servers, AGENTS, CUSTOMERS, SERVED = [p], [8101], [8101], []
    if not up("http://127.0.0.1:8101/health", p, log, 60):
        raise SystemExit("the script did not start")
else:
    big = [0, 1][: max(1, GPUS)] if STUDENT is None else [1]
    with ThreadPoolExecutor(2) as pool:
        sat = [pool.submit(small)] if STUDENT else []
        sat += [pool.submit(serve, 8101 + i, f"{W}/customer.gguf", i, ROOM) for i in big]
        found = [f.result() for f in sat]
    servers, SERVED = [p for p, _, _ in found], [[n, room] for _, n, room in found]
    AGENTS = [8101] if STUDENT else [8101 + i for i in big]
    CUSTOMERS = [8101 + i for i in big[::-1]]


def hello(port):
    """Tokens a second for one short answer. A fresh server takes a minute for its first one."""
    body = {"messages": [{"role": "user", "content": "Count from 1 to 60 in words."}], "max_tokens": 120}
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    for _ in range(2):
        t = time.time()
        with urllib.request.urlopen(req, timeout=420) as r:
            rate = json.load(r)["usage"]["completion_tokens"] / (time.time() - t)
    return round(rate, 1)


if GPUS:
    rates = list(map(hello, sorted({*AGENTS, *CUSTOMERS})))
    print("tokens a second:", rates, run("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader"))
    if min(rates) < 15:
        raise SystemExit("a model is not running on its card, so nobody has played")
uv = f"cd {W} && {PY} -m uvicorn --host 127.0.0.1 --log-level warning --port 9000 gateway:app"
gateway = start(
    uv, W / "gateway.log", RECORD=str(OUT / "calls.jsonl"),
    AGENTS=json.dumps([f"http://127.0.0.1:{p}" for p in AGENTS]),
)  # fmt: skip
if not up("http://127.0.0.1:9000/v1/health", gateway, W / "gateway.log", 60):
    raise SystemExit("the gateway did not start")

# %% [markdown]
# ## Play
# The four tries of a task differ in their seed, so in what the customer says. A side that breaks is named: an agent
# that writes what nobody can read has not solved the task; a broken customer is replaced, at most twice; and when a
# server of ours breaks everything stops, because nobody can be blamed for that.

# %% file: /tmp/w/play.py
import hashlib
import json
import os
import queue
import random
import sys
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

from loguru import logger

logger.remove()
logger.add(json.loads(Path(sys.argv[1]).read_text())["out"] + "/tau2.log", level="WARNING")
import litellm
from distill_envs.tau2 import tasks_for, trouble
from tau2.data_model.simulation import TextRunConfig
from tau2.runner.build import build_text_orchestrator
from tau2.runner.helpers import get_tasks, load_task_splits
from tau2.runner.simulation import run_simulation

litellm.suppress_debug_info = True
P = json.loads(Path(sys.argv[1]).read_text())
OUT, STEPS = Path(P["out"]), Path(P["steps"])
OURS = (litellm.APIConnectionError, litellm.Timeout, litellm.ServiceUnavailableError, litellm.BadGatewayError)
# as tau2 draws them: one seed for each try, the same for every task and every agent
draw = random.Random(300)
SEEDS = [draw.randint(0, 1000000) for _ in range(P["tries"])]
AGAIN = 2


class Broke(Exception):
    def __init__(self, who, why):
        super().__init__(f"{who}: {type(why).__name__}: {why}")
        self.who, self.ours = who, isinstance(why, OURS)


class Watched:
    """One side of a conversation: what it used, and that it was this side that broke."""

    def __init__(self, who, side):
        self.who, self.step, self.used, self.seconds = who, side.generate_next_message, Counter(), 0.0
        side.generate_next_message = self.turn

    def turn(self, message, state):
        t = time.time()
        try:
            said, state = self.step(message, state)
            said.validate()
        except Exception as e:
            raise Broke(self.who, e) from e
        self.seconds += time.time() - t
        usage = (said.raw_data or {}).get("usage") or {}
        self.used["turns"] += 1
        self.used["in"] += usage.get("prompt_tokens") or 0
        self.used["out"] += usage.get("completion_tokens") or 0
        self.used["read_before"] += (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        return said, state


def settings(run_id, place):
    port = P["customers"][place % len(P["customers"])]
    return TextRunConfig(
        domain="telecom",
        agent="llm_agent",
        user="user_simulator",
        llm_agent=f"openai/{P['agent']['model']}",
        llm_args_agent={
            "api_base": "http://127.0.0.1:9000/v1",
            "api_key": f"agent-{place % P['places']}",
            "extra_headers": {"X-Distill-Run": run_id, "X-Distill-Task": P["task"], "X-Distill-Capture": "content"},
            "timeout": 900,
            **P["agent"]["args"],
        },
        llm_user=f"openai/{P['customer']['model']}",
        llm_args_user={
            "api_base": f"http://127.0.0.1:{port}/v1",
            "api_key": "none",
            "extra_headers": {"X-Talk": run_id},
            "timeout": 900,
            **P["customer"]["args"],
        },
    )


def talk(task, trial, place, again):
    run_id, t, sides = uuid.uuid4().hex, time.time(), []
    seed = SEEDS[trial] + 1000 * again
    if P["script"]:
        luck = int(hashlib.sha256(f"{task.id}{trial}".encode()).hexdigest(), 16)
        steps = [
            a.model_dump(include={"requestor", "name", "arguments"}) for a in task.evaluation_criteria.actions or []
        ]
        (STEPS / f"{run_id}.json").write_text(json.dumps({"steps": steps, "luck": luck, "again": again}))
    game = build_text_orchestrator(settings(run_id, place), task, seed=seed)
    sides = [Watched("agent", game.agent), Watched("customer", game.user)]
    why = None
    try:
        end = run_simulation(game)
        ended, reward = str(end.termination_reason.value), float(end.reward_info.reward)
    except Broke as e:
        if e.ours:
            raise
        ended, reward, why = f"{e.who}_broke", 0.0, str(e)[:400]
    row = {
        "run_id": run_id, "task": task.id, "kind": trouble(task.id).kind, "faults": len(trouble(task.id).faults),
        "trial": trial, "seed": seed, "again": again, "who": P["who"], "reward": reward, "solved": reward > 1 - 1e-6,
        "ended": ended, "why": why, "at": t, "seconds": round(time.time() - t, 1),
    }  # fmt: skip
    for s in sides:
        row |= {f"{s.who}_{k}": s.used[k] for k in ("turns", "in", "out", "read_before")}
        row[f"{s.who}_seconds"] = round(s.seconds, 1)
    return row


splits = load_task_splits("telecom")
names = tasks_for(P["part"], splits, splits["full"])[: P["most"] or None]
tasks = {t.id: t for t in get_tasks("telecom", task_split_name="full")}
wanted = [(n, k) for k in range(P["tries"]) for n in names]  # a run that is cut off has whole rounds
done = {}
for path in P["before"]:  # an earlier run of the same game
    for row in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines()):
        done[row["task"], row["trial"]] = row
marks, lock, failed = open(OUT / "marks.jsonl", "a", encoding="utf-8"), threading.Lock(), []
places = [0] * P["people"]
todo = queue.Queue()
for w in wanted:
    if w in done:
        marks.write(json.dumps(done[w]) + "\n")
    else:
        todo.put(w)
print(
    len(names), "tasks,", len(wanted), "conversations,", len(wanted) - todo.qsize(), "of them played before", flush=True
)
rows, began = list(done.values()), time.time()


def work(place):
    while time.time() < P["until"] and not failed:
        try:
            name, trial = todo.get_nowait()
        except queue.Empty:
            return
        try:
            for again in range(AGAIN + 1):
                row = talk(tasks[name], trial, place, again)
                if row["ended"] != "customer_broke":
                    break
        except Exception as e:  # ours: a server, or this program
            failed.append(f"{type(e).__name__}: {e}"[:600])
            return
        with lock:
            marks.write(json.dumps(row, ensure_ascii=False) + "\n")
            marks.flush()
            rows.append(row)
            if len(rows) % 10 == 0:
                a_minute = (len(rows) - len(done)) / (time.time() - began) * 60
                print(f"{len(rows)} of {len(wanted)}, {a_minute:.2f} a minute", flush=True)


crew = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(P["people"])]
for c in crew:
    c.start()
for c in crew:
    c.join(max(1.0, P["until"] + 900 - time.time()))


def share(some):
    return round(sum(r["solved"] for r in some) / len(some), 3) if some else None


with lock:  # what is still being said now doesn't count
    said = list(rows)
    marks.close()
short = {
    "conversations": len(said), "wanted": len(wanted), "finished": len(said) == len(wanted) and not failed,
    "solved": share(said),
    "by_kind": {k: share([r for r in said if r["kind"] == k]) for k in sorted({r["kind"] for r in said})},
    "ended": Counter(r["ended"] for r in said), "customer_replaced": sum(r["again"] for r in said),
    "failed": failed, "played_s": round(time.time() - began, 1),
}  # fmt: skip
if said:
    whole = ("seconds", "agent_turns", "agent_in", "agent_read_before", "agent_out", "customer_turns", "customer_out")
    short["each"] = {k: round(sum(r[k] for r in said) / len(said), 1) for k in whole}
(OUT / "played.json").write_text(json.dumps(short, indent=1))
print(json.dumps(short, indent=1), flush=True)
os._exit(1 if failed else 0)

# %%
SAME = hashlib.sha256(json.dumps(GAME, sort_keys=True).encode()).hexdigest()
# earlier runs of this very game are gone on from. For the exam the practice is attached too: it chose the student
attached = [json.loads(p.read_text()) | {"at": p.parent} for p in IN.rglob("about.json")]
earlier = [a for a in attached if a["part"] == PART and a["who"] == GAME["who"]]
if any(a["same"] != SAME for a in earlier) or (PART != "exam" and len(earlier) != len(attached)):
    raise SystemExit("some of the attached runs were played with other settings")
plan = GAME | {
    "tries": TRIES, "people": people, "places": len(AGENTS), "customers": CUSTOMERS, "until": START + 60 * MINUTES,
    "most": 0 if GPUS or SCRIPT else 2, "script": SCRIPT, "out": str(OUT), "steps": str(W / "steps"),
    "before": [str(a["at"] / "marks.jsonl") for a in earlier],
}  # fmt: skip
(W / "plan.json").write_text(json.dumps(plan))
src = os.pathsep.join(f"{W}/distill/backend/{d}/src" for d in ("envs", "learning"))
p = subprocess.Popen(
    [TAU, f"{W}/play.py", f"{W}/plan.json"], cwd=f"{W}/tau2", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    text=True, env=ENV | {"PYTHONPATH": src},
)  # fmt: skip
for line in p.stdout:
    print(line, end="", flush=True)
code = p.wait()
time.sleep(2)  # the gateway writes its last calls
gateway.terminate()
gateway.wait(60)
for s in servers:
    s.terminate()
    s.wait(60)

# %%
for a in earlier:  # so the last run holds all of it
    with open(OUT / "calls.jsonl", "a", encoding="utf-8") as f:
        f.write((a["at"] / "calls.jsonl").read_text(encoding="utf-8"))
played = json.loads((OUT / "played.json").read_text()) if (OUT / "played.json").exists() else {"finished": False}
about = GAME | {
    "same": SAME, "tries": TRIES, "finished": played["finished"], "served": SERVED, "replay": None,
    "played_s": round(played.get("played_s", 0) + sum(a["played_s"] for a in earlier), 1),
    "distill": run(f"git -C {W}/distill rev-parse HEAD").strip(), "minutes": round((time.time() - START) / 60, 1),
}  # fmt: skip
(OUT / "about.json").write_text(json.dumps(about, indent=1))
print(json.dumps(about, indent=1))
if code:
    raise SystemExit("something of ours broke; what was finished before is kept")

# %% [markdown]
# ## What does a conversation take on the small model's card?
# During the exam that card also waits for customers. So the calls of the first try of every task are sent again, in
# their order and as many conversations at once as before, to a server that hasn't seen them. Nobody reads the replies.

# %% file: /tmp/w/replay.py
import json
import queue
import sys
import threading
import time
import urllib.request
from pathlib import Path

a = json.loads(sys.argv[1])
first = {m["run_id"] for m in map(json.loads, open(a["marks"], encoding="utf-8")) if m["trial"] == 0}
talks = {}
for call in map(json.loads, open(a["calls"], encoding="utf-8")):
    if call["run_id"] in first:
        talks.setdefault(call["run_id"], []).append((call["at"], call["request_body"]))
todo, took, failed = queue.Queue(), [], []
for run in sorted(talks):
    todo.put([body for _, body in sorted(talks[run])])


def work():
    while not failed:
        try:
            bodies = todo.get_nowait()
        except queue.Empty:
            return
        for body in bodies:
            t = time.time()
            req = urllib.request.Request(a["url"], body.encode(), {"content-type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=900) as r:
                    r.read()
            except urllib.error.HTTPError as e:  # a reply that can't be read took its time all the same
                e.read()
            except OSError as e:
                failed.append(str(e))
                return
            took.append(time.time() - t)


crew = [threading.Thread(target=work) for _ in range(a["at_once"])]
t = time.time()
for c in crew:
    c.start()
for c in crew:
    c.join()
seconds, took = time.time() - t, sorted(took)
if failed or not took:
    raise SystemExit(f"the server broke: {failed}")
found = {
    "conversations": len(first), "at_once": a["at_once"], "seconds": round(seconds, 3), "turns": len(took),
    "turn_p50_s": round(took[len(took) // 2], 3), "turn_p95_s": round(took[int(0.95 * (len(took) - 1))], 3),
}  # fmt: skip
Path(a["out"]).write_text(json.dumps(found))
print(json.dumps(found))

# %%
if STUDENT and played["finished"]:
    p, slots, _ = small()
    hello(8101)
    ask = {
        "marks": str(OUT / "marks.jsonl"), "calls": str(OUT / "calls.jsonl"), "at_once": people,
        "url": "http://127.0.0.1:8101/v1/chat/completions", "out": str(W / "replay.json"),
    }  # fmt: skip
    (W / "ask.json").write_text(json.dumps(ask))
    run(f'{PY} {W}/replay.py "$(cat {W}/ask.json)"')
    about["replay"] = json.loads((W / "replay.json").read_text()) | {"slots": slots}
    (OUT / "about.json").write_text(json.dumps(about, indent=1))
    print(about["replay"])
    p.terminate()
