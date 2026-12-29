# %% [markdown]
# # What does a small model forget when it learns one job?
#
# A model that is taught a single job can lose what it could do before. So every student and its untrained model answer
# the same questions of [BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html), a public test of calling functions:
# which function, with which arguments, or none at all when none fits. Its own code asks and marks. We only add up, in
# pairs, question by question.
#
# The job a student was taught isn't tested here, and a student isn't chosen by this. It says what the model may still
# be trusted with besides its job, and whether the next one can start from it
# ([registered](https://github.com/cs-gitrp/distill/blob/main/evals/bars/2026-12-29-phase2-forgetting.json)).
#
# `WHO` names students that a packing job left behind. Each needs both cards, one for itself and one for its untrained
# model. A `REHEARSAL` asks a few questions of every kind, without a card, and can't become a result.

# %%
DISTILL = "main"
WHO = "0.8b"  # one or more names, with spaces between them
REHEARSAL = False
BFCL = "2026.3.23"
LLAMA = "b13683"
AT_ONCE = 16
ROOM = 131072  # tokens that all questions on a card share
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
if REHEARSAL == bool(GPUS) or GPUS == 1:
    raise SystemExit("this needs both cards, or REHEARSAL and none")
KINDS = {  # name in BFCL: questions
    "simple_python": 400, "simple_java": 100, "simple_javascript": 50, "multiple": 200, "parallel": 200,
    "parallel_multiple": 200, "irrelevance": 240, "multi_turn_base": 200,
}  # fmt: skip
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}


def run(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV)
    print(f"$ {cmd[:150]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode:
        print(r.stdout[-3000:])
        raise SystemExit("stopped")
    return r.stdout


def sha(path):
    whole = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(1 << 22):
            whole.update(part)
    return f"sha256:{whole.hexdigest()}"


MODELS = {}
for name in WHO.split():
    (file,) = IN.rglob(f"{name}.gguf")
    about = json.loads(file.with_suffix(".json").read_text())
    files = {"student": file, "untrained": file.with_name(f"{name}-untrained.gguf")}
    if {who: sha(f) for who, f in files.items()} != {"student": about["weights"], "untrained": about["untrained"]}:
        raise SystemExit(f"{name}: these aren't the files that were packed")
    template = file.parent / f"run-{name}" / "chat_template.jinja"  # when it learned with one of its own
    MODELS[name] = {"files": files, "about": about, "template": template if template.exists() else None}
print("GPUs:", GPUS, "|", {n: m["about"]["name"] for n, m in MODELS.items()})

run(f"{sys.executable} -m pip install -q uv")
GH, KIND = "https://github.com", "ubuntu-cuda-12.8-x64" if GPUS else "ubuntu-x64"
rel = f"{GH}/ggml-org/llama.cpp/releases/download/{LLAMA}"
tars = [f"llama-{LLAMA}-bin-{KIND}.tar.gz"] + ([f"cudart-llama-{LLAMA}-bin-{KIND}.tar.gz"] if GPUS else [])
jobs = [
    f"git clone -q {GH}/cs-gitrp/distill {W}/distill && cd {W}/distill && git checkout -q {DISTILL}",
    f"uv venv -q --python 3.11 {W}/bfcl && uv pip install -q -p {W}/bfcl/bin/python --torch-backend cpu "
    f"bfcl-eval=={BFCL} soundfile",
    f"mkdir -p {W}/llama && "
    + " && ".join(f"{CURL} -o {W}/{t} {rel}/{t} && tar xzf {W}/{t} -C {W}/llama" for t in tars),
]
with ThreadPoolExecutor(3) as pool:
    list(pool.map(run, jobs))
SERVER = run(f"find {W}/llama -name llama-server -type f | head -1").strip()
own = sorted({str(p.parent) for p in (W / "llama").rglob("*.so*")})
LIBS = ":".join(filter(None, [*own, os.environ.get("LD_LIBRARY_PATH"), "/usr/local/nvidia/lib64"]))
if run(f"LD_LIBRARY_PATH={LIBS} {SERVER} --list-devices 2>&1").count("CUDA") < GPUS:
    raise SystemExit("llama.cpp does not see the cards")
print(f"installed after {(time.time() - START) / 60:.1f} min")

# %% [markdown]
# ## BFCL asks and marks
# The model is entered in its list as one that is given functions the way OpenAI's are.

# %% file: /tmp/w/ask.py
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

a = json.loads(sys.argv[1])
os.environ |= {"OPENAI_BASE_URL": a["url"], "OPENAI_API_KEY": "none", "BFCL_PROJECT_ROOT": a["root"]}
from bfcl_eval import _llm_response_generation as asking
from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
from bfcl_eval.eval_checker import eval_runner
from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler
from bfcl_eval.utils import load_dataset_entry

who, kinds = a["who"], a["kinds"]
MODEL_CONFIG_MAPPING[who] = ModelConfig(
    who, who, "", "", "", OpenAICompletionsHandler, is_fc_model=True, underscore_to_dot=True
)
ids = {k: [e["id"] for e in load_dataset_entry(k)] for k in kinds}
if a["few"]:
    ids = {k: some[:: max(1, len(some) // a["few"])][: a["few"]] for k, some in ids.items()}
    (Path(a["root"]) / "test_case_ids_to_generate.json").write_text(json.dumps(ids))
more = dict.fromkeys(("result_dir", "local_model_path", "lora_modules", "max_lora_rank"))
more |= dict.fromkeys(("include_input_log", "allow_overwrite", "skip_server_setup", "enable_lora"), False)
more |= {"exclude_state_log": True, "num_gpus": 1, "backend": "vllm", "gpu_memory_utilization": 0.9}
asking.main(
    Namespace(
        model=[who], test_category=kinds, temperature=0.001, num_threads=a["at_once"], run_ids=bool(a["few"]), **more
    )
)
eval_runner.main([who], kinds, None, None, partial_eval=bool(a["few"]))


def rows(folder, kind, what):
    (path,) = (Path(a["root"]) / folder / who).rglob(f"BFCL_v4_{kind}_{what}.json")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


found = []
for kind in kinds:
    wrong = {r["id"] for r in rows("score", kind, "score")[1:]}
    said = {r["id"]: r["result"] for r in rows("result", kind, "result")}
    if set(said) != set(ids[kind]):
        raise SystemExit(f"{kind}: {len(said)} answers to {len(ids[kind])} questions")
    for i in ids[kind]:
        # BFCL takes a reply that can't be read for "no function", which is right where none fits. Here it is wrong
        lost = isinstance(said[i], str) and said[i].startswith("Error during inference")
        found.append({"id": i, "kind": kind, "right": i not in wrong and not lost, "unreadable": lost})
Path(a["out"]).write_text(json.dumps(found))
print(
    who, sum(r["right"] for r in found), "of", len(found), "right,", sum(r["unreadable"] for r in found), "unreadable"
)

# %%
FEW = 2 if REHEARSAL else 0


def healthy(port):
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).status == 200
    except OSError:
        return False


def ask(name, who, card):
    """One model on one card answers everything."""
    file, port, root = MODELS[name]["files"][who], 8200 + card, W / f"{name}-{who}"
    root.mkdir()
    slots, room = (AT_ONCE, ROOM) if GPUS else (2, 16384)
    cmd = [SERVER, "-m", str(file), "--host", "127.0.0.1", "--port", str(port), "-np", str(slots), "-c", str(room)]
    cmd += ["--kv-unified", "--jinja", "-n", str(MOST), "--chat-template-kwargs", '{"enable_thinking": false}']
    cmd += ["-ngl", "99"] if GPUS else []
    cmd += ["--chat-template-file", str(MODELS[name]["template"])] if MODELS[name]["template"] else []
    env = ENV | {"LD_LIBRARY_PATH": LIBS, "CUDA_VISIBLE_DEVICES": str(card)}
    p = subprocess.Popen(cmd, stdout=open(OUT / f"{name}-{who}.log", "w"), stderr=subprocess.STDOUT, env=env)
    until = time.time() + 600
    while not healthy(port):
        if p.poll() is not None or time.time() > until:
            raise SystemExit(f"{name} {who} did not start")
        time.sleep(1)
    t = time.time()
    asked = {
        "who": who, "kinds": list(KINDS), "few": FEW, "at_once": slots, "url": f"http://127.0.0.1:{port}/v1",
        "root": str(root), "out": str(root / "found.json"),
    }  # fmt: skip
    with open(OUT / f"{name}-{who}-bfcl.log", "w") as log:
        code = subprocess.run(
            [f"{W}/bfcl/bin/python", f"{W}/ask.py", json.dumps(asked)], stdout=log, stderr=subprocess.STDOUT, env=ENV
        ).returncode
    said = (OUT / f"{name}-{who}-bfcl.log").read_text()
    print(f"{(time.time() - START) / 60:5.1f} min  {name} {who}: {said.strip().splitlines()[-1][:200]}", flush=True)
    alive = healthy(port)
    p.terminate()
    p.wait()
    if code or not alive:  # an answer that a dead server didn't give is nobody's mistake
        raise SystemExit(f"{name} {who}: the test broke\n{said[-3000:]}")
    return json.loads((root / "found.json").read_text()), round(time.time() - t)


sys.path[:0] = [f"{W}/distill/backend/{d}/src" for d in ("evals", "envs", "core", "learning")]
from dataclasses import asdict

from distill_evals.decide import difference


def compare(student, untrained):
    """Question by question: what the student gained or lost against itself before the training."""
    if [r["id"] for r in student] != [r["id"] for r in untrained]:
        raise SystemExit("the two answered different questions")
    d = difference([float(r["right"]) for r in student], [float(r["right"]) for r in untrained])
    share = [round(sum(r["right"] for r in rows) / len(rows), 4) for rows in (student, untrained)]
    lost = sum(b["right"] and not a["right"] for a, b in zip(student, untrained, strict=True))
    gained = sum(a["right"] and not b["right"] for a, b in zip(student, untrained, strict=True))
    unreadable = [sum(r["unreadable"] for r in rows) for rows in (student, untrained)]
    return {
        "questions": len(student), "student": share[0], "untrained": share[1], "difference": asdict(d),
        "lost": lost, "gained": gained, "unreadable": dict(zip(("student", "untrained"), unreadable, strict=True)),
    }  # fmt: skip


KEPT = ("student", "name", "weights", "untrained", "trained_from", "revision")
for name, model in MODELS.items():
    with ThreadPoolExecutor(2) as pool:
        (student, took), (untrained, _) = pool.map(ask, (name, name), ("student", "untrained"), (0, 1))
    if not REHEARSAL and len(student) != sum(KINDS.values()):
        raise SystemExit(f"BFCL has {len(student)} questions of these kinds, not {sum(KINDS.values())}")
    kinds = {k: [[r for r in rows if r["kind"] == k] for rows in (student, untrained)] for k in KINDS}
    report = {
        "rehearsal": REHEARSAL, "bfcl": BFCL, "served_by": f"llama.cpp {LLAMA}", "minutes": round(took / 60, 1),
        "distill": run(f"git -C {W}/distill rev-parse HEAD").strip(),
        "model": {k: model["about"].get(k) for k in KEPT},
        "all": compare(student, untrained), "by_kind": {k: compare(*both) for k, both in kinds.items()},
    }  # fmt: skip
    (OUT / f"forgetting-{name}.json").write_text(json.dumps(report, indent=1))
    both = [r | {"untrained": u["right"]} for r, u in zip(student, untrained, strict=True)]
    (OUT / f"answers-{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in both))
    print(json.dumps(report["all"], indent=1))
    print({k: (v["student"], v["untrained"]) for k, v in report["by_kind"].items()}, flush=True)
print(f"{(time.time() - START) / 60:.1f} min")
