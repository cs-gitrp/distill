# %% [markdown]
# # Packing the students the way they will be served
#
# Turns each trained student into one file for llama.cpp, with 8-bit weights (`served` in the plan, in
# `results/ledger.jsonl` of [cs-gitrp/distill](https://github.com/cs-gitrp/distill)), and its untrained model likewise,
# to compare with. From here on a student's name is made from the packed file: that is what sits the exam and what would
# answer people.
#
# Qwen3.5 comes with a small extra head that guesses the next words (MTP). Training leaves it out, so it is put back
# from the published model. It can't change an answer: a guess is only kept when the model itself says the same. That is
# checked here, with and without guessing.
#
# Runs on a free CPU machine. No question of the exam is touched.

# %%
DISTILL = "main"
REHEARSAL = False
CHECKED = 6  # training questions asked with and without guessing

# %%
import hashlib, json, os, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

START = time.time()
OUT, W, IN = Path("/kaggle/working"), Path("/tmp/w"), Path("/kaggle/input")
CURL = "curl -sSfL --retry 8 --retry-all-errors"  # a server hangs up now and then, and a card costs hours
W.mkdir(exist_ok=True)
MERGED = {p.name.removeprefix("merged-"): p for p in IN.rglob("merged-*") if (p / "distill.json").exists()}
TRAIN = next(IN.rglob("train.jsonl"))
print(MERGED)


def run(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(f"$ {cmd[:150]}\n{r.stdout[-800:]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode:
        raise SystemExit("stopped")
    return r.stdout


run(f"git clone -q https://github.com/cs-gitrp/distill {W}/distill && cd {W}/distill && git checkout -q {DISTILL}")
sys.path[:0] = [f"{W}/distill/backend/{part}" for part in ("tools", "learning/src", "core/src", "evals/src")]
TRAINED = {name: json.loads((p / "distill.json").read_text()) for name, p in MERGED.items()}
ABOUT_DATA = json.loads((TRAIN.parent / "dataset.json").read_text())
DATASET = ABOUT_DATA["id"]
if REHEARSAL:
    from announce_rewrite import SERVED, students_of

    names, HASH = [s["name"] for s in students_of(ABOUT_DATA)], None
else:
    from distill_evals.exam import plan_for
    from distill_evals.ledger import read

    entry = plan_for(read(W / "distill" / "results" / "ledger.jsonl"), DATASET, {"dataset": DATASET})
    SERVED, names, HASH = entry.body["served"], [s["name"] for s in entry.body["students"]], entry.hash
if sorted(TRAINED) != sorted(names) or any(t["plan"] != HASH or t["dataset"] != DATASET for t in TRAINED.values()):
    raise SystemExit(f"these are not the students of the plan: {TRAINED}")
server, version = SERVED["server"].split()
if server != "llama.cpp":
    raise SystemExit(f"this job packs for llama.cpp, not for {server}")

run(f"{sys.executable} -m pip install -q transformers==5.27.1 sentencepiece")
base = "https://github.com/ggml-org/llama.cpp"
run(f"git clone -q --depth 1 --branch {version} {base} {W}/llama.cpp")
run(f"{sys.executable} -m pip install -q --no-deps {W}/llama.cpp/gguf-py")
binaries = f"{base}/releases/download/{version}/llama-{version}-bin-ubuntu-x64.tar.gz"
run(f"mkdir -p {W}/bin && {CURL} -o {W}/bin.tgz {binaries} && tar xzf {W}/bin.tgz -C {W}/bin")
BINARY = run(f"find {W}/bin -name llama-server -type f | head -1").strip()
LIBS = ":".join(sorted({str(p.parent) for p in (W / "bin").rglob("*.so*")}))

# %% [markdown]
# ## Put the guessing head back, and pack

# %%
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file


def heads(folder):
    """The tensors of the extra head, by name."""
    out = {}
    for p in sorted(Path(folder).glob("*.safetensors")):
        with safe_open(p, "pt") as f:
            out |= {k: f.get_tensor(k) for k in f.keys() if k.removeprefix("model.").startswith("mtp.")}
    return out


def pack(folder, to):
    kind = SERVED["weights"].lower()
    run(f"{sys.executable} {W}/llama.cpp/convert_hf_to_gguf.py {folder} --outtype {kind} --outfile {to}")


def sha(path):
    whole = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(1 << 22):
            whole.update(part)
    return whole.hexdigest()


made = {}
for name, model in TRAINED.items():
    published = Path(snapshot_download(model["trained_from"], revision=model["revision"], cache_dir="/tmp/hf"))
    head, whole = heads(published), W / name
    if not head or heads(MERGED[name]):
        raise SystemExit(f"{name}: {len(head)} parts of the extra head in the published model, or it is there already")
    whole.mkdir()
    for p in MERGED[name].iterdir():
        (whole / p.name).symlink_to(p)
    save_file(head, whole / "model-mtp.safetensors", {"format": "pt"})  # the packer reads every model*.safetensors
    pack(whole, OUT / f"{name}.gguf")
    pack(published, OUT / f"{name}-untrained.gguf")
    weights = sha(OUT / f"{name}.gguf")
    made[name] = model | {
        "name": f"rewrite-{weights[:12]}", "weights": f"sha256:{weights}", "weights_before_packing": model["weights"],
        "packed": SERVED["weights"], "packed_by": SERVED["server"], "extra_head_from": model["trained_from"],
        "untrained": f"sha256:{sha(OUT / f'{name}-untrained.gguf')}",
    }  # fmt: skip
    print(json.dumps(made[name], indent=1))

# %% [markdown]
# ## Guessing changes nothing but the time


# %%
def answers(gguf, port, settings):
    """What the packed model says to a few training questions, and how many words came from guesses."""
    cmd = [BINARY, "-m", str(gguf), "--port", str(port), "-np", "1", "-c", "2048", "--jinja", *settings]
    with open(OUT / f"{gguf.stem}-{port}.log", "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=log, env=os.environ | {"LD_LIBRARY_PATH": LIBS})
    try:
        for _ in range(180):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except OSError:
                time.sleep(1)
        said, guessed = [], 0
        for row in rows:
            body = {"messages": row["prompt"], "temperature": 0, "max_tokens": 100} | SERVED["asks"]
            url, head = f"http://127.0.0.1:{port}/v1/chat/completions", {"content-type": "application/json"}
            with urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), head), timeout=600) as r:
                d = json.load(r)
            said.append(d["choices"][0]["message"]["content"])
            guessed += (d.get("timings") or {}).get("draft_n_accepted", 0)
        return said, guessed
    finally:
        p.terminate()
        p.wait()


rows = [json.loads(line) for line in open(TRAIN, encoding="utf-8")][:CHECKED]
plain = [x for x in SERVED["settings"] if x != "--backend-sampling"]  # that one is for a card
for port, (name, model) in enumerate(made.items(), 8100):
    file = OUT / f"{name}.gguf"
    with ThreadPoolExecutor(2) as pool:
        one = pool.submit(answers, file, port, plain)
        other = pool.submit(answers, file, port + 50, plain[: plain.index("--spec-type")])
    (guessing, guessed), (without, none) = one.result(), other.result()
    model["guessing"] = {"asked": len(rows), "same": sum(a == b for a, b in zip(guessing, without)), "words": guessed}
    print(name, model["guessing"], guessing[:3])
    if not guessed or none:
        raise SystemExit(f"{name}: the extra head does nothing")
    (OUT / f"{name}.json").write_text(json.dumps(model, indent=1))
print(f"{(time.time() - START) / 60:.1f} min")
