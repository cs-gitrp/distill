# %% [markdown]
# # Spike A, second half: do the trained models run on a plain CPU?
#
# Takes the adapters trained by `spike_a`, merges each into its base model, converts it to GGUF, shrinks it to 4 bits
# (Q4_K_M) and serves it with llama.cpp on this notebook's CPU. No GPU is used.
#
# "Passes" means the file loads and all 8 held-out prompts get an answer. Speed is reported with no bar. The rule was
# committed before either half ran: `evals/bars/2026-12-24-phase0-spike-a.json` in
# [cs-gitrp/distill](https://github.com/cs-gitrp/distill).

# %%
MODELS = ["Qwen/Qwen3.5-2B", "Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3.5-4B", "google/gemma-4-E2B-it"]
LLAMA = "b13683"

# %%
import json, os, shutil, subprocess, sys, time, urllib.request
from pathlib import Path

OUT = Path("/kaggle/working")
TMP = Path("/tmp/gguf")
TMP.mkdir(exist_ok=True)
BIN = TMP / "bin"
os.environ["HF_HOME"] = "/tmp/hf"


def run(cmd, tail=1500):
    t = time.time()
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(f"$ {cmd[:150]}\n  exit {r.returncode}, {time.time() - t:.0f} s")
    if r.returncode:
        print((r.stdout + r.stderr)[-tail:])
    return r


print(subprocess.run("lscpu | head -20; free -g; df -h /tmp", shell=True, capture_output=True, text=True).stdout)
run(f"{sys.executable} -m pip install -q transformers==5.27.1 peft==0.22.0 accelerate==1.16.0 sentencepiece")
base = "https://github.com/ggml-org/llama.cpp"
run(f"git clone -q --depth 1 --branch {LLAMA} {base} {TMP}/llama.cpp")
run(f"{sys.executable} -m pip install -q --no-deps {TMP}/llama.cpp/gguf-py")
run(
    f"mkdir -p {BIN} && curl -sL {base}/releases/download/{LLAMA}/llama-{LLAMA}-bin-ubuntu-x64.tar.gz "
    f"| tar xz -C {BIN} --strip-components=1 && ls {BIN} | head -50"
)
os.environ["LD_LIBRARY_PATH"] = str(BIN)

# %% [markdown]
# ## Merge the adapter into the base model

# %% file: /tmp/gguf/merge.py
import json
import sys

import torch
import transformers
from peft import PeftModel
from transformers import AutoConfig, AutoTokenizer

model_id, adapter, out = sys.argv[1:4]
arch = AutoConfig.from_pretrained(model_id).architectures[0]
model = getattr(transformers, arch).from_pretrained(model_id, dtype=torch.float16)
model = PeftModel.from_pretrained(model, adapter)
name, weight = next((n, p) for n, p in model.named_parameters() if "lora_B" in n)
print(json.dumps({"lora_b_abs_mean": weight.abs().mean().item(), "layer": name}))
model.merge_and_unload().save_pretrained(out)
AutoTokenizer.from_pretrained(model_id).save_pretrained(out)

# %% [markdown]
# ## Convert, shrink, serve, measure


# %%
def ask(port, chat, thinking_switch):
    body = {"messages": chat, "temperature": 0, "max_tokens": 64}
    if thinking_switch:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    return json.load(urllib.request.urlopen(req, timeout=600))


def one(model_id, adapter, chats):
    slug = model_id.split("/")[-1]
    res = {"model": model_id, "passes": False}
    merged, f16, q4 = TMP / slug, TMP / f"{slug}-f16.gguf", TMP / f"{slug}-q4.gguf"
    steps = [
        ("merge", f"{sys.executable} {TMP}/merge.py {model_id} {adapter} {merged}"),
        ("convert", f"{sys.executable} {TMP}/llama.cpp/convert_hf_to_gguf.py {merged} --outtype f16 --outfile {f16}"),
        ("quantize", f"{BIN}/llama-quantize {f16} {q4} Q4_K_M"),
    ]
    for name, cmd in steps:
        r = run(cmd)
        if name == "merge" and not r.returncode:
            res["merge"] = json.loads(next(x for x in r.stdout.splitlines() if x.startswith("{")))
        if r.returncode:
            return res | {"failed_at": name, "error": (r.stdout + r.stderr)[-2500:]}
    res["q4_gb"] = round(q4.stat().st_size / 1e9, 2)
    r = run(f"{BIN}/llama-bench -m {q4} -p 512 -n 64 -r 3 -t {os.cpu_count()} -o json")
    if not r.returncode:
        for b in json.loads(r.stdout):
            res["prompt_tokens_per_s" if b["n_prompt"] else "answer_tokens_per_s"] = round(b["avg_ts"], 1)
    log = open(OUT / f"server-{slug}.log", "w")
    server = subprocess.Popen(
        f"exec {BIN}/llama-server -m {q4} --port 8099 -c 4096 -np 1 --jinja", shell=True, stdout=log, stderr=log
    )
    try:
        for _ in range(180):
            try:
                urllib.request.urlopen("http://127.0.0.1:8099/health", timeout=2)
                break
            except OSError:
                time.sleep(1)
        got = [ask(8099, c, "2507" not in model_id)["choices"][0]["message"]["content"] for c in chats]
        res |= {"answers": got, "passes": all(got) and len(got) == len(chats)}
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
    finally:
        server.kill()
        server.wait()
        for p in (merged, f16, q4):
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
        shutil.rmtree("/tmp/hf/hub", ignore_errors=True)  # one base model at a time, or the disk fills up
    return res


from datasets import load_dataset

held = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="test_sft")
chats = [r["messages"][:-1] for r in held if r["messages"][-1]["role"] == "assistant"][:8]
adapters = {p.parent.name: p for p in Path("/kaggle/input").rglob("adapter") if (p / "adapter_config.json").exists()}
print("adapters found:", {k: str(v) for k, v in adapters.items()})
results = {}
for m in MODELS:
    slug = m.split("/")[-1]
    results[m] = one(m, adapters[slug], chats) if slug in adapters else {"passes": False, "error": "no adapter"}
    print(json.dumps(results[m], indent=1, ensure_ascii=False)[:3000], flush=True)
    (OUT / "gguf.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))

# %%
for m, d in results.items():
    print(
        f"{m:32} passes={d['passes']}  {d.get('q4_gb')} GB  reads {d.get('prompt_tokens_per_s')} tok/s, "
        f"writes {d.get('answer_tokens_per_s')} tok/s  {d.get('failed_at', '')}"
    )
