# %% [markdown]
# # Spike A, serving: does each trained adapter work in vLLM on a T4?
#
# Takes the adapters trained by `spike_a` and asks the same held-out prompts of the base model and of the adapter,
# greedy. "Serves" means both answer and the adapter changes at least one answer (otherwise it was silently ignored).
# The rule was committed before this ran: `evals/bars/2026-12-24-phase0-spike-a.json` in
# [cs-gitrp/distill](https://github.com/cs-gitrp/distill).
#
# Without a GPU this notebook only installs vLLM and imports it, to check the setup for free.

# %%
MODELS = ["Qwen/Qwen3.5-2B", "Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3.5-4B", "google/gemma-4-E2B-it"]
VLLM = "0.34.0"

# %%
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

START = time.time()
OUT = Path("/kaggle/working")
TMP = Path("/tmp/serve")
TMP.mkdir(exist_ok=True)
smi = subprocess.run("nvidia-smi", shell=True, capture_output=True, text=True).stdout
GPUS = smi.count("Tesla T4")
print(smi or "no GPU")
# Kaggle's own packages must not leak into vLLM's environment
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"HF_HOME": "/tmp/hf"}

# %% [markdown]
# ## Install
# vLLM 0.34.0 is the newest release whose own requirements exist for CUDA 13.0, which is what the T4 driver has. 0.35.0
# asks for torchaudio and torchvision builds published for CUDA 13.2 only.

# %%
PY = "/tmp/vllm/bin/python"
t = time.time()
for cmd in (
    f"{sys.executable} -m pip install -q uv",
    f"uv venv -q -p {sys.executable} /tmp/vllm",
    f"uv pip install -q -p {PY} vllm=={VLLM} datasets "
    f"--extra-index-url https://wheels.vllm.ai/{VLLM}/cu130 --torch-backend=cu130",
    f"{PY} -c 'import vllm, torch, torchaudio, transformers, datasets; from vllm import LLM; "
    f"from vllm.lora.request import LoRARequest; "
    f"print(vllm.__version__, torch.__version__, torchaudio.__version__, transformers.__version__)'",
):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=ENV)
    print(f"exit {r.returncode}, {time.time() - t:.0f} s", (r.stdout + r.stderr)[-1500:])
    if r.returncode:
        raise SystemExit("the setup failed, so nothing was measured")

# %% [markdown]
# ## Driver library
# Qwen3.5 needs a kernel that vLLM compiles at start-up and links with `-lcuda`. Kaggle has the driver only as
# `libcuda.so.1`, a name the linker does not look for, so we give it the plain name.

# %%
if GPUS:
    found = subprocess.run(
        "ldconfig -p | awk '/libcuda.so.1 /{print $NF}'; "
        "find / -name 'libcuda.so.1' -not -path '/proc/*' 2>/dev/null",
        shell=True, capture_output=True, text=True,
    ).stdout.split()  # fmt: skip
    print("driver library:", found)
    lib = Path("/tmp/lib")
    lib.mkdir(exist_ok=True)
    (lib / "libcuda.so").unlink(missing_ok=True)
    (lib / "libcuda.so").symlink_to(found[0])
    ENV["LIBRARY_PATH"] = f"{lib}:{ENV.get('LIBRARY_PATH', '')}".rstrip(":")
    link = "echo 'int cuInit(unsigned); int main(){return cuInit(0);}' | c++ -x c - -lcuda -o /tmp/lib/t && /tmp/lib/t"
    r = subprocess.run(link, shell=True, capture_output=True, text=True, env=ENV)
    print("links and starts:", r.returncode == 0, r.stderr[-500:])
    if r.returncode:
        raise SystemExit("the driver library does not link, so nothing was measured")

# %% file: /tmp/serve/serve_one.py
import json
import sys
import time
import traceback
from pathlib import Path

if __name__ == "__main__":
    from datasets import load_dataset
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    model_id, adapter, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    res = {"model": model_id}
    try:
        t = time.time()
        extra = (
            {}
            if "2507" in model_id
            else {"limit_mm_per_prompt": {"image": 0, "video": 0} | ({"audio": 0} if "gemma" in model_id else {})}
        )
        llm = LLM(
            model_id,
            dtype="float16",
            enable_lora=True,
            max_lora_rank=16,
            max_model_len=2048,
            max_num_seqs=8,
            max_num_batched_tokens=2048,
            **extra,
        )
        res["start_s"] = round(time.time() - t, 1)
        ds = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="test_sft")
        chats = [r["messages"][:-1] for r in ds if r["messages"][-1]["role"] == "assistant"][:64]
        sp = SamplingParams(temperature=0, max_tokens=64)
        kw = {} if "2507" in model_id else {"chat_template_kwargs": {"enable_thinking": False}}
        lora = LoRARequest("spike", 1, adapter)
        for name, req in (("base", None), ("adapter", lora)):
            llm.chat(chats[:2], sp, lora_request=req, use_tqdm=False, **kw)
            t = time.time()
            got = llm.chat(chats, sp, lora_request=req, use_tqdm=False, **kw)
            s = time.time() - t
            res[name] = {
                "answers": [g.outputs[0].text for g in got[:8]],
                "out_tokens_per_s": round(sum(len(g.outputs[0].token_ids) for g in got) / s, 1),
            }
        res["changed"] = sum(a != b for a, b in zip(res["base"]["answers"], res["adapter"]["answers"]))
        res["serves"] = all(res["adapter"]["answers"]) and res["changed"] > 0
    except Exception:
        res |= {"serves": False, "error": traceback.format_exc()[-3000:]}
    out.write_text(json.dumps(res, indent=1))


# %%
adapters = {p.parent.name: p for p in Path("/kaggle/input").rglob("adapter") if (p / "adapter_config.json").exists()}
print("adapters found:", {k: str(v) for k, v in adapters.items()})


def lane(i, models):
    for m in models:
        slug = m.split("/")[-1]
        out, log = OUT / f"serve-{slug}.json", OUT / f"serve-{slug}.log"
        with open(log, "w") as f:
            try:
                subprocess.run(
                    [PY, f"{TMP}/serve_one.py", m, str(adapters[slug]), str(out)],
                    stdout=f, stderr=subprocess.STDOUT, timeout=900, env=ENV | {"CUDA_VISIBLE_DEVICES": str(i)},
                )  # fmt: skip
            except subprocess.TimeoutExpired:
                print(m, "timed out after 15 min")
        print(slug, out.read_text()[:2500] if out.exists() else log.read_text()[-2500:], flush=True)


if GPUS:
    with ThreadPoolExecutor(GPUS) as pool:
        list(pool.map(lambda i: lane(i, MODELS[i::GPUS]), range(GPUS)))
print(f"minutes: {(time.time() - START) / 60:.1f}")
