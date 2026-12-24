# %% [markdown]
# # Spike A: which small model can Distill train on a free T4?
#
# Four candidates get the same job: 200 steps of LoRA fine-tuning in fp16 (the T4 has no bf16) on the same small public
# chat set, same seed, same settings. Then each adapter is served by vLLM.
#
# The rule for choosing was committed before this ran: `evals/bars/2026-12-24-phase0-spike-a.json` in
# [cs-gitrp/distill](https://github.com/cs-gitrp/distill). The GGUF half runs in a free CPU notebook (`spike_a_gguf`).
#
# Data: [everyday-conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k),
# Apache-2.0, 2,260 training chats and 119 held-out ones.

# %%
MODELS = ["Qwen/Qwen3.5-2B", "Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3.5-4B", "google/gemma-4-E2B-it"]
STEPS = 200
SERVE = True
TUTOR = True

# %%
import json, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

START = time.time()
OUT = Path("/kaggle/working")
TMP = Path("/tmp/spike")
TMP.mkdir(exist_ok=True)
smi = subprocess.run("nvidia-smi", shell=True, capture_output=True, text=True).stdout
print(smi or "no GPU")
GPUS = smi.count("Tesla T4")
cuda = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", smi)
CUDA = float(cuda[1]) if cuda else 0.0
print("GPUs:", GPUS, "| driver CUDA:", CUDA, "| disk:", shutil.disk_usage("/tmp"))

# %% [markdown]
# ## Install
# Training and serving get separate environments: vLLM pins its own torch and transformers. vLLM installs in the
# background while the models train.


# %%
def sh(cmd, log, **kw):
    with open(OUT / log, "w") as f:
        return subprocess.Popen(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, **kw)


t = time.time()
r = subprocess.run(
    f"{sys.executable} -m pip install -q uv trl==1.20.0 transformers==5.27.1 peft==0.22.0 "
    "accelerate==1.16.0 bitsandbytes==0.51.0",
    shell=True,
    capture_output=True,
    text=True,
)
print(r.returncode, r.stderr[-1500:], f"{time.time() - t:.0f} s")

VLLM = "0.35.0" if CUDA >= 13 else "0.32.0"
VARIANT = "cu130" if CUDA >= 13 else "cu129"
vllm_install = None
if SERVE:
    vllm_install = sh(
        f"uv venv -q -p {sys.executable} /tmp/vllm && uv pip install -q -p /tmp/vllm/bin/python vllm=={VLLM} "
        f"--extra-index-url https://wheels.vllm.ai/{VLLM}/{VARIANT} --torch-backend={VARIANT}",
        "vllm-install.log",
    )
print("vLLM", VLLM, VARIANT)

# %% [markdown]
# ## The training job
# One process per model and per card. It writes every step's loss, peak memory, speed and held-out loss.

# %% file: /tmp/spike/train_one.py
import json
import math
import sys
import time
import traceback
from pathlib import Path

import torch
import transformers
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoConfig, AutoTokenizer
from trl import SFTConfig, SFTTrainer

model_id, steps, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
res = {
    "model": model_id,
    "steps_asked": steps,
    "loads": False,
    "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
}
gpu = torch.cuda.is_available()
try:
    config = AutoConfig.from_pretrained(model_id)
    arch = config.architectures[0]
    tok = AutoTokenizer.from_pretrained(model_id)
    t = time.time()
    # the checkpoint's own class keeps parameter names as vLLM and llama.cpp expect them
    model = (
        getattr(transformers, arch)
        .from_pretrained(model_id, dtype=torch.float16 if gpu else torch.float32, attn_implementation="sdpa")
        .to("cuda" if gpu else "cpu")
    )
    res |= {
        "architecture": arch,
        "loads": True,
        "load_s": round(time.time() - t, 1),
        "weights_gb": round(sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9, 2),
    }

    def rows(split, n):
        ds = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split=split).select(range(n))

        def split_last(r):
            row = {"prompt": r["messages"][:-1], "completion": r["messages"][-1:]}
            if "enable_thinking" in (tok.chat_template or ""):
                row["chat_template_kwargs"] = {"enable_thinking": False}
            return row

        ds = ds.filter(lambda r: r["messages"][-1]["role"] == "assistant")
        return ds.map(split_last, remove_columns=ds.column_names)

    train, held = rows("train_sft", 1600 if gpu else 16), rows("test_sft", 100 if gpu else 4)
    names = "q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj"
    tower = r".*language_model.*\." if "ConditionalGeneration" in arch else r".*\."
    cfg = SFTConfig(
        output_dir=str(out / "ckpt"),
        max_steps=steps,
        per_device_train_batch_size=4 if gpu else 1,
        per_device_eval_batch_size=4 if gpu else 1,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        max_length=768,
        fp16=gpu,
        bf16=False,
        use_cpu=not gpu,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=0,
        data_seed=0,
        gradient_checkpointing=True,
        dataset_num_proc=None,
    )
    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=train,
        eval_dataset=held,
        processing_class=tok,
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules=tower + f"({names})", task_type="CAUSAL_LM"),
    )
    res["lora_layers"] = sum("lora_A" in n for n, _ in trainer.model.named_parameters())
    before = trainer.evaluate()["eval_loss"]
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    t = time.time()
    trainer.train()
    res["train_s"] = round(time.time() - t, 1)
    if gpu:
        res["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        res["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
    hist = [h for h in trainer.state.log_history if "loss" in h]
    losses = [h["loss"] for h in hist]
    after = trainer.evaluate()["eval_loss"]
    tokens = max((h.get("num_tokens", 0) for h in hist), default=0)
    k = min(20, max(1, len(losses) // 2))
    res |= {
        "steps_done": trainer.state.global_step,
        "losses": losses,
        "finite": all(math.isfinite(x) for x in losses) and math.isfinite(after),
        "first20": sum(losses[:k]) / k,
        "last20": sum(losses[-k:]) / k,
        "held_out_loss_before": before,
        "held_out_loss_after": after,
        "tokens": tokens,
        "tokens_per_s": round(tokens / res["train_s"], 1),
        "grad_nonfinite_steps": sum(not math.isfinite(h.get("grad_norm") or 0) for h in hist),
    }
    trainer.save_model(str(out / "adapter"))
    tok.save_pretrained(str(out / "adapter"))
except Exception:
    res["error"] = traceback.format_exc()[-3000:]
(out / "train.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "losses"}, indent=1))


# %%
def slug(m):
    return m.split("/")[-1]


def on_gpu(i):
    return {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(i),
        "TOKENIZERS_PARALLELISM": "false",
        "MPLBACKEND": "Agg",
        "HF_HOME": "/tmp/hf",
        "TRL_EXPERIMENTAL_SILENCE": "1",
    }


def lane(i, models):
    for m in models:
        p = sh(
            f"{sys.executable} {TMP}/train_one.py {m} {STEPS} {OUT}/{slug(m)}", f"train-{slug(m)}.log", env=on_gpu(i)
        )
        p.wait()
        f = OUT / slug(m) / "train.json"
        d = (
            json.loads(f.read_text())
            if f.exists()
            else {"error": "crashed: " + (OUT / f"train-{slug(m)}.log").read_text()[-1500:]}
        )
        print(slug(m), json.dumps({k: v for k, v in d.items() if k != "losses"}, indent=1), flush=True)


LANES = max(GPUS, 1)
t = time.time()
with ThreadPoolExecutor(LANES) as pool:
    list(pool.map(lambda i: lane(i, MODELS[i::LANES]), range(LANES)))
print(f"training took {(time.time() - t) / 60:.1f} min")

# %% [markdown]
# ## Loss curves

# %%
import matplotlib.pyplot as plt

done = {
    slug(m): json.loads((OUT / slug(m) / "train.json").read_text())
    for m in MODELS
    if (OUT / slug(m) / "train.json").exists()
}
fig, ax = plt.subplots(figsize=(9, 4))
for name, d in done.items():
    if d.get("losses"):
        ax.plot(d["losses"], label=name, lw=1)
ax.set(xlabel="step", ylabel="training loss", title="200 steps of LoRA in fp16 on a T4")
ax.legend()
plt.show()

# %% [markdown]
# ## Does the adapter serve in vLLM?
# The same 8 held-out prompts, greedy, through the base model and through the adapter. "Serves" means both answer and
# the adapter changes at least one answer (otherwise it was silently ignored).

# %% file: /tmp/spike/serve_one.py
import json
import sys
import time
import traceback
from pathlib import Path

if __name__ == "__main__":
    from datasets import load_dataset
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    model_id, out = sys.argv[1], Path(sys.argv[2])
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
            gpu_memory_utilization=0.9,
            max_num_seqs=32,
            **extra,
        )
        res["start_s"] = round(time.time() - t, 1)
        ds = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="test_sft")
        chats = [r["messages"][:-1] for r in ds if r["messages"][-1]["role"] == "assistant"][:64]
        sp = SamplingParams(temperature=0, max_tokens=64)
        kw = {} if "2507" in model_id else {"chat_template_kwargs": {"enable_thinking": False}}
        lora = LoRARequest("spike", 1, str(out / "adapter"))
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
    (out / "serve.json").write_text(json.dumps(res, indent=1))


# %%
def serve_lane(i, models):
    for m in models:
        if not (OUT / slug(m) / "adapter").exists():
            continue
        log = f"serve-{slug(m)}.log"
        try:
            sh(f"/tmp/vllm/bin/python {TMP}/serve_one.py {m} {OUT}/{slug(m)}", log, env=on_gpu(i)).wait(timeout=900)
        except subprocess.TimeoutExpired:
            print(m, "serving timed out after 15 min")
        f = OUT / slug(m) / "serve.json"
        print(slug(m), f.read_text()[:2500] if f.exists() else (OUT / log).read_text()[-2500:], flush=True)


if SERVE and GPUS:
    print("vLLM install:", vllm_install.wait(), (OUT / "vllm-install.log").read_text()[-800:])
    t = time.time()
    with ThreadPoolExecutor(LANES) as pool:
        list(pool.map(lambda i: serve_lane(i, MODELS[i::LANES]), range(LANES)))
    print(f"serving took {(time.time() - t) / 60:.1f} min")

# %% [markdown]
# ## Spike B: can a 9B tutor and a 2B student share the two cards?
# On-policy distillation needs the tutor's probability for every token the student wrote. The tutor sits on card 0 in
# 4-bit, the student on card 1 in fp16.

# %% file: /tmp/spike/tutor.py
import json
import time
import traceback
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, BitsAndBytesConfig

res = {}
try:
    cls = transformers.Qwen3_5ForConditionalGeneration
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
    ttok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")
    res["same_vocabulary"] = tok.get_vocab() == ttok.get_vocab()
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    tutor = cls.from_pretrained("Qwen/Qwen3.5-9B", quantization_config=q, device_map={"": 0}, dtype=torch.float16)
    student = cls.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.float16).to("cuda:1")
    tok.padding_side = "left"
    asks = [
        "Rewrite as a stand-alone question: 'and in winter?' after 'What is the weather like in Pune in summer?'",
        "Name three uses of copper.",
        "Explain rain to a child in two sentences.",
        "What is 17 times 6?",
    ]
    text = [
        tok.apply_chat_template(
            [{"role": "user", "content": a}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for a in asks
    ]
    batch = tok(text, return_tensors="pt", padding=True).to("cuda:1")
    t = time.time()
    seq = student.generate(**batch, max_new_tokens=96, do_sample=True, temperature=1.0)
    new = seq[:, batch["input_ids"].shape[1] :]
    res["student_tokens_per_s"] = round(new.numel() / (time.time() - t), 1)
    mask = torch.cat([batch["attention_mask"], (new != tok.pad_token_id).long()], 1)

    def logp(model, dev):
        with torch.no_grad():
            lg = (
                model(input_ids=seq.to(dev), attention_mask=mask.to(dev))
                .logits[:, batch["input_ids"].shape[1] - 1 : -1]
                .float()
            )
        return lg.log_softmax(-1).gather(-1, new.to(dev)[..., None])[..., 0].cpu()

    t = time.time()
    a, b = logp(tutor, "cuda:0"), logp(student, "cuda:1")
    keep = mask[:, -new.shape[1] :].bool().cpu()
    res |= {
        "score_s": round(time.time() - t, 2),
        "scored_tokens": int(keep.sum()),
        "finite": bool(torch.isfinite(a[keep]).all() and torch.isfinite(b[keep]).all()),
        "mean_reverse_kl_estimate": round((b - a)[keep].mean().item(), 4),
        "tutor_peak_gb": round(torch.cuda.max_memory_allocated(0) / 1e9, 2),
        "student_peak_gb": round(torch.cuda.max_memory_allocated(1) / 1e9, 2),
        "sample": tok.decode(new[0], skip_special_tokens=True),
    }
except Exception:
    res["error"] = traceback.format_exc()[-3000:]
Path("/kaggle/working/tutor.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))

# %%
if TUTOR and GPUS == 2:
    r = subprocess.run(
        [sys.executable, f"{TMP}/tutor.py"],
        capture_output=True,
        text=True,
        timeout=1500,
        env={**on_gpu(0), "CUDA_VISIBLE_DEVICES": "0,1"},
    )
    print(r.stdout[-3000:] or r.stderr[-3000:])

# %% [markdown]
# ## Summary

# %%
summary = {
    "gpus": GPUS,
    "driver_cuda": CUDA,
    "vllm": VLLM,
    "minutes": round((time.time() - START) / 60, 1),
    "models": {},
}
for m in MODELS:
    d = OUT / slug(m)
    summary["models"][m] = {
        k: json.loads((d / f"{k}.json").read_text()) for k in ("train", "serve") if (d / f"{k}.json").exists()
    }
if (OUT / "tutor.json").exists():
    summary["tutor"] = json.loads((OUT / "tutor.json").read_text())
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
for m, d in summary["models"].items():
    tr, se = d.get("train", {}), d.get("serve", {})
    print(
        f"{slug(m):24} finite={tr.get('finite')} loss {tr.get('first20', 0):.3f} -> {tr.get('last20', 0):.3f} "
        f"peak={tr.get('peak_gb')} GB  {tr.get('tokens_per_s')} tok/s  vLLM LoRA={se.get('serves')}"
    )
print("minutes:", summary["minutes"])
