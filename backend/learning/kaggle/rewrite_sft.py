# %% [markdown]
# # The first student: DocuMind's follow-up rewriter
#
# Fine-tunes a small open model (LoRA) on what gpt-oss-20b wrote for the same prompts, then lets it answer the
# development questions. The same run is done twice, once on each card, to see how far two equal runs drift apart.
# The untrained model answers too: if it is already good enough, training was not needed.
#
# What counts as a pass was written down first, in `results/ledger.jsonl` of
# [cs-gitrp/distill](https://github.com/cs-gitrp/distill). The goldens are not touched here. All data is synthetic.

# %%
MODEL = "Qwen/Qwen3.5-2B"
EPOCHS = 2
BATCH = 16
RATE = 2e-4
RANK = 16
SEED = 0
WITHOUT_A_CARD = 4  # development questions a rehearsal answers; 0 for all of them, which the scoring job needs

# %%
import json, os, subprocess, sys, time
from pathlib import Path

START = time.time()
OUT, W = Path("/kaggle/working"), Path("/tmp/w")
W.mkdir(exist_ok=True)
GPUS = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("Tesla T4")
IN = next(p.parent for p in Path("/kaggle/input").rglob("train.jsonl"))
DATASET = json.loads((IN / "dataset.json").read_text())
print("GPUs:", GPUS, "|", IN, json.dumps(DATASET, indent=1))
if {s for part in DATASET["by_source"].values() for s in part} != {"synthetic"}:
    # a deletion can come in after a set was exported; asking the store again right before training isn't built yet
    raise SystemExit("this job trains on made-up conversations only")
if not GPUS:  # a rehearsal of the steps, not of the result
    MODEL, EPOCHS, BATCH = "Qwen/Qwen3.5-0.8B", 1, 2


def sh(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(f"$ {cmd[:150]}\n{r.stdout[-1500:]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    return r.returncode == 0


sh(f"{sys.executable} -m pip install -q uv trl==1.20.0 transformers==5.27.1 peft==0.22.0 accelerate==1.16.0")
# the quick kernels for this model's linear attention go in a folder of their own, so a run can be made without them
quick = GPUS and sh(
    f"{sys.executable} -m pip install -q --no-deps --target {W}/quick fla-core==0.6.2 triton==3.6.0 einops"
)

# %% file: /tmp/w/train.py
import json
import math
import sys
import time
from pathlib import Path

import torch
import transformers
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoConfig, AutoTokenizer
from trl import SFTConfig, SFTTrainer

a = json.loads(sys.argv[1])
out = Path(a["out"])
out.mkdir(parents=True, exist_ok=True)
gpu = torch.cuda.is_available()
if a["cards"] and not gpu:
    raise SystemExit("there is a card, and PyTorch can't use it")
arch = AutoConfig.from_pretrained(a["model"]).architectures[0]
tok = AutoTokenizer.from_pretrained(a["model"])
load = getattr(transformers, arch).from_pretrained
model = load(a["model"], dtype=torch.float16 if gpu else torch.float32).to("cuda" if gpu else "cpu")


def read(name):
    rows = [json.loads(line) for line in open(f"{a['data']}/{name}.jsonl", encoding="utf-8")]
    if name != "train":  # development rows whose teacher reply was no use have nothing to compare a loss with
        rows = [r for r in rows if "completion" in r]
    rows = rows[: a["rows"]] if a["rows"] else rows
    keep = [{"prompt": r["prompt"], "completion": r["completion"]} for r in rows]
    return Dataset.from_list([r | {"chat_template_kwargs": {"enable_thinking": False}} for r in keep])


train, dev = read("train"), read("dev")
names = "q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj"
tower = r".*language_model.*\." if "ConditionalGeneration" in arch else r".*\."
steps = a["steps"] or math.ceil(len(train) / a["batch"]) * a["epochs"]
config = SFTConfig(
    output_dir=str(out / "checkpoints"),
    max_steps=steps,
    per_device_train_batch_size=a["batch"],
    per_device_eval_batch_size=a["batch"],
    train_sampling_strategy="group_by_length",
    learning_rate=a["rate"],
    lr_scheduler_type="cosine",
    warmup_steps=max(1, steps // 20),
    max_length=1536,
    fp16=gpu,
    bf16=False,
    use_cpu=not gpu,
    logging_steps=5,
    eval_strategy="no" if a["steps"] else "steps",
    eval_steps=max(1, steps // 6),
    save_strategy="no",
    report_to="none",
    seed=a["seed"],
    data_seed=a["seed"],
    gradient_checkpointing=True,
)
lora = LoraConfig(
    r=a["rank"], lora_alpha=2 * a["rank"], target_modules=tower + f"({names})", task_type="CAUSAL_LM"
)  # fmt: skip
trainer = SFTTrainer(
    model=model, args=config, train_dataset=train, eval_dataset=dev, processing_class=tok, peft_config=lora
)
# what the model learns from has to look exactly like what it will be asked, and only the reply may be learnt
batch = trainer.data_collator([trainer.train_dataset[0]])
ids, labels = batch["input_ids"][0].tolist(), batch["labels"][0].tolist()
learnt = tok.decode([i for i, x in zip(ids, labels, strict=True) if x != -100])
asked = tok.apply_chat_template(train[0]["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
whole, reply = tok.decode(ids), train[0]["completion"][0]["content"]
print("ASKED", repr(asked[-300:]), "\nLEARNT", repr(learnt), flush=True)
if not whole.startswith(asked) or not learnt.startswith(reply) or len(learnt) > len(reply) + 40:
    raise SystemExit("the training text is not what the servers will send, or more than the reply is learnt")
longest = max(len(r["input_ids"]) for r in trainer.train_dataset)
if longest >= config.max_length:
    raise SystemExit(f"a row has {longest} tokens and would be cut, reply first")
t = time.time()
trainer.train()
seconds = time.time() - t
logs = trainer.state.log_history
report = {
    "settings": a,
    "architecture": arch,
    "rows": len(train),
    "longest_row": longest,
    "steps": steps,
    "seconds": round(seconds, 1),
    "seconds_per_step": round(seconds / steps, 2),
    "loss": [(h["step"], h["loss"]) for h in logs if "loss" in h],
    "dev_loss": [(h["step"], h["eval_loss"]) for h in logs if "eval_loss" in h],
    "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if gpu else None,
    "quick_kernels": "/tmp/w/quick" in sys.path,
    "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
}
report["finite"] = all(math.isfinite(x) for _, x in report["loss"] + report["dev_loss"])
(out / "train.json").write_text(json.dumps(report, indent=1))
if not a["steps"]:
    trainer.save_model(str(out / "adapter"))
    tok.save_pretrained(str(out / "adapter"))
print(json.dumps({k: v for k, v in report.items() if k != "loss"}, indent=1))

# %% file: /tmp/w/answer.py
"""Answers every question in a file, greedily, as DocuMind asks for it (temperature 0, up to 400 tokens)."""

import json
import sys
import time
from pathlib import Path

import torch
import transformers
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoConfig, AutoTokenizer

model_id, adapter, questions, to, most, merged = sys.argv[1:7]
gpu = torch.cuda.is_available()
arch = AutoConfig.from_pretrained(model_id).architectures[0]
tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
model = getattr(transformers, arch).from_pretrained(model_id, dtype=torch.float16 if gpu else torch.float32)
if adapter != "-":
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    if merged != "-":  # one plain model, for the servers that come after this
        model.save_pretrained(merged)
        have = {p.name for p in Path(merged).iterdir()}
        for p in Path(snapshot_download(model_id, local_files_only=True)).iterdir():
            # not the list of weight files: it names the original's, and the servers would look for those
            if p.name not in have and p.suffix in (".json", ".jinja", ".txt") and not p.name.endswith(".index.json"):
                (Path(merged) / p.name).write_bytes(p.read_bytes())
model = model.to("cuda" if gpu else "cpu").eval()
rows = [json.loads(line) for line in open(questions, encoding="utf-8")][: int(most) or None]
text = [
    tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    for r in rows
]  # fmt: skip
order = sorted(range(len(rows)), key=lambda i: len(text[i]))
t, answers = time.time(), {}
for i in range(0, len(order), 32):
    some = order[i : i + 32]
    x = tok([text[j] for j in some], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        # its own settings only stop at the end of a text, not at the end of a reply
        y = model.generate(
            **x, max_new_tokens=400, do_sample=False, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id
        )
    for j, said in zip(some, tok.batch_decode(y[:, x["input_ids"].shape[1] :], skip_special_tokens=True), strict=True):
        answers[j] = said
with open(to, "w", encoding="utf-8") as f:
    for j, r in enumerate(rows):
        row = {"request_id": r["request_id"], "run_id": r["run_id"], "text": answers[j]}
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(len(rows), "answers in", round(time.time() - t), "s; for example:", [answers[j] for j in order[:3]])

# %% [markdown]
# ## How fast is a step, with and without the quick kernels?


# %%
def start(card, script, *args, quick=False):
    path = os.pathsep.join(filter(None, [str(W / "quick") if quick else "", os.environ.get("PYTHONPATH", "")]))
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": str(card),
        "HF_HOME": "/tmp/hf",
        "TOKENIZERS_PARALLELISM": "false",
        "MPLBACKEND": "Agg",
        "TRL_EXPERIMENTAL_SILENCE": "1",
        "PYTHONPATH": path,
    }
    log = open(OUT / f"{script}-{card}.log", "a")
    return subprocess.Popen([sys.executable, f"{W}/{script}.py", *args], stdout=log, stderr=log, env=env)


def settings(name, **more):
    base = {"model": MODEL, "data": str(IN), "out": str(OUT / name), "epochs": EPOCHS, "batch": BATCH, "rate": RATE}
    return json.dumps(base | {"rank": RANK, "seed": SEED, "steps": 0, "rows": 0 if GPUS else 8, "cards": GPUS} | more)


from huggingface_hub import snapshot_download

snapshot_download(MODEL, cache_dir="/tmp/hf/hub")  # once, not twice at the same time
QUICK = False
if quick:
    tests = [start(i, "train", settings(f"speed-{i}", steps=8), quick=bool(i)) for i in range(2)]
    print("exit:", [p.wait() for p in tests])
    speed = [json.loads(f.read_text()) if (f := OUT / f"speed-{i}" / "train.json").exists() else None for i in (0, 1)]
    print("seconds for each step:", [s and s["seconds_per_step"] for s in speed], [s and s["finite"] for s in speed])
    QUICK = bool(speed[1] and speed[1]["finite"] and speed[1]["seconds_per_step"] < speed[0]["seconds_per_step"])
print("quick kernels:", QUICK, f"{(time.time() - START) / 60:.1f} min so far")

# %% [markdown]
# ## Train, the same run on each card

# %%
cards = range(max(GPUS, 1))
runs = [start(i, "train", settings(f"run-{i}"), quick=QUICK) for i in cards]
print("exit:", [p.wait() for p in runs], f"{(time.time() - START) / 60:.1f} min so far")
for i in cards:
    print((OUT / f"train-{i}.log").read_text()[-2500:])

# %% [markdown]
# ## Answer the development questions

# %%
few = "0" if GPUS else str(WITHOUT_A_CARD)
dev = str(IN / "dev.jsonl")
# the first card's run is the candidate, whatever the second shows; the names are the ones every later job uses
todo = [(("student", "second")[i], str(OUT / f"run-{i}" / "adapter")) for i in cards] + [("untrained", "-")]


def keep(name):
    return [str(OUT / "merged") if name == "student" else "-"]


while todo:
    now = [
        start(i, "answer", MODEL, todo[i][1], dev, f"{OUT}/dev-{todo[i][0]}.jsonl", few, *keep(todo[i][0]))
        for i in cards
        if i < len(todo)
    ]
    print([t[0] for t in todo[: len(now)]], "exit:", [p.wait() for p in now])
    todo = todo[len(now) :]
for i in cards:
    print((OUT / f"answer-{i}.log").read_text()[-1500:])

# %% [markdown]
# ## Which model is this?
# Its name is made from its weights. The evidence card, the server and the rollout all use that name, so a model nobody
# examined can't run under the card of another.

# %%
import hashlib


def name_of(folder):
    whole = hashlib.sha256()
    for p in sorted(Path(folder).glob("*.safetensors")):
        whole.update(p.name.encode())
        with open(p, "rb") as f:
            while part := f.read(1 << 22):
                whole.update(part)
    return whole.hexdigest()


weights = name_of(OUT / "merged")
model = {
    "name": f"rewrite-{weights[:12]}",
    "weights": f"sha256:{weights}",
    "trained_from": MODEL,
    "dataset": DATASET["id"],
    "dev_answers": "sha256:" + hashlib.sha256((OUT / "dev-student.jsonl").read_bytes()).hexdigest(),
    "settings": json.loads(settings("run-0")),
}
(OUT / "merged" / "distill.json").write_text(json.dumps(model, indent=1))
(OUT / "model.json").write_text(json.dumps(model, indent=1))
print(json.dumps(model, indent=1))
print(f"{(time.time() - START) / 60:.1f} min")
