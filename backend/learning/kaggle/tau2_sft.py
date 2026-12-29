# %% [markdown]
# # Small models learn to serve tau2's telecom customers
#
# Fine-tunes two small open models (LoRA), one on each T4, on conversations in which gpt-oss-20b solved the customer's
# trouble. A whole conversation is one lesson: the model reads all of it and learns only the turns the agent wrote
# ([ADR-0028](https://github.com/cs-gitrp/distill/blob/main/adr/0028-a-public-agent-exam-on-tau2-telecom.md)). Then
# each is packed into one file for llama.cpp, and so is its untrained model, to compare with.
#
# A lesson has around ten thousand tokens, ten times more than the first student's. So the loss is worked out for the
# learnt words alone, a piece at a time, and `FIT` first tries only the longest lessons: do they fit on a card, and how
# long will all of it take?
#
# Which models and how they learn is read from the plan in `results/ledger.jsonl` of
# [cs-gitrp/distill](https://github.com/cs-gitrp/distill): without an open plan for these lessons nothing is trained.
# `FIT` and `REHEARSAL` take the settings of a plan that wasn't announced yet, and what they leave can't sit the exam.
#
# The exam isn't touched here, and no exam task is among the lessons: `tools/tau2_lessons.py` looked. All customers are
# invented.

# %%
DISTILL = "main"
FIT = False  # True: two steps with lessons as long as they may be, shorter if those don't fit, and nothing is kept
REHEARSAL = False  # without a card: the smallest model, two short lessons, two steps
LLAMA = "b13683"
PACKED = "q8_0"

# %%
import hashlib, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

START = time.time()
OUT, W, IN = Path("/kaggle/working"), Path("/tmp/w"), Path("/kaggle/input")
W.mkdir(exist_ok=True)
GPUS = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("Tesla T4")
if REHEARSAL == bool(GPUS) or GPUS == 1:
    raise SystemExit("this needs both cards, or REHEARSAL and none")
(LESSONS,) = IN.rglob("lessons.jsonl")
DATASET = json.loads((LESSONS.parent / "dataset.json").read_text())
print("GPUs:", GPUS, "|", json.dumps({k: DATASET[k] for k in ("id", "lessons", "turns", "tasks_with_a_lesson")}))
if {s for part in DATASET["by_source"].values() for s in part} != {"synthetic"}:
    raise SystemExit("this job trains on invented customers only")
if DATASET["played"]["who"] != "teacher" and not (REHEARSAL or FIT):
    raise SystemExit("these lessons are a rehearsal's")


def run(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(f"$ {cmd[:150]}\n{r.stdout[-800:]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode:
        raise SystemExit("stopped")
    return r.stdout


run(f"git clone -q https://github.com/cs-gitrp/distill {W}/distill && cd {W}/distill && git checkout -q {DISTILL}")
SRC = [f"{W}/distill/backend/{d}" for d in ("tools", "envs/src", "learning/src", "core/src", "evals/src")]
sys.path[:0] = SRC
from tau2_exam import STUDENTS, TRAINING, Closed, open_plan, read

if not (FIT or REHEARSAL):
    try:
        plan = open_plan(read(W / "distill" / "results" / "ledger.jsonl"))
    except Closed as e:
        raise SystemExit(f"nothing is trained: {e}") from None
    if plan.body["dataset"] != DATASET["id"]:
        raise SystemExit("nothing is trained: these aren't the announced lessons")
    print("plan: entry", plan.seq, "of", plan.at)
    STUDENTS, TRAINING = plan.body["students"], plan.body["training_settings"]
if not GPUS:
    STUDENTS = [{"name": "small", "model": "Qwen/Qwen3.5-0.8B", "revision": "2fc06364715b967f1860aea9cf38778875588b17"}]
print(json.dumps(STUDENTS), json.dumps(TRAINING))
run(f"{sys.executable} -m pip install -q transformers==5.27.1 peft==0.22.0 accelerate==1.16.0 sentencepiece")
if GPUS:  # the quick kernels for these models' linear attention; without them a long lesson takes minutes
    run(f"{sys.executable} -m pip install -q --no-deps --target {W}/quick fla-core==0.6.2 triton==3.6.0 einops")

# %% file: /tmp/w/train.py
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from distill_envs.whole import NOTHING, append_only, labelled
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoTokenizer
from transformers.integrations import sdpa_attention

a = json.loads(sys.argv[1])
out = Path(a["out"])
out.mkdir(parents=True, exist_ok=True)
gpu = torch.cuda.is_available()
if a["cards"] and not gpu:
    raise SystemExit("there is a card, and PyTorch can't use it")
at = "cuda" if gpu else "cpu"
print("torch", torch.__version__, "transformers", transformers.__version__, flush=True)
if gpu:
    # The slow kind of attention writes out the whole square, 8 GB for a long lesson. It is chosen in silence when keys
    # are shared by several heads and the card is a T4. So each head gets its own copy, and the slow kind is forbidden.
    if not hasattr(sdpa_attention, "use_gqa_in_sdpa"):
        raise SystemExit("transformers decides about shared keys elsewhere now")
    sdpa_attention.use_gqa_in_sdpa = lambda *_, **__: False
    torch.backends.cuda.enable_math_sdp(False)
tok = AutoTokenizer.from_pretrained(a["model"])
template = append_only(tok.chat_template)
(out / "chat_template.jinja").write_text(template, encoding="utf-8")


def render(messages, tools, ask):
    return tok.apply_chat_template(
        messages, tools=tools, chat_template=template, tokenize=False, add_generation_prompt=ask, enable_thinking=False
    )


def encode(text):
    e = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    return e["input_ids"], e["offset_mapping"]


rows = [json.loads(line) for line in open(a["lessons"], encoding="utf-8")]
if a["short"]:  # a rehearsal reads no long policy
    rows = [r | {"messages": [r["messages"][0] | {"content": "Help."}, *r["messages"][1:]]} for r in rows]
    rows = sorted(rows, key=lambda r: len(json.dumps(r["messages"])))[: a["short"]]
lessons = [labelled(r, render, encode) for r in rows]
lengths = sorted(len(ids) for ids, _ in lessons)
lessons = [x for x in lessons if len(x[0]) <= a["longest"]]
if a["steps"]:  # only a trial: the hardest ones, and on a card each is made as long as a lesson may be
    lessons = sorted(lessons, key=lambda x: -len(x[0]))[: a["steps"] * a["batch"]]
    if a["cards"]:
        lessons = [
            tuple((side * (a["longest"] // len(ids) + 1))[: a["longest"]] for side in (ids, y)) for ids, y in lessons
        ]
ids, labels = lessons[0]
print("LEARNT", repr(tok.decode([y for y in labels if y != NOTHING])[:600]), flush=True)
middle = lengths[len(lengths) // 2]
print(len(lessons), "of", len(rows), "lessons; tokens: middle", middle, "longest", lengths[-1], flush=True)

arch = AutoConfig.from_pretrained(a["model"]).architectures[0]
load = getattr(transformers, arch).from_pretrained
model = load(a["model"], dtype=torch.float16 if gpu else torch.float32).to(at)
names = "q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj"
tower = r".*language_model.*\." if "ConditionalGeneration" in arch else r".*\."
lora = LoraConfig(r=a["rank"], lora_alpha=2 * a["rank"], target_modules=tower + f"({names})", task_type="CAUSAL_LM")
torch.manual_seed(a["seed"])
model.config.use_cache = False
model.enable_input_require_grads()
model.gradient_checkpointing_enable({"use_reentrant": False})
model = get_peft_model(model, lora)
learnt = [p for p in model.parameters() if p.requires_grad]
for p in learnt:
    p.data = p.data.float()  # half precision is too coarse for the small steps of training
whole = model.base_model.model
model.train()
PIECE = 256


def piece_loss(hidden, y):
    return F.cross_entropy(whole.lm_head(hidden).float(), y, reduction="sum")


def lesson_loss(ids, labels):
    """The sum over the learnt tokens. Only for these are all the words of the language weighed: for every token of a
    lesson that alone would take ten gigabytes."""
    x, y = torch.tensor([ids], device=at), torch.tensor(labels, device=at)
    places = (y[1:] != NOTHING).nonzero()[:, 0]
    hidden = whole.model(input_ids=x, use_cache=False).last_hidden_state[0, places]
    y = y[places + 1]
    parts = [
        checkpoint(piece_loss, hidden[i : i + PIECE], y[i : i + PIECE], use_reentrant=False)
        for i in range(0, len(y), PIECE)
    ]
    return torch.stack(parts).sum()


if a["short"]:  # a rehearsal has the room to work it out the plain way too
    ids, labels = lessons[0]
    with torch.no_grad():
        logits = whole(input_ids=torch.tensor([ids], device=at), use_cache=False).logits[0, :-1]
        plain = F.cross_entropy(logits, torch.tensor(labels[1:], device=at), reduction="sum", ignore_index=NOTHING)
        ours = lesson_loss(ids, labels)
    print("the loss by pieces", round(ours.item(), 3), "and the plain way", round(plain.item(), 3), flush=True)
    if abs(ours - plain) > 1e-3 * abs(plain):
        raise SystemExit("the loss is worked out wrongly")

order = random.Random(a["seed"])
epochs = 1 if a["steps"] else a["epochs"]
batches = []
for _ in range(epochs):
    some = lessons[:]
    if not a["steps"]:
        order.shuffle(some)
    batches += [some[i : i + a["batch"]] for i in range(0, len(some), a["batch"])]
warm = max(1, len(batches) // 20)


def rate(step):
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, len(batches) - warm)))


best = torch.optim.AdamW(learnt, lr=a["rate"], weight_decay=0.0)
plan = torch.optim.lr_scheduler.LambdaLR(best, rate)
scaler = torch.amp.GradScaler("cuda", enabled=gpu)
t, losses, seen, skipped = time.time(), [], 0, 0
for step, batch in enumerate(batches):
    words = sum(y != NOTHING for _, labels in batch for y in labels)
    total = 0.0
    for ids, labels in batch:
        with torch.autocast(at, dtype=torch.float16, enabled=gpu):
            loss = lesson_loss(ids, labels) / words
        scaler.scale(loss).backward()
        total += loss.item()
        seen += len(ids)
    scaler.unscale_(best)
    torch.nn.utils.clip_grad_norm_(learnt, 1.0)
    before = scaler.get_scale()
    scaler.step(best)
    scaler.update()
    skipped += scaler.get_scale() < before
    plan.step()
    best.zero_grad(set_to_none=True)
    losses.append(round(total, 4))
    if step % 5 == 0 or a["steps"]:
        spent = time.time() - t
        peak = round(torch.cuda.max_memory_allocated() / 1e9, 2) if gpu else None
        print(
            f"step {step + 1} of {len(batches)}: loss {total:.4f}, {seen / spent:.0f} tokens/s, {peak} GB", flush=True
        )
report = {
    "settings": a, "architecture": arch, "lessons": len(lessons), "left_out_too_long": len(rows) - len(lessons),
    "tokens": {"middle": middle, "longest": lengths[-1], "all": sum(len(x) for x, _ in lessons)},
    "steps": len(batches), "seconds": round(time.time() - t, 1), "tokens_per_s": round(seen / (time.time() - t), 1),
    "loss": losses, "steps_skipped": skipped, "finite": all(map(math.isfinite, losses)),
    "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if gpu else None,
    "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
}  # fmt: skip
(out / "train.json").write_text(json.dumps(report, indent=1))
print(json.dumps({k: v for k, v in report.items() if k != "loss"}, indent=1))
if not report["finite"]:
    raise SystemExit("the loss is not a number any more: this model isn't kept")
if a["keep"]:
    model.save_pretrained(str(out / "adapter"))
    model = model.merge_and_unload().half()
    merged = Path(a["keep"])
    model.save_pretrained(str(merged))
    have = {p.name for p in merged.iterdir()}
    for p in Path(a["model"]).iterdir():
        # not the list of weight files: it names the original's, and the packer would look for those
        if p.name not in have and p.suffix in (".json", ".jinja", ".txt") and not p.name.endswith(".index.json"):
            (merged / p.name).write_bytes(p.read_bytes())

# %%
from huggingface_hub import snapshot_download

MODELS = {s["name"]: s for s in STUDENTS}
FOLDERS = {
    n: Path(snapshot_download(s["model"], revision=s["revision"], cache_dir="/tmp/hf/hub")) for n, s in MODELS.items()
}
print(f"{(time.time() - START) / 60:.1f} min")


def train(card, name):
    for longest in (TRAINING["longest"], 12288, 8192) if FIT else (TRAINING["longest"],):
        if tried(card, name, longest):
            return longest
    return 0


def tried(card, name, longest):
    settings = {
        "model": str(FOLDERS[name]), "lessons": str(LESSONS), "out": str(OUT / f"run-{name}"), "cards": GPUS,
        **TRAINING, "longest": longest, "batch": TRAINING["batch"] if GPUS else 1,
        "steps": 2 if FIT or REHEARSAL else 0, "short": 0 if GPUS else 2,
        "keep": "" if FIT else str(W / f"merged-{name}"),
    }  # fmt: skip
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": str(card), "HF_HOME": "/tmp/hf", "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONPATH": os.pathsep.join([*([str(W / "quick")] if GPUS else []), *SRC, os.environ.get("PYTHONPATH", "")]),
    }  # fmt: skip
    with open(OUT / f"train-{name}-{longest}.log" if FIT else OUT / f"train-{name}.log", "w") as log:
        cmd = [sys.executable, f"{W}/train.py", json.dumps(settings)]
        code = subprocess.run(cmd, stdout=log, stderr=log, env=env).returncode
    print(f"{(time.time() - START) / 60:5.1f} min  {name}, lessons up to {longest} tokens: exit {code}")
    print(Path(log.name).read_text()[-2500:], flush=True)
    return code == 0


with ThreadPoolExecutor(2) as pool:
    fine = dict(zip(MODELS, pool.map(train, range(len(MODELS)), MODELS)))
print("fits:", fine)
if FIT or not any(fine.values()):
    shutil.rmtree(W / "distill", ignore_errors=True)
    raise SystemExit(0 if all(fine.values()) else f"did not finish: {[n for n, ok in fine.items() if not ok]}")

# %% [markdown]
# ## Pack them
# Both the trained and the untrained model get the template that leaves earlier turns as they were. The models' small
# extra head, which guesses the next words, is left out by training and is put back from the published model: a guess is
# only kept when the model itself says the same.

# %%
from safetensors import safe_open
from safetensors.torch import save_file

base = "https://github.com/ggml-org/llama.cpp"
run(f"git clone -q --depth 1 --branch {LLAMA} {base} {W}/llama.cpp")
run(f"{sys.executable} -m pip install -q --no-deps {W}/llama.cpp/gguf-py")


def heads(folder):
    out = {}
    for p in sorted(Path(folder).glob("*.safetensors")):
        with safe_open(p, "pt") as f:
            out |= {k: f.get_tensor(k) for k in f.keys() if k.removeprefix("model.").startswith("mtp.")}
    return out


def sha(path):
    whole = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(1 << 22):
            whole.update(part)
    return whole.hexdigest()


def pack(name):
    published, merged, template = FOLDERS[name], W / f"merged-{name}", OUT / f"run-{name}" / "chat_template.jinja"
    head = heads(published)
    if not head or heads(merged):
        raise SystemExit(f"{name}: {len(head)} parts of the extra head in the published model, or it is there already")
    save_file(head, merged / "model-mtp.safetensors", {"format": "pt"})
    plain = W / f"plain-{name}"
    plain.mkdir()
    for p in published.iterdir():
        (plain / p.name).symlink_to(p.resolve())
    for folder, file in ((merged, f"{name}.gguf"), (plain, f"{name}-untrained.gguf")):
        (folder / "chat_template.jinja").unlink(missing_ok=True)
        shutil.copy(template, folder / "chat_template.jinja")
        run(f"{sys.executable} {W}/llama.cpp/convert_hf_to_gguf.py {folder} --outtype {PACKED} --outfile {OUT}/{file}")
    weights = sha(OUT / f"{name}.gguf")
    model = {
        "student": name, "name": f"tau2-{weights[:12]}", "weights": f"sha256:{weights}",
        "trained_from": MODELS[name]["model"], "revision": published.name,
        "untrained": f"sha256:{sha(OUT / f'{name}-untrained.gguf')}",
        "dataset": DATASET["id"], "packed": PACKED, "packed_by": f"llama.cpp {LLAMA}", "rehearsal": REHEARSAL,
        "settings": TRAINING, "template": f"sha256:{sha(template)}", "distill": DISTILL,
    }  # fmt: skip
    (OUT / f"{name}.json").write_text(json.dumps(model, indent=1))
    print(json.dumps(model, indent=1), flush=True)


for name in [n for n, ok in fine.items() if ok]:
    pack(name)
shutil.rmtree(W / "distill", ignore_errors=True)
print(f"{(time.time() - START) / 60:.1f} min")
if not all(fine.values()):
    raise SystemExit("one of them did not finish")
