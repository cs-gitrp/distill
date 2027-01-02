# %% [markdown]
# # The first students: DocuMind's follow-up rewriter, in two sizes
#
# Fine-tunes two small open models (LoRA) on what gpt-oss-20b wrote for the same prompts, one on each card, then lets
# them answer the development questions. The smaller one is trained a second time with another seed, to see how much of
# a score is luck. The untrained models answer too: if one of them were good enough already, training was not needed.
#
# They learn to write the values of a reply alone, one on each line. Code puts the JSON around them (ADR-0025).
#
# Which models, how they learn and what a reply looks like is read from the plan in `results/ledger.jsonl` of
# [cs-gitrp/distill](https://github.com/cs-gitrp/distill), as it is on GitHub: without an open plan for this data
# nothing is trained. A `REHEARSAL` takes the settings of a plan that was not announced yet, and says so. With `TRY` it
# trains only the small model, once for each name, each with its own change to these settings: that is how a setting is
# looked at before a plan is written, on data whose exam is over (`rewrite_practice.py` makes a used-up exam into
# development questions). The goldens are not touched here. All data is synthetic.
#
# Besides the loss of a whole reply it is measured where it sits: on the words the person left out and that stand in the
# chat before (these are the job), on words they typed themselves, and on everything else. `weight` makes the first
# kind count more.

# %%
DISTILL = "main"
REHEARSAL = False
TRY = {}
WITHOUT_A_CARD = 4  # development questions a rehearsal answers

# %%
import hashlib, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

START = time.time()
OUT, W = Path("/kaggle/working"), Path("/tmp/w")
(W / "data").mkdir(parents=True, exist_ok=True)
GPUS = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("Tesla T4")
IN = next(p.parent for p in Path("/kaggle/input").rglob("train.jsonl"))
DATASET = json.loads((IN / "dataset.json").read_text())
print("GPUs:", GPUS, "|", IN, json.dumps(DATASET, indent=1))
if {s for part in DATASET["by_source"].values() for s in part} != {"synthetic"}:
    # a deletion can come in after a set was exported; asking the store again right before training isn't built yet
    raise SystemExit("this job trains on made-up conversations only")
if GPUS == 1 or (not GPUS and not REHEARSAL):
    raise SystemExit("this needs both cards")
if TRY and not REHEARSAL:
    raise SystemExit("what is announced is trained as announced")


def sh(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(f"$ {cmd[:150]}\n{r.stdout[-1500:]}\n  exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    return r.returncode == 0


if not sh(
    f"git clone -q https://github.com/cs-gitrp/distill {W}/distill && cd {W}/distill && git checkout -q {DISTILL}"
):
    raise SystemExit("no code, no training")
sys.path[:0] = [f"{W}/distill/backend/{part}" for part in ("tools", "learning/src", "core/src", "evals/src")]
from distill_core.shapes import Shape
from distill_evals.ledger import read

BOOK = read(W / "distill" / "results" / "ledger.jsonl")
if TRY:
    over = {e.body["of"] for e in BOOK if e.kind == "result"}
    exam = DATASET.get("practice", {}).get("exam_that_is_over", DATASET["id"])
    if exam not in {e.body.get("dataset") for e in BOOK if e.seq in over} or DATASET.get("round", 1) != 1:
        raise SystemExit("settings are tried on data whose exam is over, and on no other")
if REHEARSAL:
    from announce_rewrite import TRAINING, shape_of, students_of

    STUDENTS = students_of(DATASET)
    rows = [json.loads(line) for line in open(IN / "train.jsonl", encoding="utf-8")]
    PLAN, HASH = {"students": STUDENTS, "training_settings": TRAINING, "shape": shape_of(rows).body()}, None
else:
    from distill_evals.exam import plan_for

    entry = plan_for(BOOK, DATASET["id"], {"dataset": DATASET["id"]})
    PLAN, HASH = entry.body, entry.hash
    print("plan: entry", entry.seq, "of", entry.at)
STUDENTS, TRAINING, SHAPE = (
    {s["name"]: s for s in PLAN["students"]},
    PLAN["training_settings"],
    Shape.load(PLAN["shape"]),
)
SMALL, BIG = STUDENTS  # in this order in the plan; the second one, bigger in the first round, takes a card for itself
if not GPUS or TRY:  # the steps, not the result: the small model stands in for the big one too
    STUDENTS[BIG] = STUDENTS[SMALL] | {"name": BIG}
print(json.dumps(PLAN["students"]), TRAINING, SHAPE)

# %% [markdown]
# ## The replies without their wrapping
# Each has to come back exactly as it was, or it isn't taught.

# %%
TAUGHT = {name: s.get("learns", "train") for name, s in STUDENTS.items()}  # the file each student learns from
SETS = {part: IN / f"{part}.jsonl" for part in ("train", "dev")}
if "lessons" in [*TAUGHT.values(), *(t.get("learns") for t in TRY.values())]:  # chosen among several (ADR-0027)
    (SETS["lessons"],) = Path("/kaggle/input").rglob("lessons.jsonl")
    chosen = "sha256:" + hashlib.sha256(SETS["lessons"].read_bytes()).hexdigest()
    if not REHEARSAL and chosen != PLAN["lessons"]["id"]:
        raise SystemExit("these aren't the lessons of the plan")
learnable = {json.loads(line)["request_id"] for line in open(SETS["train"], encoding="utf-8")}
for part, path in SETS.items():
    with open(W / "data" / f"{part}.jsonl", "w", encoding="utf-8") as f:
        for row in map(json.loads, open(path, encoding="utf-8")):
            if part == "lessons" and row["request_id"] not in learnable:
                if not TRY:
                    raise SystemExit("a lesson isn't from this training part")
                continue  # the lessons are of both rounds, and settings are tried on the first one's
            if "completion" in row:
                short = SHAPE.shorten(row["completion"][0]["content"])
                if short is None:
                    raise SystemExit(f"{part}: the reply of {row['request_id']} would not come back as it was")
                row["completion"] = [{"role": "assistant", "content": short}]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

sh(f"{sys.executable} -m pip install -q uv trl==1.20.0 transformers==5.27.1 peft==0.22.0 accelerate==1.16.0")
# the quick kernels for this model's linear attention go in a folder of their own, so a run can be made without them
quick = GPUS and sh(
    f"{sys.executable} -m pip install -q --no-deps --target {W}/quick fla-core==0.6.2 triton==3.6.0 einops"
)

# %% file: /tmp/w/train.py
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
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
    if name == "dev":  # development rows whose teacher reply was no use have nothing to compare a loss with
        rows = [r for r in rows if "completion" in r]
    rows = rows[: a["rows"]] if a["rows"] else rows
    keep = [{"prompt": r["prompt"], "completion": r["completion"]} for r in rows]
    return Dataset.from_list([r | {"chat_template_kwargs": {"enable_thinking": False}} for r in keep])


train, dev = read(a["learns"]), read("dev")
names = "|".join(a["layers"])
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
    logging_nan_inf_filter=False,  # or a loss that is no number is left out of the log without a word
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
WORD = re.compile(r"[\w\u0900-\u097f]+")


def kinds(prompt, ids, labels):
    """What each token of a reply is for: it fills in a word the person left out and that was said before, it repeats
    what they typed, or neither ("other": words nobody said yet, little words, signs, the line for the opinion)."""
    before, _, rest = prompt.rpartition("Latest message: ")
    typed = {w.lower() for w in WORD.findall(rest.partition("\n\nReturn ONLY JSON")[0])}
    said = {w.lower() for w in WORD.findall(before)} - typed
    at = [i for i, x in enumerate(labels) if x != -100]
    reply = [labels[i] for i in at]
    text, ends = tok.decode(reply), [len(tok.decode(reply[: n + 1])) for n in range(len(reply))]
    spans = [(m.start(), m.end(), m[0].lower()) for m in WORD.finditer(text.split("\n")[0])]
    out, start = {}, 0
    for i, end in zip(at, ends, strict=True):
        word = next((w for a, b, w in spans if a < end and b > start), "")
        filled = word in said and (len(word) > 3 or word.isdigit())
        out[i] = "typed" if word in typed else "filled_in" if filled else "other"
        start = end
    return out


class Trainer(SFTTrainer):
    """Learns like any other, but what was left out counts `weight` times. Development is measured unweighted."""

    def prepare(self, rows, prompts):
        self.what = {}
        for row, prompt in zip(rows, prompts, strict=True):
            one = self.data_collator([row])
            ids, labels = one["input_ids"][0].tolist(), one["labels"][0].tolist()
            self.what[tuple(ids)] = kinds(prompt, ids, labels)
        return Counter(k for what in self.what.values() for k in what.values())

    def losses(self, model, inputs):
        """The loss of every token that is learnt, with the kind it is of."""
        labels = inputs["labels"]
        first = int((labels != -100).int().argmax(1).min())
        keep = labels.shape[1] - first + 1  # only the replies: the scores of a whole chat don't fit on a card
        given = {k: v for k, v in inputs.items() if k in ("input_ids", "attention_mask")}
        scores = model(**given, logits_to_keep=keep).logits[:, :-1]
        wanted = labels[:, labels.shape[1] - keep + 1 :]
        mask = wanted != -100
        loss = torch.nn.functional.cross_entropy(scores[mask].float(), wanted[mask], reduction="none")
        kind = []
        for row, (ids, seen) in enumerate(zip(inputs["input_ids"], inputs["attention_mask"], strict=True)):
            what = self.what[tuple(ids[seen.bool()].tolist())]
            shift = int(seen.int().argmax())  # should the padding ever stand in front
            kind += [what[int(i) + labels.shape[1] - keep + 1 - shift] for i in mask[row].nonzero()[:, 0]]
        return loss, kind

    def compute_loss(self, model, inputs, return_outputs=False, **more):
        if not model.training or a["weight"] == 1:
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **more)
        loss, kind = self.losses(model, inputs)
        weigh = torch.tensor([a["weight"] if k == "filled_in" else 1.0 for k in kind], device=loss.device)
        return (loss * weigh).sum() / weigh.sum()

    def apart(self, rows):
        """Where the loss sits: the mean for each kind of word, over the development questions."""
        self.model.eval()
        every = defaultdict(list)
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]["input_ids"]))
        with torch.no_grad(), self.autocast_smart_context_manager():
            for i in range(0, len(order), a["batch"]):
                batch = self.data_collator([rows[j] for j in order[i : i + a["batch"]]])
                batch = {k: v.to(self.model.device) for k, v in batch.items() if hasattr(v, "to")}
                loss, kind = self.losses(self.model, batch)
                for k, x in zip(kind, loss.tolist(), strict=True):
                    every[k].append(x)
        self.model.train()
        return {k: {"words": len(v), "loss": round(sum(v) / len(v), 4)} for k, v in sorted(every.items())}


trainer = Trainer(
    model=model, args=config, train_dataset=train, eval_dataset=dev, processing_class=tok, peft_config=lora
)
# a name that is missing from the list goes unnoticed otherwise: the layer just doesn't learn
inside = {n.partition(".lora_A.")[0] for n, _ in trainer.model.named_parameters() if ".lora_A." in n}
places = {tuple(n.rsplit(".", 3)[1:3]) for n in inside}  # the number of a layer, and which part of it
deaf = [(i, part) for i in range(model.config.get_text_config().num_hidden_layers) for part in ("attn", "mlp")]
deaf = [(i, part) for i, part in deaf if not any(n == str(i) and p.endswith(part) for n, p in places)]
print("ADAPTERS", len(inside), "; layers without one:", deaf, flush=True)
if deaf and not a["deaf"]:
    raise SystemExit(f"these parts would learn nothing: {deaf}")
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
both = [*trainer.train_dataset, *trainer.eval_dataset], [r["prompt"][0]["content"] for s in (train, dev) for r in s]
print("KINDS", trainer.prepare(*both), flush=True)
sits = {"before": trainer.apart(trainer.eval_dataset)} if not a["steps"] else {}
t = time.time()
trainer.train()
seconds = time.time() - t
if not a["steps"]:
    sits["after"] = trainer.apart(trainer.eval_dataset)
logs = trainer.state.log_history
report = {
    "settings": a,
    "architecture": arch,
    "rows": len(train),
    "longest_row": longest,
    "adapters": len(inside),
    "without_one": len(deaf),
    "steps": steps,
    "seconds": round(seconds, 1),
    "seconds_per_step": round(seconds / steps, 2),
    "loss": [(h["step"], h["loss"]) for h in logs if "loss" in h],
    "dev_loss": [(h["step"], h["eval_loss"]) for h in logs if "eval_loss" in h],
    "where_the_dev_loss_sits": sits,
    "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if gpu else None,
    "quick_kernels": "/tmp/w/quick" in sys.path,
    "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
}
report["finite"] = all(math.isfinite(x) for _, x in report["loss"] + report["dev_loss"])
# in 16 bits a step whose gradients are no numbers is skipped, and a training of only such steps ends without an error
ends = [p for n, p in trainer.model.named_parameters() if ".lora_B." in n]  # all zeros before the first real step
moved = [bool(p.any()) and bool(torch.isfinite(p).all()) for p in ends]
report["parts_that_learnt"] = f"{sum(moved)} of {len(moved)}"
report["sound"] = report["finite"] and all(moved)
(out / "train.json").write_text(json.dumps(report, indent=1))
if not a["steps"] and not report["sound"]:
    raise SystemExit(f"a loss was no number, or only {report['parts_that_learnt']} parts learnt: nothing is kept")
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
        for p in Path(model_id).iterdir():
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
from huggingface_hub import snapshot_download

FOLDERS = {}  # each model once, before both cards ask for it at the same time
for s in STUDENTS.values():
    FOLDERS[s["model"]] = snapshot_download(s["model"], revision=s["revision"], cache_dir="/tmp/hf/hub")
QUICK = False


def step(card, script, *args, quick=None):
    path = str(W / "quick") if (QUICK if quick is None else quick) else ""
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": str(card),
        "HF_HOME": "/tmp/hf",
        "TOKENIZERS_PARALLELISM": "false",
        "MPLBACKEND": "Agg",
        "TRL_EXPERIMENTAL_SILENCE": "1",
        "PYTHONPATH": os.pathsep.join(filter(None, [path, os.environ.get("PYTHONPATH", "")])),
    }
    with open(OUT / f"{script}-{card}.log", "a") as log:
        code = subprocess.run([sys.executable, f"{W}/{script}.py", *args], stdout=log, stderr=log, env=env).returncode
    print(f"{(time.time() - START) / 60:5.1f} min  card {card}  {script} {args[-1][-60:]}: exit {code}", flush=True)
    return code == 0


def settings(name, out, **more):
    base = {"model": FOLDERS[STUDENTS[name]["model"]], "data": str(W / "data"), "learns": TAUGHT[name]}
    base |= {"out": str(out)} | TRAINING
    rest = {"steps": 0, "rows": 0, "cards": GPUS, "deaf": False, "weight": 1}
    return json.dumps(base | rest | ({} if GPUS else SMALLER) | more)


SMALLER = {"epochs": 1, "batch": 2, "rows": 8}  # a rehearsal without a card
if quick and TRY:  # measured twice already: 5.3 s for a step against 47
    QUICK = True
elif quick:
    with ThreadPoolExecutor(2) as pool:
        for i in range(2):
            pool.submit(step, i, "train", settings(BIG, OUT / f"speed-{i}", steps=8), quick=bool(i))
    speed = [json.loads(f.read_text()) if (f := OUT / f"speed-{i}" / "train.json").exists() else None for i in (0, 1)]
    print("seconds for each step:", [s and s["seconds_per_step"] for s in speed], [s and s["sound"] for s in speed])
    QUICK = bool(speed[1] and speed[1]["sound"] and speed[1]["seconds_per_step"] < speed[0]["seconds_per_step"])
print("quick kernels:", QUICK, f"{(time.time() - START) / 60:.1f} min so far")

# %% [markdown]
# ## Train and answer the development questions
# The students answer here in 16 bits, as they were trained. Whether packing them costs anything is seen when they
# answer again in the form they would run in.

# %%
FEW = "0" if GPUS else str(WITHOUT_A_CARD)
DEV = str(IN / "dev.jsonl")


def train(card, name, run, answer=None, **more):
    """One training, its answers and, for a candidate, one plain model for the jobs that come after this."""
    out = OUT / f"run-{run}"
    if not step(card, "train", settings(name, out, **more)):
        raise RuntimeError(f"the training of {run} failed: {(OUT / f'train-{card}.log').read_text()[-2500:]}")
    merged = str(OUT / f"merged-{run}") if run == name else "-"
    return answers(card, name, run, str(out / "adapter"), merged, answer)


def answers(card, name, run, adapter="-", merged="-", few=None):
    raw = W / f"{run}.jsonl"
    if not step(card, "answer", FOLDERS[STUDENTS[name]["model"]], adapter, DEV, str(raw), str(few or FEW), merged):
        raise RuntimeError(f"no answers of {run}: {(OUT / f'answer-{card}.log').read_text()[-2500:]}")
    if few:  # taught and asked the same few questions: can it learn them by heart at all?
        told = [json.loads(line) for line in open(W / "data" / "dev.jsonl", encoding="utf-8")][:few]
        said = {r["request_id"]: r["text"].strip() for r in map(json.loads, open(raw, encoding="utf-8"))}
        heart = sum(said[r["request_id"]] == r["completion"][0]["content"].strip() for r in told if "completion" in r)
        print(f"{run}: {heart} of {len(told)} replies by heart, word for word", flush=True)
    with open(OUT / f"{'few' if few else 'dev'}-{run}-16bit.jsonl", "w", encoding="utf-8") as f:
        for row in map(json.loads, open(raw, encoding="utf-8")):
            if adapter != "-":  # as the app would read it, and what the student wrote
                row |= {"text": SHAPE.expand(row["text"]), "wrote": row["text"]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def one_card():
    train(0, BIG, BIG)
    answers(0, BIG, f"{BIG}-untrained")


def other_card(card=1):
    train(card, SMALL, SMALL)
    train(card, SMALL, f"{SMALL}-again", seed=TRAINING["seed"] + 1)
    answers(card, SMALL, f"{SMALL}-untrained")


def tries(card):
    for run in list(TRY)[card::2]:
        train(card, SMALL, run, **TRY[run])


if GPUS:
    with ThreadPoolExecutor(2) as pool:
        both = [pool.submit(tries, i) for i in (0, 1)] if TRY else [pool.submit(one_card), pool.submit(other_card)]
    failed = [e for e in (w.exception() for w in both) if e]  # one that fails doesn't cost the other its result
else:
    for work in [lambda: tries(0), lambda: tries(1)] if TRY else [one_card, lambda: other_card(0)]:
        work()
    failed = []
for e in failed:
    print("FAILED:", e)

# %% [markdown]
# ## Which models are these?
# A model's name is made from its weights. The job that packs them for serving goes on from these.


# %%
def weights_of(folder):
    whole = hashlib.sha256()
    for p in sorted(Path(folder).glob("*.safetensors")):
        whole.update(p.name.encode())
        with open(p, "rb") as f:
            while part := f.read(1 << 22):
                whole.update(part)
    return f"sha256:{whole.hexdigest()}"


for name, student in STUDENTS.items():
    if not (merged := OUT / f"merged-{name}").exists():
        continue
    model = {
        "student": name, "weights": weights_of(merged), "trained_from": student["model"],
        "revision": student["revision"], "dataset": DATASET["id"], "settings": TRAINING, "shape": SHAPE.body(),
        "plan": HASH, "rehearsal": REHEARSAL, "distill": DISTILL, "learnt_from": TAUGHT[name],
    }  # fmt: skip
    (merged / "distill.json").write_text(json.dumps(model, indent=1))
    print(json.dumps(model, indent=1))
shutil.rmtree(W / "distill", ignore_errors=True)
print(f"{(time.time() - START) / 60:.1f} min")
if failed:
    raise SystemExit(f"{len(failed)} of the two cards did not finish")
