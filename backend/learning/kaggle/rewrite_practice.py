# %% [markdown]
# # A used-up exam becomes practice
#
# The first student's exam is over (ledger entry 10). Its questions can never be an exam again, and never be learnt
# from, but they are good practice. This job adds them to the development questions, in one of two ways:
#
# - **Only the first round's set is attached:** the same training part, and everything it was ever asked as development
#   questions. There is no exam in it. Settings are tried on this one.
# - **The second round's set is attached too:** its training part, its exam untouched and unread, and development
#   questions from both rounds. The next students are chosen on these, and when they show that no result of the exam
#   could be a yes, it stays shut.
#
# A training question that nearly repeats one of the added ones leaves. Nothing else changes.
#
# All data is synthetic. Runs on a free CPU machine, in a minute.

# %%
DISTILL = "main"

# %%
import hashlib, json, subprocess, sys, time
from pathlib import Path

START = time.time()
OUT, W = Path("/kaggle/working"), Path("/tmp/w")
W.mkdir(exist_ok=True)
subprocess.run(
    f"git clone -q https://github.com/cs-gitrp/distill {W}/distill && cd {W}/distill && git checkout -q {DISTILL}",
    shell=True, check=True,
)  # fmt: skip
sys.path[:0] = [f"{W}/distill/backend/{part}/src" for part in ("learning", "core", "evals")]
from distill_evals.ledger import read
from distill_learning.practice import PARTS, grow

BOOK = read(W / "distill" / "results" / "ledger.jsonl")
judged = {e.body["of"] for e in BOOK if e.kind == "result"}
OVER = {e.body.get("dataset") for e in BOOK if e.seq in judged}


def lines(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


sets = {}
for p in sorted(Path("/kaggle/input").rglob("dataset.json")):
    about = json.loads(p.read_text())
    if (p.parent / "golden.jsonl").exists():
        sets[about["id"]] = (about, {part: lines(p.parent / f"{part}.jsonl") for part in PARTS}, p.parent)
spent, new = [s for i, s in sets.items() if i in OVER], [s for i, s in sets.items() if i not in OVER]
if len(spent) != 1 or len(new) > 1:
    raise SystemExit(f"{len(spent)} sets whose exam is over and {len(new)} others: one is needed, and at most one")
(of, old, _), base = spent[0], new[0] if new else spent[0]
made = grow(old, new[0][1] if new else None)

# %%
body = {}
for part, rows in made.parts.items():
    body[part] = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
if new and body["golden"] != (base[2] / "golden.jsonl").read_bytes():
    raise SystemExit("the exam is not what it was")
for part, text in body.items():
    if text:  # without an exam there is no file that looks like one
        (OUT / f"{part}.jsonl").write_bytes(text)
files = {f"{part}.jsonl": "sha256:" + hashlib.sha256(text).hexdigest() for part, text in body.items() if text}
commit = subprocess.run(f"git -C {W}/distill rev-parse HEAD", shell=True, capture_output=True, text=True)
about = base[0] | {
    "id": "sha256:" + hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
    "rows": {part: len(rows) for part, rows in made.parts.items()},
    "files": files,
    "practice": {
        "exam_that_is_over": of["id"],
        "added": made.added,
        "left": len(made.left),
        "grown_from": base[0]["id"],
    },
    "distill": commit.stdout.strip(),
}
for stale in ("people", "by_source"):  # counted for the set this one grew from
    about.pop(stale, None)
about["by_source"] = {part: {"synthetic": len(rows)} for part, rows in made.parts.items()}
(OUT / "dataset.json").write_text(json.dumps(about, indent=1))
print(json.dumps(about, indent=1))
print({part: text == (base[2] / f"{part}.jsonl").read_bytes() for part, text in body.items()}, "unchanged files")
print(f"{(time.time() - START) / 60:.1f} min")
