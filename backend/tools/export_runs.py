"""Save a few whole runs of a recording for the web app: its replay page and the call on its home page.

    python tools/export_runs.py <output folder of the recording job> [<that of the follow-ups> <train.jsonl> <id>]

Not hand-picked: the first `RUNS` runs that made at least `LEAST` calls and ended in an answer, shown from the shortest
question to the longest. Only made-up questions about public documents may be shown, so any other recording is refused.
What the model thought to itself is left out. The last three name the follow-ups in short: one of them is
the home page's first lesson, picked by a person because it is easy to follow (the page says so), and the first short
ones are the questions that fall there. Both come only from the part the small model learns from: no question of the
exam may ever be seen. The model that really answered is written down beside the one whose price counts: in a rehearsal
they are not the same.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from distill_core.store import token_counts
from distill_learning.exchange import Unreadable, read_reply
from distill_learning.rewrite import is_rewrite, latest_message

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "frontend" / "web" / "data" / "runs.json"
GIANT = "openai/gpt-oss-20b"
RUNS, LEAST, LONGEST = 5, 3, 1_800
FALLING, SHORT = 24, 44  # how many follow-ups fall on the home page, and the most letters that can be read on the way
PASSAGE = re.compile(r"<<<PASSAGE \[(\d+)\](?: page (\d+))?")
NAMES = {  # how a prompt starts -> (kind, plain name)
    "Rewrite the user's latest message": ("rewrite", "Rewrite the follow-up"),
    "You prepare searches over ONE document": ("plan", "Plan the searches"),
    "A search over a document found little": ("rephrase", "Rephrase a weak search"),
    "Answer the question using ONLY the numbered": ("answer", "Write the answer"),
    "Answer comprehensively using only": ("quick", "Answer in one go"),
    "Passages:": ("verify", "Check each claim"),
    "Translate": ("translate", "Turn a question into English"),
}


def named(request: dict[str, Any]) -> tuple[str, str]:
    last = next((m["content"] for m in reversed(request["messages"]) if m["role"] == "user"), "")
    return next((n for start, n in NAMES.items() if str(last).startswith(start)), ("other", "Another call"))


def given(request: str, asked: str) -> str | None:
    """The one line of text the step is about, when there is one."""
    if is_rewrite(request):
        return latest_message(request).strip()
    looked_for = re.search(r'found little for this query:\s*"(.+?)"\n', asked, re.S)
    return looked_for.group(1) if looked_for else translated(asked)


def translated(asked: str) -> str | None:
    """What stood there before it was turned into English."""
    found = re.search(r"\ATranslate .*?\n\nQuestion: (.+)\Z", asked, re.S)
    return found.group(1).strip() if found else None


def step(r: dict[str, Any], start: float, price: dict[str, Any]) -> dict[str, Any]:
    request = json.loads(r["request_body"])
    asked = "\n".join(m["content"] for m in request["messages"] if isinstance(m["content"], str))
    said = str(read_reply((r["response_body"] or "").encode())["choices"][0]["message"].get("content") or "").strip()
    used_in, used_out = token_counts((r["usage_tail"] or r["response_body"] or "").encode())
    kind, name = named(request)
    return {
        "kind": kind,
        "name": name,
        "at": round(r["at"] - start, 2),
        "first": round((r.get("first_word_ms") or r["total_ms"]) / 1000, 2),
        "took": round(r["total_ms"] / 1000, 2),
        "in": used_in or 0,
        "out": used_out or 0,
        "usd": round(((used_in or 0) * price["in"] + (used_out or 0) * price["out"]) / 1e6, 8),
        "pages": sorted({int(p) for _, p in PASSAGE.findall(asked) if p}),
        "passages": len({n for n, _ in PASSAGE.findall(asked)}),
        "query": given(r["request_body"], asked),
        "said": said[:LONGEST],
        "cut_short": len(said) > LONGEST,
    }


def question(calls: Iterable[dict[str, Any]]) -> str | None:
    """What the person typed: in the step that put it into other words or into English, else in the one that answers."""
    calls = list(calls)
    for r in calls:
        if original := translated(json.loads(r["request_body"])["messages"][-1]["content"]):
            return original
    for r in calls:
        if is_rewrite(r["request_body"]):
            return latest_message(r["request_body"]).strip()
        last = json.loads(r["request_body"])["messages"][-1]["content"]
        if found := re.search(r"\nQuestion: (.+?)\n(?:Answer:|\n)", last, re.S):
            return found.group(1).strip()
    return None


def went_well(r: dict[str, Any]) -> bool:
    try:
        return r["status"] == 200 and r["completed"] and bool(read_reply((r["response_body"] or "").encode()))
    except Unreadable:  # a tool call nobody could carry out, for one: its run isn't one to show
        return False


def runs(rows: Iterable[dict[str, Any]], price: dict[str, Any]) -> list[dict[str, Any]]:
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["tenant"] != "synthetic":
            raise SystemExit("this recording isn't synthetic, so nothing of it may be shown")
        if r["run_id"] and r["request_body"]:
            by_run[r["run_id"]].append(r)
    out = []
    for run, calls in sorted(by_run.items(), key=lambda kv: min(r["at"] for r in kv[1])):
        calls.sort(key=lambda r: r["at"])
        whole = all(map(went_well, calls))
        start = calls[0]["at"]
        steps = [step(r, start, price) for r in calls] if whole and len(calls) >= LEAST else []
        if any(s["kind"] in ("answer", "quick") and s["said"] for s in steps) and (asked := question(calls)):
            out.append({"id": run[:8], "question": asked, "at": start, "steps": steps})
        if len(out) == RUNS:
            break
    return out


def followups(train: Iterable[dict[str, Any]], rewrites: Iterable[dict[str, Any]], picked: str) -> dict[str, Any]:
    """The home page's lesson and its falling questions, out of the part the small model learns from."""
    falling: dict[str, str] = {}
    ids = set()
    for row in train:
        ids.add(row["request_id"])
        typed = latest_message(json.dumps({"messages": row["prompt"]})).strip()
        if len(typed) <= SHORT and len(falling) < FALLING:
            falling.setdefault(typed.casefold(), typed)
    if picked not in ids:
        raise SystemExit("that follow-up isn't in the part the small model learns from, so it may not be shown")
    call = next(r for r in rewrites if r["request_id"] == picked)
    if call["tenant"] != "synthetic":
        raise SystemExit("this recording isn't synthetic, so nothing of it may be shown")
    reply = read_reply(call["response_body"].encode())["choices"][0]["message"]["content"]
    used_in, used_out = token_counts((call["usage_tail"] or call["response_body"]).encode())
    asked = latest_message(call["request_body"]).strip()
    return {
        "lesson": {"asked": asked, "said": json.loads(reply)["question"], "in": used_in, "out": used_out},
        "falling": list(falling.values()),
    }


def export(rows: Iterable[dict[str, Any]], about: dict[str, Any], prices: dict[str, Any]) -> dict[str, Any]:
    price = next(p for p in prices["models"] if p["model"] == GIANT)
    file = about["model"].rpartition("/")[2]
    model = re.sub(r"-(?:I?Q\d\w*|MXFP4|BF16|F16)\.gguf$", "", file, flags=re.I)
    made = runs(rows, price)
    if not made:
        raise SystemExit("no whole run in this recording")
    day = datetime.fromtimestamp(min(r["at"] for r in made), UTC).strftime("%Y-%m-%d")
    return {
        "recorded": day,
        "model": model,  # who really answered
        "giant": model == GIANT.rpartition("/")[2],
        "price": price,
        "inr": prices["currencies"][-1],
        "least": LEAST,
        "runs": [{k: v for k, v in r.items() if k != "at"} for r in sorted(made, key=lambda r: len(r["question"]))],
    }


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with (folder / "calls.jsonl").open(encoding="utf-8") as f:
        made = export(
            map(json.loads, f),
            json.loads((folder / "about.json").read_text(encoding="utf-8")),
            json.loads((ROOT / "config" / "prices.json").read_text(encoding="utf-8")),
        )
    if len(sys.argv) > 2:
        rewrites, train = Path(sys.argv[2]) / "rewrites.jsonl", Path(sys.argv[3])
        with train.open(encoding="utf-8") as t, rewrites.open(encoding="utf-8") as w:
            made |= followups(map(json.loads, t), map(json.loads, w), sys.argv[4])
    OUT.write_text(json.dumps(made, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(made["model"], "answered,", made["price"]["model"], "is what it is priced as")
    for r in made["runs"]:
        print(r["id"], len(r["steps"]), "calls |", r["question"])
