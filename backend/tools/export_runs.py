"""Save a few whole runs of a recording for the web app's replay page.

    python tools/export_runs.py <calls.jsonl> <label> [model]

Not hand-picked: the first `RUNS` runs that made at least `LEAST` calls and ended in an answer. Only made-up questions
about public documents may be shown, so any other recording is refused. What the model thought to itself is left out.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from distill_core.store import token_counts
from distill_learning.exchange import read_reply
from export_web import OUT, ROOT, named

RUNS, LEAST, LONGEST = 5, 3, 1_800
PASSAGE = re.compile(r"<<<PASSAGE \[(\d+)\](?: page (\d+))?")


def step(r: dict[str, Any], start: float, price: dict[str, Any]) -> dict[str, Any]:
    request = json.loads(r["request_body"])
    asked = "\n".join(m["content"] for m in request["messages"] if isinstance(m["content"], str))
    said = str(read_reply((r["response_body"] or "").encode())["choices"][0]["message"].get("content") or "").strip()
    used_in, used_out = token_counts((r["usage_tail"] or r["response_body"] or "").encode())
    cut, name, _ = named(request)
    looked_for = re.search(r'found little for this query:\s*"(.+?)"\n', asked, re.S)
    return {
        "cut": cut,
        "name": name,
        "at": round(r["at"] - start, 2),
        "first": round((r["first_byte_ms"] if r["streamed"] else r["total_ms"]) / 1000, 2),
        "took": round(r["total_ms"] / 1000, 2),
        "in": used_in or 0,
        "out": used_out or 0,
        "usd": round(((used_in or 0) * price["in"] + (used_out or 0) * price["out"]) / 1e6, 8),
        "pages": sorted({int(p) for _, p in PASSAGE.findall(asked) if p}),
        "passages": len({n for n, _ in PASSAGE.findall(asked)}),
        "query": looked_for.group(1) if looked_for else None,
        "said": said[:LONGEST],
        "cut_short": len(said) > LONGEST,
    }


def question(calls: Iterable[dict[str, Any]]) -> str | None:
    for r in calls:
        last = json.loads(r["request_body"])["messages"][-1]["content"]
        if found := re.search(r"\nQuestion: (.+?)\n(?:Answer:|\n)", last, re.S):
            return found.group(1).strip()
    return None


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
        whole = all(r["status"] == 200 and r["completed"] for r in calls)
        start = calls[0]["at"]
        steps = [step(r, start, price) for r in calls] if whole and len(calls) >= LEAST else []
        if any(s["cut"] == "answer" and s["said"] for s in steps) and (asked := question(calls)):
            out.append({"id": run[:8], "question": asked, "steps": steps})
        if len(out) == RUNS:
            break
    return out


if __name__ == "__main__":
    path, label = Path(sys.argv[1]), sys.argv[2]
    prices = json.loads((ROOT / "config" / "prices.json").read_text(encoding="utf-8"))
    model = sys.argv[3] if len(sys.argv) > 3 else "openai/gpt-oss-20b"
    price = next(p for p in prices["models"] if p["model"] == model)
    with path.open(encoding="utf-8") as f:
        made = runs(map(json.loads, f), price)
    text = json.dumps({"label": label, "least": LEAST, "runs": made}, ensure_ascii=False, indent=1)
    (OUT / "runs.json").write_text(text + "\n", encoding="utf-8")
    for r in made:
        print(r["id"], len(r["steps"]), "calls |", r["question"])
