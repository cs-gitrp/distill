"""Turn recorded calls into what the web app shows: counts, timings and prices, never text.

    python tools/export_web.py <calls.jsonl> <label> [model whose price counts]

Only for synthetic recordings (the traffic job's), which hold nobody's words. The cuts are found by the miner, which
doesn't see the app's own task names; their plain names are written by hand below, until the labeller exists.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from distill_core.store import token_counts
from distill_evals.ledger import read as read_ledger
from distill_evals.ledger import text
from distill_learning.mine import mine, read

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "frontend" / "web" / "data"
NAMES = {  # how a cut's prompt starts -> (id, plain name, what it does)
    "Rewrite the user's latest message": ("rewrite", "Rewrite a follow-up", "“and for couples?” in full"),
    "You prepare searches over ONE document": ("plan", "Plan the searches", "one question, up to three searches"),
    "A search over a document found little": ("rephrase", "Rephrase a weak search", "when little was found"),
    "Answer the question using ONLY the numbered": ("answer", "Write the answer", "from the passages, with citations"),
    "Answer comprehensively using only": ("quick", "Answer in one go", "the short route, without planning"),
    "Passages:": ("verify", "Check each claim", "is every sentence backed by the document?"),
    "Translate": ("translate", "Turn a question into English", "Hindi and Hinglish, before searching"),
}  # fmt: skip


def named(request: dict[str, Any]) -> tuple[str, str, str]:
    last = next(m for m in reversed(request["messages"]) if m["role"] == "user")
    text = last["content"] if isinstance(last["content"], str) else ""
    for start, name in NAMES.items():
        if text.startswith(start):
            return name
    words = " ".join(re.findall(r"\w+", text)[:5])
    return (re.sub(r"\W+", "-", words.lower()) or "other", "Not named yet", f"starts with “{words}…”")


def still(rows: Iterable[dict[str, Any]], label: str, prices: dict[str, Any], model: str) -> dict[str, Any]:
    calls = sorted(
        (r for r in rows if r["status"] == 200 and r["completed"] and r["request_body"]), key=lambda r: r["at"]
    )
    if any(r["tenant"] != "synthetic" for r in calls):
        raise SystemExit("this recording isn't synthetic, so nothing of it may be shown")
    price = next(p for p in prices["models"] if p["model"] == model)
    own = [
        read(r["request_id"], r["run_id"] or r["request_id"], r["request_body"], (r.get("links") or {}).get("user"))
        for r in calls
    ]
    mined = mine(own).slice_of()
    names: dict[int, Counter[tuple[str, str, str]]] = {}
    for r in calls:
        if (n := mined.get(r["request_id"])) is not None:
            names.setdefault(n, Counter())[named(json.loads(r["request_body"]))] += 1
    order: list[str] = []
    cuts: dict[str, dict[str, Any]] = {}
    stream = []
    start = calls[0]["at"] if calls else 0.0
    for r in calls:
        n = mined.get(r["request_id"])
        key, name, does = (
            names[n].most_common(1)[0][0] if n is not None else ("loose", "Not sorted yet", "too few alike")
        )
        if key not in cuts:
            order.append(key)
            cuts[key] = {"id": key, "name": name, "does": does, "calls": 0, "in": 0, "out": 0, "ms": []}
        used_in, used_out = token_counts((r["usage_tail"] or r["response_body"] or "").encode())
        c = cuts[key]
        c["calls"], c["in"], c["out"] = c["calls"] + 1, c["in"] + (used_in or 0), c["out"] + (used_out or 0)
        c["ms"].append(r["total_ms"])
        stream.append([round(r["at"] - start, 1), order.index(key), used_in or 0, used_out or 0, round(r["total_ms"])])
    for c in cuts.values():
        ms = sorted(c.pop("ms"))
        c["median_ms"] = round(ms[len(ms) // 2])
        c["usd"] = round((c["in"] * price["in"] + c["out"] * price["out"]) / 1e6, 6)
    return {
        "label": label,
        "recorded": datetime.fromtimestamp(start, UTC).strftime("%Y-%m-%d"),
        "minutes": round((calls[-1]["at"] - start) / 60, 1) if calls else 0,
        "runs": len({r["run_id"] for r in calls if r["run_id"]}),
        "calls": len(calls),
        "price": price,
        "inr": prices["currencies"][-1],
        "cuts": [cuts[k] for k in order],
        "stream": stream,
    }


if __name__ == "__main__":
    path, label = Path(sys.argv[1]), sys.argv[2]
    model = sys.argv[3] if len(sys.argv) > 3 else "openai/gpt-oss-20b"
    prices = json.loads((ROOT / "config" / "prices.json").read_text(encoding="utf-8"))
    with path.open(encoding="utf-8") as f:
        made = still(map(json.loads, f), label, prices, model)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "still.json").write_text(
        json.dumps(made, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    # each entry as the exact text its hash was made from, so the browser can check the chain itself
    book = [{"text": text(e), "hash": e.hash} for e in read_ledger(ROOT / "results" / "ledger.jsonl")]
    (OUT / "ledger.json").write_text(json.dumps(book, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print({k: v for k, v in made.items() if k not in ("stream", "cuts")})
    for c in made["cuts"]:
        print(f"{c['calls']:5d}  {c['usd'] * 1000:8.3f} m$  {c['name']}")
