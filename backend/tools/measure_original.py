"""How fast the current model answers the development questions, and with how many tokens (the other half of P6).

    python tools/measure_original.py <dev.jsonl> <env file with GROQ_API_KEY> <out.json> [questions]

Uses the provider's own timer (`usage.total_time`): it leaves out the way over the internet, which a student on our own
machine wouldn't have in the test either. Synthetic questions only. Waits when the free tier asks for it.
"""

from __future__ import annotations

import json
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

URL, MODEL = "https://api.groq.com/openai/v1/chat/completions", "openai/gpt-oss-20b"


def ask(client: httpx.Client, prompt: list[dict[str, str]]) -> dict[str, Any]:
    body = {"model": MODEL, "messages": prompt, "temperature": 0, "max_tokens": 400, "reasoning_effort": "low"}
    for _ in range(8):
        r = client.post(URL, json=body)
        if r.status_code != 429:
            r.raise_for_status()
            return dict(r.json()["usage"])
        time.sleep(float(r.headers.get("retry-after", 5)) + 0.5)
    raise SystemExit("the free tier is used up for now")


if __name__ == "__main__":
    dev, env, out = map(Path, sys.argv[1:4])
    most = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    key = re.search(r'^GROQ_API_KEY\s*=\s*"?([^"\s]+)', env.read_text(encoding="utf-8"), re.M)
    if not key:
        raise SystemExit("no GROQ_API_KEY in that file")
    rows = [json.loads(line) for line in dev.read_text(encoding="utf-8").splitlines()][:most]
    with httpx.Client(headers={"Authorization": f"Bearer {key[1]}"}, timeout=60) as client:
        used = [ask(client, r["prompt"]) for r in rows]
    seconds = sorted(u["total_time"] for u in used)
    made = {
        "model": MODEL,
        "provider": "Groq, free tier",
        "measured": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "questions": len(used),
        "timer": "usage.total_time, without the network",
        "p50_s": round(seconds[len(seconds) // 2], 4),
        "p95_s": round(seconds[min(len(seconds) - 1, int(len(seconds) * 0.95))], 4),
        "tokens": {
            "in": round(sum(u["prompt_tokens"] for u in used) / len(used), 1),
            "out": round(sum(u["completion_tokens"] for u in used) / len(used), 1),
        },
    }
    out.write_text(json.dumps(made, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(made, indent=1))
