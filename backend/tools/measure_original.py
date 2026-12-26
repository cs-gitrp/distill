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


def post(client: httpx.Client, url: str, body: dict[str, Any]) -> dict[str, Any]:
    """The whole reply. Waits when it is told to."""
    for _ in range(8):
        r = client.post(url, json=body)
        if r.status_code != 429:
            r.raise_for_status()
            return dict(r.json())
        time.sleep(float(r.headers.get("retry-after", 5)) + 0.5)
    raise SystemExit("the free tier is used up for now")


def ask(client: httpx.Client, prompt: list[dict[str, str]]) -> dict[str, Any]:
    body = {"model": MODEL, "messages": prompt, "temperature": 0, "max_tokens": 400, "reasoning_effort": "low"}
    return dict(post(client, URL, body)["usage"])


def key_in(env: Path, name: str) -> str:
    found = re.search(rf'^{name}\s*=\s*"?([^"\s]+)', env.read_text(encoding="utf-8"), re.M)
    if not found:
        raise SystemExit(f"no {name} in that file")
    return found[1]


def tokens(used: list[dict[str, Any]]) -> dict[str, float | None]:
    """On average. `thinking` is the part of `out` that nobody gets to read; None when the provider doesn't say."""
    hidden = [(u.get("completion_tokens_details") or {}).get("reasoning_tokens") for u in used]
    counted = [h for h in hidden if h is not None]
    return {
        "in": round(sum(u["prompt_tokens"] for u in used) / len(used), 1),
        "out": round(sum(u["completion_tokens"] for u in used) / len(used), 1),
        "thinking": round(sum(counted) / len(used), 1) if len(counted) == len(used) else None,
    }


def within(seconds: list[float], share: float) -> float:
    return round(sorted(seconds)[min(len(seconds) - 1, int(len(seconds) * share))], 4)


if __name__ == "__main__":
    dev, env, out = map(Path, sys.argv[1:4])
    most = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    rows = [json.loads(x) for x in dev.read_text(encoding="utf-8").split("\n") if x][:most]
    with httpx.Client(headers={"Authorization": f"Bearer {key_in(env, 'GROQ_API_KEY')}"}, timeout=60) as client:
        used = [ask(client, r["prompt"]) for r in rows]
    seconds = [u["total_time"] for u in used]
    made = {
        "model": MODEL,
        "provider": "Groq, free tier",
        "measured": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "questions": len(used),
        "timer": "usage.total_time, without the network",
        "p50_s": within(seconds, 0.5),
        "p95_s": within(seconds, 0.95),
        "tokens": tokens(used),
    }
    out.write_text(json.dumps(made, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(made, indent=1))
