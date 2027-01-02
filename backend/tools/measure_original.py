"""How fast the current model answers the development questions, and with how many tokens (the other half of P6).

    python tools/measure_original.py <dev.jsonl> <env file with GROQ_API_KEY> <out.json> [questions]

Uses the provider's own timer (`usage.total_time`): it leaves out the way over the internet and the wait in the queue,
which a student on our own machine wouldn't have in the test either. The wait is written down beside it. Synthetic
questions only. Waits when the free tier asks for it. What each question used is kept next to `out.json` as it comes:
started again after a stop, it asks only what is missing. dataset.json has to lie beside dev.jsonl, so that the numbers
say which questions they are of.
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

URL, MODEL = "https://api.groq.com/openai/v1/chat/completions", "openai/gpt-oss-20b"
LONGEST_WAIT = 90.0  # seconds: more than a minute's quota needs, so the day's is gone


def post(client: httpx.Client, url: str, body: dict[str, Any]) -> dict[str, Any]:
    """The whole reply. Waits when it is told to, but not until tomorrow."""
    for _ in range(8):
        r = client.post(url, json=body)
        if r.status_code != 429:
            r.raise_for_status()
            return dict(r.json())
        if (wait := float(r.headers.get("retry-after", 5))) > LONGEST_WAIT:
            break
        time.sleep(wait + 0.5)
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


def measure(
    rows: Sequence[Mapping[str, Any]], ask: Callable[[list[dict[str, str]]], dict[str, Any]], kept: Path
) -> list[dict[str, Any]]:
    """What each question used, one question at a time."""
    lines = kept.read_text(encoding="utf-8").split("\n")[:-1] if kept.exists() else []
    have = {r["request_id"]: r["usage"] for r in map(json.loads, lines)}
    for r in rows:
        if r["request_id"] not in have:
            have[r["request_id"]] = ask(r["prompt"])
            with kept.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"request_id": r["request_id"], "usage": have[r["request_id"]]}) + "\n")
    return [have[r["request_id"]] for r in rows]


def summary(used: list[dict[str, Any]], dev: Path, at: float | None = None) -> dict[str, Any]:
    """`at`: when the last question was asked, if that isn't now."""
    seconds = [u["total_time"] for u in used]
    return {
        "model": MODEL,
        "provider": "Groq, free tier",
        "dataset": json.loads((dev.parent / "dataset.json").read_text(encoding="utf-8"))["id"],
        "measured": datetime.fromtimestamp(at or time.time(), UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "questions": len(used),
        "timer": "the provider's own (usage.total_time): without the network and the wait in its queue",
        "p50_s": within(seconds, 0.5),
        "p95_s": within(seconds, 0.95),
        "waited_in_the_queue_p50_s": within([u["queue_time"] for u in used], 0.5),
        "tokens": tokens(used),
    }


if __name__ == "__main__":
    dev, env, out = map(Path, sys.argv[1:4])
    most = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    rows = [json.loads(x) for x in dev.read_text(encoding="utf-8").split("\n") if x][:most]
    with httpx.Client(headers={"Authorization": f"Bearer {key_in(env, 'GROQ_API_KEY')}"}, timeout=60) as client:
        kept = out.with_suffix(".asked.jsonl")
        used = measure(rows, lambda prompt: ask(client, prompt), kept)
    made = summary(used, dev, kept.stat().st_mtime)
    out.write_text(json.dumps(made, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(made, indent=1))
