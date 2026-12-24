"""Spike B: which free providers return token log-probabilities, for their own output and for text we supply.

On-policy distillation needs the second kind (the teacher scoring the student's tokens). Keys come from the env file
given on the command line and are never printed.

    python tools/spikes/provider_logprobs.py <env file> <output json>
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

PROVIDERS = {
    "groq": (
        "https://api.groq.com/openai/v1",
        "GROQ_API_KEY",
        ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"],
    ),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", ["gemini-3.5-flash-lite"]),
    "openrouter": (
        "https://openrouter.ai/api/v1",
        "OPENROUTER_API_KEY",
        ["nvidia/nemotron-3.5-lightning:free", "google/gemma-4-31b-it:free"],
    ),
}
SUPPLIED = "The capital of France is Paris."


def _error(r: httpx.Response) -> str:
    try:
        body = r.json()
        body = body[0] if isinstance(body, list) else body
        detail = body.get("error", body)
        return str(detail.get("message", detail) if isinstance(detail, dict) else detail)[:200]
    except ValueError:
        return r.text[:200]


def _find(body: Any, key: str) -> Any:
    """First non-empty value under `key`, anywhere in the reply."""
    if isinstance(body, dict):
        if body.get(key):
            return body[key]
        body = list(body.values())
    if isinstance(body, list):
        for item in body:
            if (hit := _find(item, key)) is not None:
                return hit
    return None


def probe(provider: str, model: str, key: str) -> dict[str, Any]:
    base = PROVIDERS[provider][0]
    out: dict[str, Any] = {"provider": provider, "model": model}
    with httpx.Client(base_url=base, headers={"Authorization": f"Bearer {key}"}, timeout=40) as c:
        chat = {
            "model": model,
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_tokens": 64,
            "temperature": 0,
        }
        r = c.post("/chat/completions", json={**chat, "logprobs": True, "top_logprobs": 5})
        found = _find(r.json(), "logprobs") if r.is_success else None
        out["own_output"] = {
            "status": r.status_code,
            "returned": bool(found),
            "error": None if r.is_success else _error(r),
        }
        # the two known ways to score supplied text: vLLM's prompt_logprobs, and echo on the legacy endpoint
        r = c.post("/chat/completions", json={**chat, "max_tokens": 1, "prompt_logprobs": 1})
        found = _find(r.json(), "prompt_logprobs") if r.is_success else None
        out["prompt_logprobs"] = {
            "status": r.status_code,
            "returned": bool(found),
            "error": None if r.is_success else _error(r),
        }
        legacy = {"model": model, "prompt": SUPPLIED, "max_tokens": 1, "echo": True, "logprobs": 1}
        r = c.post("/completions", json=legacy)
        text = _find(r.json(), "text") if r.is_success else None
        echoed = isinstance(text, str) and text.startswith(SUPPLIED) and _find(r.json(), "logprobs") is not None
        out["echo_completions"] = {
            "status": r.status_code,
            "returned": echoed,
            "error": None if r.is_success else _error(r),
        }
    return out


def main(env_file: Path, target: Path) -> None:
    env = dict(
        line.split("=", 1)
        for line in env_file.read_text(encoding="utf-8").splitlines()
        if "=" in line and line[0] != "#"
    )
    jobs = [(p, m, env[k].strip().strip("\"'")) for p, (_, k, models) in PROVIDERS.items() for m in models]
    with ThreadPoolExecutor(len(jobs)) as pool:
        rows = list(pool.map(lambda j: probe(*j), jobs))
    report = {"measured_at": datetime.now(UTC).isoformat(timespec="seconds"), "supplied_text": SUPPLIED, "rows": rows}
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
