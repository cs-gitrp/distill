"""Asks an existing model the development questions and the must-pass cases, for rung 1 of the ladder (ADR-0024).

    python tools/ask_hosted.py <dataset.json> <dev.jsonl> <env file with the keys> <folder for what comes back>

Only the models in the open plan of rung 1 in results/ledger.jsonl are asked: those that are cheap enough, at companies
the app's owner lets see its questions. A paid one costs money, so this is started by hand. The answers are scored by
the same job as everybody's: `kaggle_run.py push learning/kaggle/rewrite_score.py --with <folder>/dev-hosted-1.jsonl`.
Synthetic questions only.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
from choose_student import CASES, ROOT
from distill_evals.card import NotReady, fingerprint
from distill_evals.ledger import read
from distill_evals.rungs import EXISTING, plan_of
from distill_learning.must_pass import prompts
from make_card import learned_from
from measure_original import key_in, post, tokens, within

COMPANIES = {  # whoever is paid: the middleman when there is one
    "Groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY"),
    "OpenRouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
}
Ask = Callable[[dict[str, Any]], dict[str, Any]]


def body(offer: Mapping[str, Any], prompt: list[dict[str, str]]) -> dict[str, Any]:
    """The question as the app asks it. A middleman may use only the company that was allowed, only if that one keeps
    nothing, and never for more than the listed price (openrouter.ai/docs/guides/routing/provider-selection)."""
    made: dict[str, Any] = {"model": offer["model"], "messages": prompt, "temperature": 0, "max_tokens": 400}
    if "gpt-oss" in offer["model"]:
        made["reasoning_effort"] = "low"
    if offer.get("via"):
        only = {"only": [offer["provider"].lower().replace(" ", "-")], "allow_fallbacks": False}
        price = {"prompt": offer["in"], "completion": offer["out"]}
        made["provider"] = only | {"data_collection": "deny", "max_price": price}
    return made


def answers(ask: Ask, offer: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One at a time. `seconds` is the provider's own timer when it has one, or else the clock here."""
    out = []
    for r in rows:
        t = time.perf_counter()
        said = ask(body(offer, r["prompt"]))
        took = time.perf_counter() - t
        if said.get("provider", offer["provider"]) != offer["provider"]:
            raise SystemExit(f"{said['provider']} answered, and the plan names {offer['provider']}")
        text = said["choices"][0]["message"].get("content") or ""
        used = said["usage"]
        out.append(
            {"request_id": r["request_id"], "run_id": r["run_id"], "text": text, "usage": used}
            | {"seconds": used.get("total_time", took), "timer": "the provider's" if "total_time" in used else "ours"}
        )
    return out


def save(folder: Path, name: str, rows: Sequence[Mapping[str, Any]]) -> str:
    path = folder / name
    keep = ("request_id", "run_id", "text")
    lines = [json.dumps({k: r[k] for k in keep}, ensure_ascii=False) + "\n" for r in rows]
    path.write_text("".join(lines), encoding="utf-8", newline="\n")
    return fingerprint(path)


def candidate(
    folder: Path, name: str, offer: Mapping[str, Any], ask: Ask, rows: list[dict[str, Any]]
) -> dict[str, Any]:
    dev, cases = answers(ask, offer, rows), answers(ask, offer, prompts(ROOT / CASES))
    seconds = {"p50_s": within([a["seconds"] for a in dev], 0.5), "p95_s": within([a["seconds"] for a in dev], 0.95)}
    return {
        "model": {k: offer.get(k) for k in ("model", "provider", "via")},
        "answers": save(folder, f"dev-{name}.jsonl", dev),
        "must_pass": save(folder, f"must-pass-{name}.jsonl", cases),
        "hosted": seconds | {"timer": dev[0]["timer"], "tokens": tokens([a["usage"] for a in dev])},
    }


if __name__ == "__main__":
    dataset = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    learned_from(dataset)  # made-up questions only
    plan = plan_of(read(ROOT / "results" / "ledger.jsonl"), "documind/rewrite", dataset["id"], EXISTING)
    rows = [json.loads(x) for x in Path(sys.argv[2]).read_text(encoding="utf-8").split("\n") if x]
    if len(rows) != dataset["rows"]["dev"]:
        raise NotReady("these are not all the development questions of this data")
    env, out = Path(sys.argv[3]), Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    tried = {}
    for i, offer in enumerate(plan.body["candidates"], 1):
        url, key = COMPANIES[offer.get("via") or offer["provider"]]
        with httpx.Client(headers={"Authorization": f"Bearer {key_in(env, key)}"}, timeout=120) as client:
            tried[f"hosted-{i}"] = candidate(out, f"hosted-{i}", offer, lambda b, c=client, u=url: post(c, u, b), rows)  # type: ignore[misc]
        print(offer["model"], offer["provider"], tried[f"hosted-{i}"]["hosted"], flush=True)
    made = {"rung": EXISTING, "plan": plan.hash, "rehearsal": False, "dataset": dataset["id"], "candidates": tried}
    (out / "rung.json").write_text(json.dumps(made, indent=1) + "\n", encoding="utf-8")
