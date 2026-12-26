"""Score the part of the answer cache that takes differently worded questions for the same one. The bar is in
evals/bars/2026-12-26-phase4-l1-cache.json. Run in GitHub Actions ("Cache score").

    python tools/score_cache.py practice    as often as needed, while the rules are being written
    python tools/score_cache.py test        what evals/cache/chosen.json names, and only if it is still what it was
    python tools/score_cache.py second      the same for evals/cache/second, which nobody who wrote the rules has read

No embedding model is asked. The two we compared, and why neither is used: results/2026-12-26-l1-cache-practice.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from distill_core.codes import Coder
from distill_core.events import Keep, Links
from distill_evals.cache_pairs import FOLDER, Pair, fingerprint, half, second
from distill_evals.cache_score import answer, report
from distill_gateway import wording
from distill_gateway.cache import Cache, Question
from distill_gateway.config import App, Reuse

APP = App("t", "web", "http://up/v1", "", reuse={"faq": Reuse(reworded=True)})
SAID = {"x-distill-user": "u", "x-distill-conversation": "c", "x-distill-sources": "none"}
CHOICE = {"index": 0, "message": {"role": "assistant", "content": "An answer."}, "finish_reason": "stop"}
REPLY = json.dumps({"choices": [CHOICE], "usage": {"total_tokens": 1}}).encode()


def body(question: str, before: str = "Answer briefly.") -> bytes:
    messages = [{"role": "system", "content": before}, {"role": "user", "content": question}]
    return json.dumps({"model": "m", "messages": messages}).encode()


def ask(cache: Cache, request: bytes) -> Question | None:
    return cache.ask(APP, "faq", SAID, Keep.METADATA, Links("u", "c"), request, 0.0)


def shares(pair: Pair) -> bool:
    """The gateway's own cache: one question is answered and kept, then the same person asks the other one."""
    cache = Cache(Coder(b"k" * 32))
    first, second = ask(cache, body(pair.cached)), ask(cache, body(pair.asked))
    if first is None or second is None:
        raise ValueError(f"the cache does not take {pair}")
    cache.keep(first, REPLY, False, bool)
    return cache.find(second) is not None


def rules() -> str:
    """Which rules these are, however a checkout ends its lines."""
    return f"sha256:{hashlib.sha256(Path(wording.__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest()}"


def chosen(folder: Path | None = None) -> dict[str, Any]:
    """What was written down before the pairs were scored. Other rules would need pairs nobody has seen."""
    folder = folder or FOLDER
    choice: dict[str, Any] = json.loads((folder / "chosen.json").read_text(encoding="utf-8"))
    if (choice["rules"], choice["pairs"]) != (rules(), fingerprint(folder)):
        sys.exit("The rules or the pairs are not the chosen ones any more. These pairs are not for them.")
    return choice


def added_ms(before: str) -> dict[str, float]:
    """What the cache costs a request it has no answer for, which is what everybody pays."""
    cache, took = Cache(Coder(b"k" * 32)), []
    for request in [body(f"How do I cancel order {n}?", before) for n in range(2_200)]:
        started = time.perf_counter()
        if question := ask(cache, request):
            cache.find(question)
        took.append((time.perf_counter() - started) * 1000)
    took = took[200:]  # the first ones warm it up
    return {"p50": round(statistics.median(took), 3), "p99": round(statistics.quantiles(took, n=100)[-1], 3)}


def keep_ms(pieces: int) -> float:
    """Reading a streamed answer once it is over. Its caller has every word by then."""
    chunk = {"id": "x" * 40, "object": "chat.completion.chunk", "created": 1, "model": "m" * 20}
    said = [chunk | {"choices": [{"index": 0, "delta": {"content": " word"}, "finish_reason": None}]}] * pieces
    said.append(chunk | {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    reply = b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in said) + b"data: [DONE]\n\n"
    cache, took = Cache(Coder(b"k" * 32)), []
    for n in range(50):
        question = ask(cache, body(f"How do I cancel order {n}?"))
        started = time.perf_counter()
        if question:
            cache.keep(question, reply, True, bool)
        took.append((time.perf_counter() - started) * 1000)
    return round(statistics.median(took), 2)


def commit() -> str:
    git = ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    return subprocess.run(git, capture_output=True, text=True, check=True).stdout.strip()


if __name__ == "__main__":
    name, folder = sys.argv[1], FOLDER / "second" if sys.argv[1] == "second" else FOLDER
    choice = chosen(folder) if name != "practice" else None
    pairs, unsettled = second() if name == "second" else (half(name), None)
    score = report(pairs, [shares(p) for p in pairs])
    out: dict[str, Any] = {"commit": commit(), "half": name, "pairs": fingerprint(folder), "rules": rules()}
    if unsettled is not None:
        out["left_out_because_two_readers_disagree"] = unsettled
    if choice:
        out["choice"] = choice["choice"]
        out["answer"] = answer(score["false_hit_share"], score["false_hit_share_95_upper"])
    out["score"] = score
    sizes = {"1 KB before the question": "x" * 1_000, "90 KB before the question": "x" * 90_000}
    out["a_look_that_finds_nothing_ms"] = {size: added_ms(before) for size, before in sizes.items()}
    out["keeping_a_streamed_answer_ms"] = {f"{n} pieces": keep_ms(n) for n in (100, 1_000)}
    out["machine"] = {"processors": os.cpu_count(), "system": sys.platform}
    print(json.dumps(out, ensure_ascii=False, indent=1))
