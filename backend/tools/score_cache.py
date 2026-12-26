"""Score the part of the answer cache that compares wordings, by the bar in evals/bars/2026-12-26-phase4-l1-cache.json.
Run in GitHub Actions ("Cache score"), where the models fit.

    python tools/score_cache.py practice <model> <revision>    compares the guards with that model, on the practice half

Needs `sentence-transformers`, which is no dependency of this repo.
"""

from __future__ import annotations

import json
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any

from distill_evals.cache_pairs import fingerprint, half
from distill_evals.cache_score import report, threshold
from distill_gateway.wording import Wording, fits, read

Embed = Callable[[Sequence[str]], Any]
# for the looser guard: words that flip or move a meaning, besides numbers, units and names
MARKS = frozenset(
    "not no never without non nahi na mat bina नहीं न मत बिना who whom when where why how much many long far kab kahan "
    "kaun kaise kyun kitna kisne kis कब कहाँ कौन कैसे क्यों कितना किसे किसने more less most least maximum minimum above "
    "below under between than before after until since from to by first last next previous pehle baad se ko ne पहले बाद "
    "से को ने today yesterday tomorrow now kal aaj कल आज was did will had tha thi hoga था थी थे open close closed start "
    "end on off add remove accept reject buy sell raise lower include exclude paid unpaid my your his her their our i "
    "you all only every mera khula band खुला बंद".split()
)


def same_facts(a: Wording, b: Wording) -> bool:
    def marks(w: Wording) -> list[str]:
        return [word for word in w.words if word in MARKS]

    return (a.language, a.amounts, a.names, marks(a)) == (b.language, b.amounts, b.names, marks(b))


def load(model: str, revision: str) -> Embed:
    from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found, unused-ignore]

    loaded = SentenceTransformer(model, revision=revision, device="cpu")
    before = "query: " if "e5" in model else ""
    return lambda texts: loaded.encode([before + t for t in texts], normalize_embeddings=True, show_progress_bar=False)


def commit() -> str:
    git = ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    return subprocess.run(git, capture_output=True, text=True, check=True).stdout.strip()


def practice(model: str, revision: str) -> dict[str, Any]:
    pairs, embed = half("practice"), load(model, revision)
    texts = sorted({t for p in pairs for t in (p.cached, p.asked)})
    vectors = dict(zip(texts, embed(texts), strict=True))
    alike = [float(vectors[p.cached] @ vectors[p.asked]) for p in pairs]
    worded = {t: read(t) for t in texts}

    def allowed(guard: Callable[[Wording, Wording], bool]) -> list[bool]:
        both = [(worded[p.cached], worded[p.asked]) for p in pairs]
        return [a is not None and b is not None and guard(a, b) for a, b in both]

    guards = {"facts": allowed(same_facts), "words": allowed(fits), "nothing": [True] * len(pairs)}
    out: dict[str, Any] = {"model": model, "revision": revision, "speed": speed(embed, texts)}
    for name, ok in guards.items():
        at = threshold(pairs, alike, ok)
        hits = [f and at is not None and a >= at for f, a in zip(ok, alike, strict=True)]
        out[name] = {"threshold": at, "let_through_by_the_rules_alone": report(pairs, ok)} | {
            "at_it": report(pairs, hits)
        }
    in_order = allowed(lambda a, b: fits(a, b) and a.words == b.words)
    out["words, no model"] = report(pairs, in_order)
    out["pairs"] = [[p.kind, p.cached, p.asked, round(a, 4)] for p, a in zip(pairs, alike, strict=True)]
    return out


def speed(embed: Embed, texts: Sequence[str]) -> dict[str, Any]:
    """Milliseconds for one question at a time, which is how a request asks."""
    took = []
    for text in texts[:220]:
        started = time.perf_counter()
        embed([text])
        took.append((time.perf_counter() - started) * 1000)
    took = took[20:]  # the first ones warm it up
    p95 = statistics.quantiles(took, n=20)[-1]
    return {"p50_ms": round(statistics.median(took), 1), "p95_ms": round(p95, 1), "machine": platform.processor()}


if __name__ == "__main__":
    about = {"commit": commit(), "half": sys.argv[1], "pairs": fingerprint()}
    print(json.dumps(about | practice(*sys.argv[2:]), ensure_ascii=False, indent=1))
