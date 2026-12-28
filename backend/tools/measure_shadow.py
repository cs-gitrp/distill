"""Does a shadow copy make anyone wait? Measures the registered bar S6.shadow_isolation.

    python tools/measure_shadow.py <out.json> [--pairs 20] [--requests 100] [--rate 2] [--no-names]

The prototype server, with its store and its scrubber, stands between a stand-in provider and a stand-in student. The
requests are rewrites, all kept as text, as DocuMind sends them. They come in turns: one where each gets a shadow copy,
and one with the very same requests, at the same moments, from a provider that takes exactly as long, without copies.
The order alternates and each turn waits until the one before is written, so a slow minute of the machine hits both.

The bar: the 95% interval of the difference in p95 time holds zero. A small test always passes that, so the width of
the interval is part of the result: it says how large a delay this test would have seen.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import uvicorn
from distill_control.apart import Apart
from distill_control.rollout import Rollout
from distill_control.routing import Route, Routes
from distill_control.server import build, scrubbing
from distill_control.stitchers import stitching
from distill_core.events import Keep
from distill_gateway.config import App, Settings, key_digest
from distill_gateway.students import Student
from distill_learning.rewrite import OPENING, READS
from fastapi import FastAPI, Request
from numpy.typing import NDArray

SERVER, STAND_INS, KEY = 8890, 8891, "dk_shadow"
STUDENT_TAKES_S = 0.5
SAID = (
    "What does the policy say about water damage in the basement?",
    "Damage from a burst pipe is covered up to 40,000 a year. Slow leaks are not, unless they were reported in time.",
    "And if Priya Raman from the office upstairs caused it?",
    "Then her insurer pays first. Write to claims@example.org within 14 days, with photos and the repair estimate.",
    "Does that also count for the furniture we stored there?",
    "Furniture is covered at its current value, not at what it cost. Items above 2,000 need a receipt or a photo.",
)
FOLLOW_UPS = (
    "why?",
    "and the second one?",
    "what if it was my fault?",
    "uska kya hoga?",
    "how long do I have for that?",
)
REPLY = {"question": "How long does one have to report water damage?", "asks_for_opinion": False}


def request(n: int) -> dict[str, Any]:
    r = random.Random(n)  # noqa: S311 (not for secrets)
    talk = "\n".join(f"{'user' if i % 2 == 0 else 'assistant'}: {s}" for i, s in enumerate(SAID[: r.choice((2, 4, 6))]))
    text = f"{OPENING}.\n\nConversation:\n{talk}\n\nLatest message: {r.choice(FOLLOW_UPS)}\n\nReturn ONLY JSON"
    # the stand-in provider reads how long it should take; around what a small model at a fast provider needs
    return {"model": "m", "messages": [{"role": "user", "content": text}], "takes": min(3.0, r.lognormvariate(-1, 0.4))}


def stand_ins() -> FastAPI:
    api = FastAPI()
    copies = 0

    async def reply(seconds: float) -> dict[str, Any]:
        await asyncio.sleep(seconds)
        said = {"role": "assistant", "content": json.dumps(REPLY)}
        return {"choices": [{"index": 0, "finish_reason": "stop", "message": said}], "usage": {"total_tokens": 400}}

    @api.post("/provider/chat/completions")
    async def provider(asked: Request) -> dict[str, Any]:
        return await reply((await asked.json())["takes"])

    @api.post("/student/chat/completions")
    async def student() -> dict[str, Any]:
        nonlocal copies
        copies += 1
        return await reply(STUDENT_TAKES_S)

    @api.get("/copies")
    async def count() -> int:
        return copies

    return api


def server(folder: str, with_names: bool) -> FastAPI:
    here = f"http://127.0.0.1:{STAND_INS}"
    app = App("documind", "web", f"{here}/provider", "k", Keep.CONTENT)
    route = Route(
        Rollout("shadowed", "stand-in", approval=None), Student("stand-in", f"{here}/student", "s"), OPENING, READS
    )
    settings = Settings(apps={key_digest(KEY): app}, code_key=b"k" * 32)
    routes = Routes({("documind", "web", "shadowed"): route})
    helper = sorter = None
    if with_names:  # as the real server does it
        helper = Apart(partial(scrubbing, settings.code_key))
        sorter = Apart(partial(stitching, settings.code_key), name="sorter")
    return build(settings, f"{folder}/traces.duckdb", routes=routes, helper=helper, sorter=sorter)


async def turn(http: httpx.AsyncClient, task: str, first: int, requests: int, rate: float) -> list[tuple[float, float]]:
    """For each request the whole wait, and the part of it that isn't the provider's, in ms."""

    async def one(i: int) -> tuple[float, float]:
        await asyncio.sleep(i / rate)
        headers = {
            "Authorization": f"Bearer {KEY}", "X-Distill-Capture": "content", "X-Distill-Task": task,
            "X-Distill-User": f"u{i % 7}", "X-Distill-Conversation": f"c{first + i}", "X-Distill-Sources": "d1",
        }  # fmt: skip
        body = request(first + i)
        t = time.perf_counter()
        r = await http.post(f"http://127.0.0.1:{SERVER}/v1/chat/completions", json=body, headers=headers)
        r.raise_for_status()
        ms = (time.perf_counter() - t) * 1000
        return ms, ms - body["takes"] * 1000

    events = requests * (2 if task == "shadowed" else 1)
    done = await stored(http) + events
    took = await asyncio.gather(*(one(i) for i in range(requests)))
    for _ in range(1200):
        if await stored(http) >= done:
            return list(took)
        await asyncio.sleep(0.5)
    raise SystemExit("ten minutes, and this turn is still not written")


async def stored(http: httpx.AsyncClient) -> int:
    """How many calls are done with, their texts too."""
    capture = (await http.get(f"http://127.0.0.1:{SERVER}/v1/health")).json()["capture"]
    return int(capture["written"] + capture["dropped"] + capture["failed"] - capture["texts_waiting"])


async def ready(http: httpx.AsyncClient, url: str) -> None:
    for _ in range(600):
        try:
            if (await http.get(url)).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(0.5)
    raise SystemExit(f"{url} never answered")


def compare(on: NDArray[np.float64], off: NDArray[np.float64], share: int, seed: int = 1) -> dict[str, Any]:
    """Difference of one percentile, with whole pairs of turns drawn again: requests of one turn share its luck."""
    rng, pairs = np.random.default_rng(seed), len(on)
    drawn = rng.integers(0, pairs, (4000, pairs))
    gaps = [float(np.percentile(on[d], share) - np.percentile(off[d], share)) for d in drawn]
    a, b = float(np.percentile(on, share)), float(np.percentile(off, share))
    low, high = np.percentile(gaps, (2.5, 97.5))
    return {
        "with_copies_ms": round(a, 2), "without_ms": round(b, 2), "difference_ms": round(a - b, 2),
        "ci95_ms": [round(float(low), 2), round(float(high), 2)],
    }  # fmt: skip


async def measure(pairs: int, requests: int, rate: float) -> dict[str, Any]:
    on: list[list[tuple[float, float]]] = []
    off: list[list[tuple[float, float]]] = []
    async with httpx.AsyncClient(timeout=60, limits=httpx.Limits(max_connections=200)) as http:
        await ready(http, f"http://127.0.0.1:{STAND_INS}/copies")
        await ready(http, f"http://127.0.0.1:{SERVER}/v1/health")
        await turn(http, "shadowed", 10_000_000, 20, rate)  # warm up
        before = (await http.get(f"http://127.0.0.1:{STAND_INS}/copies")).json()
        for i in range(pairs):
            for task in ("shadowed", "plain") if i % 2 == 0 else ("plain", "shadowed"):
                (on if task == "shadowed" else off).append(await turn(http, task, i * requests, requests, rate))
            print(f"pair {i + 1} of {pairs}", flush=True)
        copies = (await http.get(f"http://127.0.0.1:{STAND_INS}/copies")).json() - before
        capture = (await http.get(f"http://127.0.0.1:{SERVER}/v1/health")).json()["capture"]
    a, b = np.array(on), np.array(off)
    whole = compare(a[:, :, 0], b[:, :, 0], 95)
    low, high = whole["ci95_ms"]
    return {
        "requests": 2 * pairs * requests, "with_a_copy": pairs * requests, "copies_made": copies, "capture": capture,
        "p95": whole, "median": compare(a[:, :, 0], b[:, :, 0], 50),
        "p95_of_what_is_added": compare(a[:, :, 1], b[:, :, 1], 95),
        # copies that were skipped would make this test easier than the bar meant
        "passed": bool(low <= 0 <= high and copies >= 0.98 * pairs * requests),
    }  # fmt: skip


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("out", help="the result, or `stand-ins` or `server` for the two it starts itself")
    args.add_argument("folder", nargs="?", default="")
    args.add_argument("--pairs", type=int, default=20)
    args.add_argument("--requests", type=int, default=100, help="in a turn")
    args.add_argument("--rate", type=float, default=2.0, help="requests a second")
    args.add_argument(
        "--no-names", action="store_true", help="without the model that finds names, which is a 1 GB download"
    )
    a = args.parse_args()
    if a.out == "stand-ins":
        return uvicorn.run(stand_ins(), port=STAND_INS, log_level="error")
    if a.out == "server":
        return uvicorn.run(server(a.folder, not a.no_names), port=SERVER, log_level="error")
    with tempfile.TemporaryDirectory() as folder:
        more = ["--no-names"] if a.no_names else []
        running = [
            subprocess.Popen([sys.executable, __file__, *what]) for what in (["stand-ins"], ["server", folder, *more])
        ]
        try:
            found = asyncio.run(measure(a.pairs, a.requests, a.rate))
        finally:
            for p in running:
                p.terminate()
                p.wait()
    made = {
        "bar": "S6.shadow_isolation", "measured": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "requests_a_second": a.rate, "scrubbing_names": not a.no_names, "processors": os.cpu_count(), **found,
    }  # fmt: skip
    Path(a.out).write_text(json.dumps(made, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(made, indent=1))


if __name__ == "__main__":
    main()
