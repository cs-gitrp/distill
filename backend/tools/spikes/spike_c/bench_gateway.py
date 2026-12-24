"""Time the gateway adds: the same requests to a fake provider with a fixed 20 ms delay, direct and through it."""

import asyncio
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

import httpx

BODY = json.dumps({"model": "m", "messages": [{"role": "user", "content": "word " * 400}]}).encode()
SERVERS = """
import asyncio, os
from fastapi import FastAPI, Request
from fastapi.responses import Response
from distill_core.store import TraceStore
from distill_gateway.app import create_app
from distill_gateway.config import from_env
fake = FastAPI()
@fake.post("/v1/chat/completions")
async def reply(request: Request):
    await request.body()
    await asyncio.sleep(0.02)
    return Response(b'{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":400,"completion_tokens":1}}', media_type="application/json")
gateway = create_app(from_env(os.environ), TraceStore(os.environ["STORE"])) if "STORE" in os.environ else None
"""


async def load(url: str, n: int, at_once: int, headers: dict) -> list[float]:
    took: list[float] = []
    left = iter(range(n))
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=at_once)) as http:

        async def lane() -> None:
            for _ in left:
                t = time.perf_counter()
                r = await http.post(url, content=BODY, headers=headers)
                r.raise_for_status()
                took.append((time.perf_counter() - t) * 1000)

        await asyncio.gather(*(lane() for _ in range(at_once)))
    return took


def summary(ms: list[float]) -> dict:
    q = statistics.quantiles(ms, n=100)
    return {"p50": round(q[49], 2), "p95": round(q[94], 2), "p99": round(q[98], 2)}


async def main() -> None:
    folder = tempfile.mkdtemp()
    with open(f"{folder}/servers.py", "w") as f:
        f.write(SERVERS)
    apps = [
        {"tenant": "t", "name": "a", "key_env": "K", "upstream": "http://127.0.0.1:9101/v1", "upstream_key_env": "U"}
    ]
    env = {**os.environ, "K": "dk", "U": "up", "DISTILL_CODE_KEY": "c" * 32, "DISTILL_APPS": json.dumps(apps)}
    base = [sys.executable, "-m", "uvicorn", "--app-dir", folder, "--log-level", "error", "--port"]
    fake = subprocess.Popen([*base, "9101", "servers:fake"], env=env)
    gateway = subprocess.Popen([*base, "9102", "servers:gateway"], env={**env, "STORE": f"{folder}/t.duckdb"})
    try:
        for port in (9101, 9102):
            for _ in range(300):
                try:
                    httpx.get(f"http://127.0.0.1:{port}/v1/health")
                    break
                except httpx.HTTPError:
                    await asyncio.sleep(0.1)
        headers = {"Authorization": "Bearer dk", "Content-Type": "application/json", "X-Distill-Task": "rewrite"}
        urls = {
            "direct": "http://127.0.0.1:9101/v1/chat/completions",
            "gateway": "http://127.0.0.1:9102/v1/chat/completions",
        }
        out = {"provider_delay_ms": 20}
        for at_once, n in ((1, 300), (10, 1500)):
            ms: dict[str, list[float]] = {"direct": [], "gateway": []}
            for _ in range(3):  # alternate, so a noisy neighbour hits both
                for name, url in urls.items():
                    ms[name] += await load(url, n // 3, at_once, headers)
            row = {name: summary(v) for name, v in ms.items()}
            row["added"] = {q: round(row["gateway"][q] - row["direct"][q], 2) for q in ("p50", "p95", "p99")}
            out[f"{at_once}_at_once"] = {"n": n, **row}
        await asyncio.sleep(1)
        out["capture"] = httpx.get("http://127.0.0.1:9102/v1/health").json()["capture"]
        print(json.dumps(out))
    finally:
        fake.kill()
        gateway.kill()


asyncio.run(main())
