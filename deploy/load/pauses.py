"""Why do some requests wait, when the server has time to spare? One server, without a cluster, and a thread beside it
that notes what everybody was doing whenever the event loop stood still.

    python pauses.py <result.json> <folder for stores> [requests a second] [seconds]

Runs in Distill's own image, with the provider and the callers beside it. Each suspect is switched by itself (SWITCHES),
all on the same machine one after the other, so that what changes is the switch and not the machine.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
PROVIDER, SERVER = 9000, 9080
LONG_S = 0.015  # a loop that hasn't turned for so long
SWITCHES = ("", "no store", "import", "one duckdb thread", "gather", "gc", "switch", "")


def switch(name: str) -> None:
    """Before the server starts, in its process."""
    import duckdb
    from distill_core import store
    from distill_gateway import capture

    if name == "no store":
        del os.environ["DISTILL_DB"]
    elif name == "import":
        sys.modules["sniffio"] = None  # type: ignore[assignment]  # not there, and Python knows without looking
    elif name == "one duckdb thread":
        connect = store.TraceStore._connect

        def with_one(self: store.TraceStore, path: str) -> duckdb.DuckDBPyConnection:
            db = connect(self, path)
            db.execute("SET threads = 1")
            return db

        store.TraceStore._connect = with_one  # type: ignore[method-assign]
    elif name == "gather":
        flush = capture.Capture._flush

        async def later(self: capture.Capture) -> None:
            await asyncio.sleep(0.05)
            await flush(self)

        capture.Capture._flush = later  # type: ignore[method-assign]
    elif name == "gc":
        gc.disable()
    elif name == "switch":
        sys.setswitchinterval(0.0005)


async def serve(seconds: float, name: str) -> dict[str, Any]:
    switch(name)
    import uvicorn
    from distill_control.server import from_environment

    beat, pauses, collected, began_at = [time.perf_counter()], list[dict[str, Any]](), list[tuple[int, float]](), [0.0]

    def on_gc(phase: str, info: dict[str, int]) -> None:
        if phase == "start":
            began_at[0] = time.perf_counter()
        else:
            collected.append((info["generation"], time.perf_counter() - began_at[0]))

    def watch() -> None:
        while True:
            time.sleep(0.003)
            since = beat[0]
            if time.perf_counter() - since < LONG_S:
                continue
            names, doing = {t.ident: t.name for t in threading.enumerate()}, dict[str, list[str]]()
            for ident, frame in sys._current_frames().items():
                lines = [
                    f"{f.f_code.co_name} ({Path(f.f_code.co_filename).name}:{n})"
                    for f, n in traceback.walk_stack(frame)
                ]
                if ident != threading.get_ident() and not lines[0].startswith(("_worker", "wait ")):
                    doing[names.get(ident, "?")] = lines[:6]
            while beat[0] == since:
                time.sleep(0.001)
            pauses.append({"ms": round(1000 * (time.perf_counter() - since)), "doing": doing})

    async def tick() -> None:
        while True:
            beat[0] = time.perf_counter()
            await asyncio.sleep(0.002)

    gc.callbacks.append(on_gc)
    app = from_environment()
    server = uvicorn.Server(
        uvicorn.Config(app, port=SERVER, access_log=False, timeout_keep_alive=75, log_level="error")
    )

    async def end() -> None:
        await asyncio.sleep(seconds)
        server.should_exit = True

    jobs = [asyncio.create_task(end())]
    threading.Timer(4, threading.Thread(target=watch, daemon=True).start).start()  # starting up is none of it
    jobs.append(asyncio.create_task(tick()))
    await server.serve()
    gcs = {g: [d for of, d in collected if of == g] for g in range(3)}
    return {
        "pauses": len(pauses),
        "pauses_ms": sum(p["ms"] for p in pauses),
        "longest": sorted(pauses, key=lambda p: -p["ms"])[:15],
        "gc_runs_and_longest_ms": {g: [len(d), round(1000 * max(d, default=0.0), 1)] for g, d in gcs.items()},
        "processor_s": round(time.process_time(), 2),
    }


def at(took: list[float], share: float) -> float:
    return sorted(took)[min(len(took) - 1, int(share * len(took)))] if took else 0.0


async def call(rate: float, seconds: float, takes: float) -> dict[str, Any]:
    """By the clock, as k6 does, each with a connection of its own, as the front does. One in five goes straight."""
    text = f"take {takes} s. " + "How long does one have to report water damage in the basement? " * 64
    body = json.dumps({"model": "big", "messages": [{"role": "user", "content": text}]}).encode()
    took: dict[int, list[float]] = {PROVIDER: [], SERVER: []}
    failed = 0

    async def one(port: int, n: int, counts: bool) -> None:
        nonlocal failed
        began = time.perf_counter()
        head = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer one-key\r\nConnection: close\r\n"
        head += f"X-Distill-User: u{n % 500}\r\nX-Distill-Conversation: c{n}\r\nX-Distill-Sources: none\r\n"
        head += f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        try:
            reading, writing = await asyncio.open_connection("127.0.0.1", port)
            writing.write(head.encode() + body)
            first = (await reading.readuntil(b"\r\n\r\n")).lower()
            if b"content-length" in first:
                await reading.readexactly(int(first.partition(b"content-length:")[2].split(b"\r\n")[0]))
            else:
                await reading.readuntil(b"0\r\n\r\n")
            writing.close()
            if b" 200 " not in first[:20]:
                raise OSError
        except (OSError, EOFError):
            failed += 1
        else:
            if counts:
                took[port].append(1000 * (time.perf_counter() - began))

    for port in (PROVIDER, SERVER):
        while True:
            try:
                (await asyncio.open_connection("127.0.0.1", port))[1].close()
                break
            except OSError:
                await asyncio.sleep(0.1)
    calls, began, n = set[asyncio.Task[None]](), time.perf_counter(), 0
    while (gone := time.perf_counter() - began) < seconds:
        while n < gone * rate * 1.25:
            calls.add(t := asyncio.create_task(one(SERVER if n % 5 else PROVIDER, n, gone > 8)))
            t.add_done_callback(calls.discard)
            n += 1
        await asyncio.sleep(0.001)
    await asyncio.gather(*calls)
    return {"failed": failed, "n": len(took[SERVER])} | {
        f"added_p{round(100 * p)}": round(at(took[SERVER], p) - at(took[PROVIDER], p), 2) for p in (0.5, 0.95, 0.99)
    }


def one_run(folder: Path, name: str, rate: float, seconds: float, takes: float) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(dir=folder) as store:
        app = {"tenant": "shop", "name": "web", "upstream": f"http://127.0.0.1:{PROVIDER}/v1"}
        app |= {"key_env": "ONE", "upstream_key_env": "TWO"}
        env = os.environ | {"DISTILL_APPS": json.dumps([app]), "ONE": "one-key", "TWO": "two-key"}
        env |= {"DISTILL_CODE_KEY": "c" * 32, "DISTILL_DB": f"{store}/traces.duckdb"}
        ours = Path(store, "pauses.json")
        provider = subprocess.Popen([sys.executable, str(HERE / "provider.py")], env=env)
        server = subprocess.Popen(
            [sys.executable, __file__, "serve", str(ours), str(seconds + takes + 8), name], env=env
        )
        try:
            found = asyncio.run(call(rate, seconds, takes))
            server.wait(120)
        finally:
            provider.kill()
            server.kill()
        what = {"switched": name or "nothing", "requests_a_second": rate, "the_model_takes_s": takes}
        return what | found | json.loads(ours.read_text())


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        made = asyncio.run(serve(float(sys.argv[3]), sys.argv[4]))
        Path(sys.argv[2]).write_text(json.dumps(made))
        sys.exit()
    out, folder, *more = sys.argv[1:]
    rate, seconds = (float(x) for x in [*more, *("200", "45")[len(more) :]])
    found = []
    for name in SWITCHES:
        found.append(one_run(Path(folder), name, rate, seconds, 0.05))
        print(json.dumps({k: v for k, v in found[-1].items() if k != "longest"}), flush=True)
    Path(out).write_text(json.dumps({"about": __doc__, "runs": found}, indent=1))
