"""How many records a second the recorder manages when it has the store and a processor to itself: no requests, no HTTP.

    python writer.py <folder for stores>

Runs in Distill's own image, on the store's disk. First a pile of records is written as fast as it goes. Then records
come at steady rates for a minute each, and the line of those that wait is looked at every second. It counts as growing
when its shortest in every ten seconds is longer than in the ten before, or when more than a second's records wait at
the end. Then the faster rates aren't tried any more, nor when this script itself can't make the records fast enough: it
makes them in the process that writes them, as the gateway does. Each rate has a store of its own: the disk is small,
and one that is full is another situation.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from itertools import pairwise
from pathlib import Path
from typing import Any

from distill_control.stitchers import Stitchers
from distill_core.events import CaptureEvent, Keep, Links
from distill_core.store import CountsFirst, TraceStore
from distill_gateway.capture import Capture
from distill_learning.stitch import Stitching

PILE, RATES, SECONDS = 50_000, (500, 1000, 2000, 4000, 6000, 8000, 10_000), 60
USAGE = b'word word"}}],"usage":{"prompt_tokens":1000,"completion_tokens":100,"total_tokens":1100}}'


def record(n: int) -> CaptureEvent:
    """What the gateway hands over for a call of which only counts are kept."""
    links = Links(user=f"{n % 500:032x}", conversation=uuid.uuid4().hex)
    return CaptureEvent(
        request_id=uuid.uuid4().hex, tenant="shop", app="web", at=time.time(), endpoint="chat/completions", model="big",
        route="original", status=200, streamed=False, completed=True, total_ms=53.1, upstream_ms=51.2, overhead_ms=0.9,
        first_byte_ms=52.0, keep=Keep.METADATA, links=links, usage_tail=USAGE, host="provider.world.svc",
    )  # fmt: skip


def grows(line: list[int], rate: int) -> bool:
    shortest = [min(line[i : i + 10]) for i in range(0, len(line) - 9, 10)]
    return len(shortest) > 1 and (all(a < b for a, b in pairwise(shortest)) or shortest[-1] > rate)


async def all_written(capture: Capture) -> None:
    while capture.stats()["waiting"]:  # noqa: ASYNC110 - it has nothing that would tell us
        await asyncio.sleep(0.05)


@asynccontextmanager
async def recorder(folder: Path) -> AsyncIterator[Capture]:
    """One that has a new store and begins with what has been put into it."""
    with tempfile.TemporaryDirectory(dir=folder) as own:
        store = TraceStore(Path(own, "traces.duckdb"))
        capture = Capture(Stitching(CountsFirst(store), Stitchers(os.urandom(32)).run_for), 10**9)
        yield capture
        await capture.stop()
        store.close()
        if capture.failed or capture.dropped:
            raise RuntimeError(f"{capture.failed + capture.dropped} records were lost")


async def steady(folder: Path, rate: int) -> dict[str, Any]:
    async with recorder(folder) as capture:
        await capture.start()
        began, sent, line, busy = time.monotonic(), 0, list[int](), time.process_time()
        while (gone := time.monotonic() - began) < SECONDS:
            while sent < gone * rate and time.monotonic() - began < gone + 0.05:  # and now it is the writer's turn
                capture.put(record(sent))
                sent += 1
            if len(line) < int(gone):
                line.append(capture.stats()["waiting"])
            await asyncio.sleep(0.01)
        took, written, busy = time.monotonic() - began, capture.written, time.process_time() - busy
    return {
        "records_a_second": rate, "came": sent, "written_a_second": round(written / took), "line_every_5_s": line[::5],
        "grows": grows(line, rate), "processors_busy": round(busy / took, 2),
    }  # fmt: skip


async def pile(folder: Path) -> dict[str, Any]:
    async with recorder(folder) as capture:
        for n in range(PILE):
            capture.put(record(n))
        began, busy = time.monotonic(), time.process_time()
        await capture.start()
        while capture.stats()["waiting"]:  # noqa: ASYNC110 - it has nothing that would tell us
            await asyncio.sleep(0.05)
        took = time.monotonic() - began
        busy = time.process_time() - busy
    return {"written_a_second_from_a_pile": round(PILE / took), "processors_busy": round(busy / took, 2)}


async def main(folder: Path) -> dict[str, Any]:
    about, found = await pile(folder), list[dict[str, Any]]()
    for rate in RATES:
        found.append(await steady(folder, rate))
        print(json.dumps(found[-1]), file=sys.stderr, flush=True)
        if found[-1]["grows"] or found[-1]["came"] < 0.98 * rate * SECONDS:
            break
    grew = next((f["records_a_second"] for f in found if f["grows"]), None)
    return about | {"its_line_grows_from": grew, "rates": found}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(main(Path(sys.argv[1])))))
