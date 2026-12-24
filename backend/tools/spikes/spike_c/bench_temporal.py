"""Does Temporal's single-binary server fit in the Space, and does a waiting workflow survive losing the server?"""

import asyncio
import json
import shutil
import subprocess
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import psutil
from temporalio import activity, workflow
from temporalio.client import Client
from temporalio.worker import UnsandboxedWorkflowRunner, Worker

folder = Path(tempfile.mkdtemp())
runs = folder / "activity-runs"


@activity.defn
def train(slice_id: str) -> str:
    with runs.open("a") as f:
        f.write(slice_id + "\n")
    return f"trained {slice_id}"


@workflow.defn
class Slice:
    def __init__(self) -> None:
        self.approved = False

    @workflow.signal
    def approve(self) -> None:
        self.approved = True

    @workflow.run
    async def run(self, slice_id: str) -> str:
        result = await workflow.execute_activity(train, slice_id, start_to_close_timeout=timedelta(seconds=20))
        await workflow.wait_condition(lambda: self.approved)
        return result + ", approved"


def server(db: Path) -> subprocess.Popen:
    command = [
        "temporal",
        "server",
        "start-dev",
        "--headless",
        "--ip",
        "127.0.0.1",
        "--db-filename",
        str(db),
        "--log-level",
        "error",
    ]
    return subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


async def connect() -> Client:
    for _ in range(300):
        try:
            return await Client.connect("127.0.0.1:7233")
        except RuntimeError:
            await asyncio.sleep(0.1)
    raise TimeoutError("the Temporal server did not start")


def worker(client: Client) -> Worker:
    from concurrent.futures import ThreadPoolExecutor

    return Worker(
        client,
        task_queue="q",
        workflows=[Slice],
        activities=[train],
        activity_executor=ThreadPoolExecutor(2),
        workflow_runner=UnsandboxedWorkflowRunner(),
    )


async def main() -> None:
    out = {}
    db = folder / "a.db"
    t = time.perf_counter()
    first = server(db)
    client = await connect()
    out["server_start_s"] = round(time.perf_counter() - t, 2)
    async with worker(client):
        t = time.perf_counter()
        await client.start_workflow(Slice.run, "rewrite", id="slice-rewrite", task_queue="q")
        while not runs.exists():
            await asyncio.sleep(0.01)
        out["first_activity_s"] = round(time.perf_counter() - t, 2)
        await asyncio.sleep(2)
        out["server_memory_mb"] = round(psutil.Process(first.pid).memory_info().rss / 1e6)
    first.kill()
    first.wait()
    for f in folder.glob("a.db*"):  # the snapshot the Space would restore after a restart
        shutil.copy(f, folder / f.name.replace("a.db", "b.db"))
    second = server(folder / "b.db")
    client = await connect()
    async with worker(client):
        handle = client.get_workflow_handle("slice-rewrite")
        await handle.signal(Slice.approve)
        out["result_after_restore"] = await asyncio.wait_for(handle.result(), 60)
    second.kill()
    out["activity_runs"] = len(runs.read_text().splitlines())
    out["survived"] = out["result_after_restore"] == "trained rewrite, approved" and out["activity_runs"] == 1
    print(json.dumps(out))


asyncio.run(main())
