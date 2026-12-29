"""The real gateway with its store, and a made-up model behind it. Says where they are, and ends when its input does.

The model's server also has a window for the tests: what it was asked, what is in the store, and what the Python SDK
would have said.
"""

import asyncio
import json
import socket
import sys
import tempfile
import threading
import time

import duckdb
import uvicorn
from distill_control.server import build
from distill_core.codes import Coder
from distill_core.events import Keep
from distill_gateway.capture import plain_id
from distill_gateway.config import App, Settings, key_digest
from distill_sdk import Distill
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

KEY, READER, CODES = "dk_test", "rk_test", b"k" * 32
FOLDER = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
DB = f"{FOLDER.name}/t.duckdb"
USAGE = {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14}

model = FastAPI()
seen = []


@model.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    seen.append({"headers": dict(request.headers), "body": body})
    last = body["messages"][-1]
    about = {"id": "chat-1", "created": 1, "model": body["model"]}
    if body.get("tools") and last["role"] != "tool":
        call = {"id": "call-1", "type": "function", "function": {"name": "look_up", "arguments": '{"page": 4}'}}
        said, why = {"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls"
    else:
        said, why = {"role": "assistant", "content": f"You said: {last['content']}"}, "stop"
    if not body.get("stream"):
        choices = [{"index": 0, "message": said, "finish_reason": why}]
        return about | {"object": "chat.completion", "choices": choices, "usage": USAGE}

    async def chunks():
        deltas = [{"role": "assistant", "content": ""}]
        if why == "stop":
            deltas += [{"content": word + " "} for word in said["content"].split()]
        else:
            deltas += [{"tool_calls": [{"index": 0} | said["tool_calls"][0]]}]
        for n, delta in enumerate([*deltas, {}]):
            choice = {"index": 0, "delta": delta, "finish_reason": why if n == len(deltas) else None}
            yield f"data: {json.dumps(about | {'object': 'chat.completion.chunk', 'choices': [choice]})}\n\n"
            await asyncio.sleep(0.02)
        yield f"data: {json.dumps(about | {'object': 'chat.completion.chunk', 'choices': [], 'usage': USAGE})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(chunks(), media_type="text/event-stream")


@model.post("/v1/responses")
async def responses(request: Request):
    body = await request.json()
    seen.append({"headers": dict(request.headers), "body": body})
    said = {"type": "output_text", "text": "Hello.", "annotations": []}
    message = {"type": "message", "id": "m1", "role": "assistant", "status": "completed", "content": [said]}
    usage = {"input_tokens": 9, "output_tokens": 5, "total_tokens": 14}
    about = {"id": "r1", "object": "response", "created_at": 1, "status": "completed", "model": body["model"]}
    return about | {"output": [message], "usage": usage}


@model.get("/window/asked")
async def asked():
    return seen


@model.get("/window/stored")
async def stored(run: str):
    """The calls of a run as they are in the store: with codes where the ids were."""
    with duckdb.connect(DB) as db:
        found = db.execute(
            """SELECT task, user_code, conversation_code, status, streamed, completed, endpoint,
                (SELECT list(source_code ORDER BY source_code) FROM sources s WHERE s.request_id = r.request_id),
                (SELECT count(*) FROM texts t WHERE t.request_id = r.request_id)
            FROM requests r WHERE run_id = ? ORDER BY started_at""",
            [run],
        ).fetchall()
        outcome = dict(db.execute("SELECT kind, value FROM outcomes WHERE run_id = ?", [run]).fetchall())
    names = ("task", "user", "conversation", "status", "streamed", "completed", "endpoint", "sources", "texts")
    calls = [dict(zip(names, row, strict=True)) for row in found]
    return {"calls": calls, "outcome": {kind: json.loads(value) for kind, value in outcome.items()}}


@model.get("/window/nameless")
async def nameless(since: float):
    with duckdb.connect(DB) as db:
        nobodys = "run_id IS NULL OR run_id[1:2] = 's_'"
        return db.execute(f"SELECT count(*) FROM requests WHERE started_at >= ? AND ({nobodys})", [since]).fetchone()[0]


@model.post("/window/codes")
async def codes(request: Request):
    return [Coder(CODES).code(kind, "t", plain_id(raw)) for kind, raw in await request.json()]


@model.post("/window/python")
async def python(request: Request):
    """The headers the Python SDK makes of each run. The body comes as text: it can have half an emoji in it."""
    distill = Distill("http://x", "dk")
    runs = [distill.run(r.pop("task"), **r) for r in json.loads(await request.body())]
    return JSONResponse([{k: v for k, v in run.headers.items() if k != "X-Distill-Run"} for run in runs])


def serve(app):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="error"))
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    return f"http://127.0.0.1:{port}", server, thread


def nobody(text):
    """Stands in for the name finder, which is a model of its own."""
    return []


model_url, *model_server = serve(model)
app = App("t", "a", f"{model_url}/v1", "upstream-key", Keep.CONTENT)
dead = App("t", "dead", "http://127.0.0.1:1/v1", "upstream-key", Keep.OFF)  # its provider can't be reached
settings = Settings({key_digest(KEY): app, key_digest("dk_dead"): dead}, CODES)
readers = Settings({key_digest(READER): App("t", "a", "", "")}, b"")
gateway_url, *gateway_server = serve(build(settings, DB, nobody, readers=readers))
print(json.dumps({"url": gateway_url, "key": KEY, "reader": READER, "model": model_url}), flush=True)
sys.stdin.read()
for server, thread in (gateway_server, model_server):
    server.should_exit = True
    thread.join(10)
FOLDER.cleanup()
