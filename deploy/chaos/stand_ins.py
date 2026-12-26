"""Stands in for everything around Distill in the test cluster: the model provider, a student and the alert room.

It runs from Distill's own image, once per part. What it answers follows from the request alone, and the provider keeps
a list of what it answered to whom, so that the suite can compare that with what the customer got.

    POST /v1/chat/completions   a request says "ask <number>", and "please 429" to be refused
    GET  /v1/models             the students it has: every name that starts with "small-"
    POST /hook                  an alert
    GET  /told                  everything it answered or heard so far
    POST /be                    {"delay": seconds, "broken": name of a model}: how it behaves from now on
"""

import asyncio
import hashlib
import json
import os
import re
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

WHO, MODELS = os.environ["WHO"], os.environ.get("MODELS", "").split()
api = FastAPI()
be = {"delay": 0.1, "broken": ""}
NOTES = Path(os.environ.get("NOTES", os.devnull))  # outlives the pod: what a dead student said must still be known
told: list[dict] = [json.loads(line) for line in NOTES.read_text().splitlines()] if NOTES.is_file() else []


def keep(note: dict) -> None:
    with NOTES.open("a") as f:
        f.write(json.dumps(note) + "\n")


def reply(ask: str, model: str) -> dict:
    # what the rewriting tasks read; "pets" is what their must-pass case looks for
    text = json.dumps({"question": f"{WHO} read {ask}. What is the deposit for pets?", "asks_for_opinion": False})
    if be["broken"] == model:
        text = f"{WHO} is confused about {ask}"
    message = {"role": "assistant", "content": text}
    usage = {"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32}
    choice = {"index": 0, "message": message, "finish_reason": "stop"}
    about = {"id": f"{WHO}-{ask}", "object": "chat.completion", "created": 1, "model": model}
    return about | {"choices": [choice], "usage": usage}


@api.post("/v1/chat/completions")
async def answer(request: Request) -> Response:
    body = await request.json()
    text = str(body["messages"][-1]["content"])
    ask = found[0] if (found := re.findall(r"ask (\w+)", text)) else ""
    caller = request.client.host if request.client else ""
    note = {"ask": ask, "model": body["model"], "at": time.time(), "from": caller, "status": 0}
    told.append(note)  # the rest is noted once all of it has been sent
    delay = float(w[0]) if (w := re.findall(r"take ([\d.]+) s", text)) else be["delay"]
    await asyncio.sleep(delay)

    def done(status: int, sent: bytes) -> None:
        note.update(status=status, sha=hashlib.sha256(sent).hexdigest(), seconds=delay)
        keep(note)

    if refused := re.findall(r"please (4\d\d)", text):
        sent = json.dumps({"error": {"message": f"{WHO} refuses {ask}", "type": "refused", "code": None}}).encode()
        done(int(refused[0]), sent)
        return Response(sent, int(refused[0]), {"retry-after": "1", "content-type": "application/json"})
    if not body.get("stream"):
        sent = json.dumps(reply(ask, body["model"])).encode()
        done(200, sent)
        return Response(sent, 200, {"content-type": "application/json"})

    async def words():
        sent = b""
        for word in f"{WHO} streams an answer to {ask} , one word at a time .".split():
            chunk = {"choices": [{"index": 0, "delta": {"content": word + " "}, "finish_reason": None}]}
            sent += (piece := f"data: {json.dumps(chunk)}\n\n".encode())
            yield piece
            await asyncio.sleep(0.05)
        sent += (piece := b"data: [DONE]\n\n")
        done(200, sent)
        yield piece

    return StreamingResponse(words(), media_type="text/event-stream")


@api.get("/v1/models")
async def models() -> dict:
    return {"object": "list", "data": [{"id": m, "object": "model"} for m in MODELS]}


@api.post("/hook")
async def hook(request: Request) -> None:
    told.append({"alert": (await request.json())["text"]})
    keep(told[-1])


@api.get("/told")
async def what_was_told() -> JSONResponse:
    return JSONResponse(told)


@api.post("/be")
async def behave(request: Request) -> dict:
    be.update(await request.json())
    return be


if __name__ == "__main__":
    uvicorn.run(api, host="0.0.0.0", port=9000, access_log=False, timeout_keep_alive=75)  # noqa: S104
