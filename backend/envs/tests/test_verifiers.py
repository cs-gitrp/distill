"""A real run of `verifiers` with a script for a model. Runs where it is installed: `.github/workflows/envs.yml`."""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("verifiers.v1")

from aiohttp import web
from verifiers.v1.cli.run import run_episodes
from verifiers.v1.configs.cli.run import RunnerConfig
from verifiers.v1.dialects.chat import ChatDialect

HERE = str(Path(__file__).parent)
sys.path.insert(0, HERE)
os.environ["PYTHONPATH"] = HERE  # the tool servers are processes of their own

from practice_for_tests import practice  # noqa: E402

EPISODES = {e.opening[-1]["content"]: e for e in practice().episodes}


def next_message(body):
    """The student called `teacher` does what was recorded, `lazy` says "Done." and `wild` calls what it shouldn't."""
    (question,) = (m["content"] for m in body["messages"] if m["role"] == "user")
    e, turn = EPISODES[question], sum(m["role"] == "assistant" for m in body["messages"])
    if body["model"] == "wild" and turn == 0:
        calls = [("convert", {"amount": "five", "to": "USD"}), ("get_order", {"order_id": "C-9999"})]
    elif body["model"] == "teacher" and turn < len(e.steps):
        calls = [(c.name, json.loads(c.arguments)) for c in e.steps[turn].calls]
    else:
        return {"role": "assistant", "content": e.answer if body["model"] == "teacher" else "Done."}
    made = [
        {"id": f"c{turn}{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(a)}}
        for n, (name, a) in enumerate(calls)
    ]
    return {"role": "assistant", "content": None, "tool_calls": made}


async def run(student, folder):
    offered = []

    async def answer(request):
        body = await request.json()
        offered.append(body.get("tools"))
        message = next_message(body)
        why = "tool_calls" if message.get("tool_calls") else "stop"
        raw = {
            "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "message": message, "finish_reason": why}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }  # fmt: skip
        dialect = ChatDialect()
        if not dialect.streaming(body, request.path):
            return web.json_response(raw)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for event in dialect.stream_events(raw):
            await response.write(event)
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/{tail:.*}", answer)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    config = RunnerConfig(
        env={
            "taskset": {"id": "practice_for_tests", "task": {"practice": "practice_for_tests:practice"}},
            "agent": {"harness": {"id": "null"}, "runtime": {"type": "subprocess"}, "max_turns": 10},
        },
        model=student,
        client={"base_url": f"http://127.0.0.1:{port}/v1", "api_key_var": "NO_KEY"},
        max_concurrent=3,
        output_dir=folder,
    )
    try:
        episodes = await run_episodes(config)
    finally:
        await runner.cleanup()
    return [t for e in episodes for t in e.traces], offered


def test_the_teacher_gets_full_marks_and_the_others_do_not(tmp_path):
    traces, offered = asyncio.run(run("teacher", tmp_path / "teacher"))
    assert len(traces) == len(EPISODES)
    assert [(t.reward, [e.message for e in t.errors]) for t in traces] == [(1.0, [])] * len(traces)
    assert all(t.metrics["level/F1"] == t.metrics["usable"] == t.metrics["part/tool_args"] == 1 for t in traces)
    declared = {x["function"]["name"]: x["function"] for x in json.loads(json.dumps(made_up_tools()))}
    for tool in offered[0]:
        shown, real = tool["function"], declared[tool["function"]["name"]]
        assert (shown["description"], shown["parameters"]) == (real["description"], real["parameters"])
    assert {t["function"]["name"] for t in offered[0]} == set(declared)


def test_a_try_that_did_nothing_or_left_the_map_is_marked_as_that(tmp_path):
    lazy, _ = asyncio.run(run("lazy", tmp_path / "lazy"))
    assert {t.reward for t in lazy} == {0.0}
    wild, _ = asyncio.run(run("wild", tmp_path / "wild"))
    assert all(t.reward < 0.5 for t in wild)
    assert all(t.metrics["usable"] == 0 and t.metrics["level/F4"] == 1 for t in wild)
    saved = wild[0].info["distill"]
    assert "could not be answered" in saved["why"]


def made_up_tools():
    return next(iter(EPISODES.values())).tools
