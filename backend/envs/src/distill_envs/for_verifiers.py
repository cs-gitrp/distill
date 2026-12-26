"""A practice for Prime Intellect's `verifiers` (written against 0.5.2, https://github.com/PrimeIntellect-ai/verifiers).

    # my_slice.py
    from distill_envs.for_verifiers import RecordedTaskset
    __all__ = ["RecordedTaskset"]
    def practice() -> Practice: ...

    vf-run my_slice --env.taskset.task.practice my_slice:practice

`verifiers` isn't a dependency: only whoever imports this module needs it. (Its version pins an older `openai` than this
workspace has, so it wants an environment of its own.)

Its tools live in a process of their own, one for each try, which has to make the practice itself. So a practice is
given as `"module:function"`. What was called travels back in the trace's state, and the reward is worked out from that
and the messages, not from what the model says it did.

There are no groups here, so a try the environment couldn't follow isn't compared with the others: it keeps what is
known of its marks, and `usable` says it is no evidence. Without any marks at all it is dropped.
"""

# mypy: disable-error-code="misc,untyped-decorator,import-not-found,import-untyped,no-any-unimported"

from __future__ import annotations

import asyncio
import importlib
import json
from collections.abc import Callable
from dataclasses import asdict
from functools import lru_cache
from typing import Any

import verifiers.v1 as vf

from distill_envs.episodes import Call, Episode, Message, text_of
from distill_envs.practice import Practice, graded
from distill_envs.replay import Kind
from distill_envs.rewards import Score
from distill_envs.session import Answered, Attempt, Level, Session, Standing


@lru_cache(maxsize=4)
def practice(where: str) -> Practice:
    """The practice a `"module:function"` makes, once in a process."""
    module, _, name = where.partition(":")
    if not name:
        raise ValueError("set env.taskset.task.practice to 'module:function'")
    made = getattr(importlib.import_module(module), name)()
    if not isinstance(made, Practice):
        raise TypeError(f"{where} doesn't return a Practice")
    return made


class RecordedData(vf.TaskData):
    episode: str


class Seen(vf.State):
    """What the session of this try knows, as JSON: an `Attempt` without its answer. Empty before the first call."""

    attempt: str = ""


class ToolsConfig(vf.ToolsetConfig):
    practice: str = ""


class RecordedTools(vf.Toolset[ToolsConfig, Seen]):
    TOOL_PREFIX = None  # the model sees the names the app uses

    async def setup_task(self, task: RecordedData) -> None:
        self._session: Session = practice(self.config.practice).session(task.episode)
        self._one = asyncio.Lock()  # the state is written as a whole, so two calls at once would lose one

    def register(self, mcp: Any) -> None:
        """Offer the tools as the app declares them. Registered as Python functions they would get declarations made
        from those, and arguments that don't fit would never reach the session, which has to count them."""
        from mcp.types import CallToolResult, TextContent, Tool

        nothing = {"type": "object"}
        tools = [
            Tool(name=f["name"], description=f.get("description"), input_schema=f.get("parameters") or nothing)
            for f in (t["function"] for t in self._session.episode.tools)
        ]

        async def list_tools() -> list[Any]:
            return tools

        async def call_tool(name: str, arguments: dict[str, Any], context: Any = None) -> Any:
            async with self._one:
                result = await self._with_state(self._answer)(name, arguments)
            return CallToolResult(content=[TextContent(type="text", text=result)])

        mcp.list_tools, mcp.call_tool = list_tools, call_tool

    def _answer(self, name: str, arguments: dict[str, Any]) -> str:
        result = self._session.call(name, json.dumps(arguments, ensure_ascii=False))
        self.state.attempt = json.dumps(asdict(self._session.attempt("")))  # in ASCII: half an emoji can't be sent
        return result


class RecordedTaskConfig(vf.TaskConfig):
    practice: str = ""
    """Which practice, as "module:function"."""
    tools: ToolsConfig = ToolsConfig()


class RecordedTask(vf.Task[RecordedData, Seen, RecordedTaskConfig]):
    @classmethod
    def toolsets(cls, config: RecordedTaskConfig) -> list[vf.Toolset]:
        return [RecordedTools(config.tools.model_copy(update={"practice": config.practice}))]

    async def finalize(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        """Grade, and keep how it came about with the trace: its state isn't saved."""
        score = self._score(trace)
        trace.info["distill"] = asdict(score)
        if score.total is None:
            trace.drop(score.why)

    @vf.reward
    async def distill(self, trace: vf.Trace) -> float | None:
        total: float | None = trace.info["distill"]["total"]
        return total

    @vf.metric
    async def distill_parts(self, trace: vf.Trace) -> dict[str, float]:
        score = trace.info["distill"]
        parts = {f"part/{name}": value for name, value in score["parts"].items() if value is not None}
        return {**parts, f"level/{score['level'] or 'no tools'}": 1.0, "usable": float(score["usable"])}

    def _score(self, trace: vf.Trace) -> Score:
        p = practice(self.config.practice)
        e = p.episode(self.data.episode)
        turns = [
            (m.content or "", [Call(c.name, c.arguments or "{}") for c in m.tool_calls or ()])
            for m in trace.assistant_messages
        ]
        return graded(p, e, _attempt(trace.state.attempt) or _untouched(p, e), turns)


def _attempt(written: str) -> Attempt | None:
    if not written:
        return None
    a = json.loads(written)
    made = tuple(
        Answered(**{**x, "call": Call(**x["call"]), "level": Level(x["level"]), "kind": Kind(x["kind"])})
        for x in a["made"]
    )
    return Attempt(made, a["answer"], a["letters"], Standing(**a["standing"]) if a["standing"] else None)


def _untouched(p: Practice, e: Episode) -> Attempt:
    session = p.session(e.id)
    try:
        return session.attempt("")
    finally:
        session.close()


class RecordedConfig(vf.TasksetConfig):
    task: RecordedTaskConfig = RecordedTaskConfig()


class RecordedTaskset(vf.Taskset[RecordedTask, RecordedConfig]):
    def load(self) -> list[RecordedTask]:
        found = practice(self.config.task.practice).episodes
        return [RecordedTask(RecordedData(id=e.id, episode=e.id, prompt=_prompt(e)), self.config.task) for e in found]


def _prompt(e: Episode) -> list[Any]:
    if e.app != "tools":
        raise ValueError(f"{e.id}: the app behind this run ({e.app}) writes the model a new prompt after each step")
    make: dict[str, Callable[[Message], Any]] = {
        "system": lambda m: vf.SystemMessage(content=text_of(m)),
        "developer": lambda m: vf.SystemMessage(content=text_of(m)),
        "user": lambda m: vf.UserMessage(content=text_of(m)),
        "tool": lambda m: vf.ToolMessage(tool_call_id=m["tool_call_id"], content=text_of(m)),
        "assistant": lambda m: vf.AssistantMessage(
            content=text_of(m) or None,
            tool_calls=[
                vf.ToolCall(id=c["id"], name=c["function"]["name"], arguments=c["function"].get("arguments") or "{}")
                for c in m.get("tool_calls") or ()
            ]
            or None,
        ),
    }
    return [make[m["role"]](m) for m in e.opening]


__all__ = ["RecordedTaskset"]

if __name__ == "__main__":
    RecordedTools.run()
