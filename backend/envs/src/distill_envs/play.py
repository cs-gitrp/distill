"""Lets any model go through an episode: for checks, for comparing models, and for the made-up students of the tests.

Trainers bring a loop of their own (`for_trl`, `for_verifiers`). This one also knows apps that call their tools
themselves and never tell the model there are any.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any, Protocol

from distill_envs import documind
from distill_envs.episodes import Call, Episode, Message, calls_of, sent, text_of
from distill_envs.session import Attempt, Session, Tools

Model = Callable[[list[Message], Sequence[dict[str, Any]]], Message]  # the messages and tools in, its message out
TURNS = 12


class App(Protocol):
    """What stands between a model and its tools."""

    def wanted(self, e: Episode, messages: list[Message], reply: Message) -> Sequence[Call]:
        """The calls a reply to these messages leads to. None at all: it is the final answer."""

    def then(self, e: Episode, messages: list[Message], reply: Message, results: Sequence[str]) -> list[Message]:
        """What the model is sent next."""


class Loop:
    """The usual agent: the model names its calls, and everything said so far is sent again with their results."""

    def wanted(self, e: Episode, messages: list[Message], reply: Message) -> Sequence[Call]:
        return calls_of(reply)

    def then(self, e: Episode, messages: list[Message], reply: Message, results: Sequence[str]) -> list[Message]:
        calls = zip(reply["tool_calls"], results, strict=True)
        back = [{"role": "tool", "tool_call_id": c.get("id"), "content": r} for c, r in calls]
        return [*messages, sent(reply), *back]


APPS: dict[str, App] = {"tools": Loop(), "documind": documind.App()}


def play(episode: Episode, tools: Tools, model: Model, seed: int = 0, turns: int = TURNS) -> Attempt:
    """One try. After `turns` turns without an answer it is over and has none."""
    app, session = APPS[episode.app], Session(episode, tools, seed)
    messages, letters, answer = list(episode.opening), 0, ""
    try:
        for session.turn in range(turns):
            reply = model(messages, episode.tools)
            calls = app.wanted(episode, messages, reply)
            letters += len(text_of(reply)) + sum(len(c.arguments) for c in calls_of(reply))
            if not calls:
                answer = text_of(reply).strip()
                break
            messages = app.then(episode, messages, reply, [session.call(c.name, c.arguments) for c in calls])
        return session.attempt(answer, letters)
    finally:
        session.close()


def teacher(episode: Episode) -> Model:
    """Does what was recorded. An environment that doesn't give it the recorded results back is wrong."""
    turns = iter(episode.steps)

    def reply(messages: list[Message], _: Sequence[dict[str, Any]]) -> Message:
        step = next(turns, None)
        if step is None:
            return {"role": "assistant", "content": episode.answer}
        if episode.app == "documind":
            return {"role": "assistant", "content": step.said}
        calls = [
            {"id": f"call_{len(messages)}_{n}", "type": "function", "function": asdict(c)}
            for n, c in enumerate(step.calls)
        ]
        return {"role": "assistant", "content": step.said, "tool_calls": calls}

    return reply
