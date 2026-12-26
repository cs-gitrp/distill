"""A practice for TRL's GRPOTrainer (written against v1.20.0, https://huggingface.co/docs/trl/grpo_trainer).

    trainer = GRPOTrainer(
        model=...,
        train_dataset=for_trl.dataset(practice),
        environment_factory=for_trl.environments(practice),
        reward_funcs=for_trl.reward(practice),
    )

TRL carries the messages and calls the tools. It isn't imported here, so this can be read and tested without it.

- **The model sees the tools exactly as the app declares them.** From a Python method TRL would write a declaration of
  its own, and a student would practise with other tools than it is served with.
- **Runs with other tools are other environments.** TRL chooses by the `environment` column.
- **A try the environment couldn't follow is left out of its group** (`rewards.for_group`), not marked down.

Close the last sessions with `environments(...).close()` if the tools have worlds.
"""

# mypy: disable-error-code="import-not-found,import-untyped"

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from itertools import groupby
from typing import Any

from distill_envs.arguments import read_arguments
from distill_envs.episodes import Call, Episode, Message, text_of
from distill_envs.practice import Practice, graded
from distill_envs.rewards import Score, by_level, for_group
from distill_envs.session import Session

TAKEN = ("reset", "get_reward")  # methods with a meaning of their own to TRL


def rows(p: Practice) -> list[dict[str, Any]]:
    """One row per episode."""
    return [{"prompt": _prompt(e), "episode": e.id, "environment": _name(e)} for e in p.episodes]


def dataset(p: Practice) -> Any:
    """The rows as a `datasets.Dataset`. The prompts are put in when a row is read: stored in the table itself, every
    message would be given the fields of all the others, and every tool call the arguments of all others, as nulls."""
    from datasets import Dataset

    prompts = {r["episode"]: r["prompt"] for r in rows(p)}
    table = Dataset.from_list([{"episode": r["episode"], "environment": r["environment"]} for r in rows(p)])
    return table.with_transform(lambda batch: {**batch, "prompt": [prompts[i] for i in batch["episode"]]})


def _prompt(e: Episode) -> list[Message]:
    if e.app != "tools":
        raise ValueError(
            f"{e.id}: the app behind this run ({e.app}) writes the model a new prompt after each step. TRL only ever"
            " adds to the one it has, so the student would practise something it is never asked"
        )
    return [_for_template(m) for m in e.opening]


def _for_template(m: Message) -> Message:
    """Chat templates want the arguments of earlier calls as an object, where the API has them as text."""
    calls = [
        {**c, "function": {**c["function"], "arguments": read_arguments(c["function"].get("arguments") or "{}") or {}}}
        for c in m.get("tool_calls") or ()
    ]
    return {**m, "content": m.get("content") or "", **({"tool_calls": calls} if calls else {})}


def _name(e: Episode) -> str:
    """One name for one set of tools."""
    return "tools_" + hashlib.sha256(json.dumps(e.tools, sort_keys=True).encode()).hexdigest()[:12]


class Declared(dict[str, Any]):
    """A tool's declaration, as the app sent it, that can be called like the method TRL expects."""

    def __init__(self, declaration: Mapping[str, Any], call: Callable[[str, str], str]) -> None:
        super().__init__(declaration)
        self.__name__: str = declaration["function"]["name"]
        self._call = call

    def __call__(self, /, **arguments: Any) -> str:
        return self._call(self.__name__, json.dumps(arguments, ensure_ascii=False))


class _Environment:
    """TRL makes as many as it needs, uses them again and again, and starts each try with `reset`. It finds the tools
    by the functions of the class and takes them from the object; see `_environment`."""

    practice: Practice
    declared: tuple[dict[str, Any], ...]
    opened: list[_Environment]

    def __init__(self) -> None:
        self._session: Session | None = None
        for t in self.declared:
            setattr(self, t["function"]["name"], Declared(t, self._answer))
        self.opened.append(self)

    def reset(self, **row: Any) -> None:
        self._close()
        self._session = self.practice.session(row["episode"])

    def _answer(self, name: str, arguments: str) -> str:
        if self._session is None:
            raise RuntimeError("no episode has been started")
        return self._session.call(name, arguments)

    def _graded(self, completion: Sequence[Message]) -> Score:
        if self._session is None:
            raise RuntimeError("no episode has been started")
        written = [m for m in completion if m.get("role") == "assistant"]
        try:
            turns = [(text_of(m), _calls(m)) for m in written]
            return graded(self.practice, self._session.episode, self._session.attempt(""), turns)
        finally:
            self._close()

    def _close(self) -> None:
        if self._session is not None:
            self._session.close()


def _calls(m: Message) -> list[Call]:
    """TRL has read the arguments already. If it couldn't, they are still text."""
    found = [c.get("function") or c for c in m.get("tool_calls") or ()]
    given = [(str(f.get("name")), f.get("arguments")) for f in found]
    return [Call(n, a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)) for n, a in given]


class Environments(dict[str, Callable[[], Any]]):
    """What `environment_factory` takes: a class for each set of tools, by the name in the `environment` column."""

    def __init__(self, p: Practice) -> None:
        self._opened: list[_Environment] = []
        by_name = {_name(e): e for e in p.episodes}
        super().__init__({name: _environment(p, e, self._opened) for name, e in by_name.items()})

    def close(self) -> None:
        for e in self._opened:
            e._close()


def environments(p: Practice) -> Environments:
    return Environments(p)


def _environment(p: Practice, e: Episode, opened: list[_Environment]) -> type[_Environment]:
    names = [t["function"]["name"] for t in e.tools]
    if wrong := [n for n in names if n in TAKEN or n.startswith("_") or hasattr(_Environment, n)]:
        raise ValueError(f"TRL can't have tools of these names: {', '.join(wrong)}")

    def placeholder(self: _Environment) -> None:
        """Never called: every object has its own tool under this name."""

    members = {"practice": p, "declared": e.tools, "opened": opened, **dict.fromkeys(names, placeholder)}
    return type(_name(e), (_Environment,), members)


def reward(p: Practice) -> Callable[..., list[float | None]]:
    """The reward function. Logs every part, every level and what was left out: the total alone hides how it came
    about."""

    def distill(
        completions: Sequence[Sequence[Message]],
        environments: Sequence[Any],
        episode: Sequence[str],
        log_metric: Callable[[str, float], None] | None = None,
        log_extra: Callable[[str, list[Any]], None] | None = None,
        **_: Any,
    ) -> list[float | None]:
        scores = [env._graded(c) for env, c in zip(environments, completions, strict=True)]
        told: list[float | None] = []
        for _id, group in groupby(
            zip(episode, scores, strict=True), key=lambda x: x[0]
        ):  # a group's tries stand together
            told += for_group([s for _, s in group])
        if log_metric:
            for name, value in measured(scores, told).items():
                log_metric(name, value)
        if log_extra:
            log_extra("level", [str(s.level or "no tools") for s in scores])
            log_extra("broken", ["; ".join(s.broken) for s in scores])
            log_extra("left_out", [s.why if t is None else "" for s, t in zip(scores, told, strict=True)])
        return told

    return distill


def measured(scores: Sequence[Score], told: Sequence[float | None]) -> dict[str, float]:
    """What to watch while a model trains, by name."""
    out = {
        "left_out": sum(t is None for t in told) / len(told),
        "broken_safety": sum(bool(s.broken) for s in scores) / len(scores),
    }
    for name in dict.fromkeys(n for s in scores for n in s.parts):
        if values := [v for s in scores if (v := s.parts.get(name)) is not None]:
            out[f"part/{name}"] = sum(values) / len(values)
    for level, found in by_level(scores).items():
        out |= {f"level/{level}/{k}": v for k, v in found.items()}
    return out
