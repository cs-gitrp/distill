"""Turns the recorded calls of a run into whole conversations a model can learn from (ADR-0028).

An agent sends everything said so far with every call. Taught call by call, a conversation of twenty turns would be read
twenty times. Here it is one lesson: the last request with its reply, and in it a mark on every turn the model wrote.

- **A turn is marked only if its call was recorded:** the request is the conversation up to there, with the same tools,
  and its reply is the turn that follows. A greeting the app wrote itself, a turn it changed or one from before the
  recording began is something the model reads, not something it learns.
- **Every turn is taught once.** Where a conversation split in two, the shared part belongs to the first.
- **A reply that was asked for again, was cut off or can't be read** teaches nothing, and what follows the last marked
  turn is left away.

`labelled` turns a lesson into tokens. It needs a chat template that never changes what it wrote before (`append_only`):
only then is the text a model learns from, up to any turn, what a server will ask it with.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from distill_envs.arguments import read_arguments
from distill_envs.episodes import Asked, Message, Row, asked_of, begins_with, calls_of, is_reply, text_of, told_apart

UNFINISHED = ("length", "content_filter")
NOTHING = -100  # the label of a token nobody learns, as PyTorch has it


@dataclass(frozen=True, slots=True)
class Talk:
    id: str
    run_id: str
    request_ids: tuple[
        str, ...
    ]  # of the marked turns, in their order: `TraceStore.gone` is asked about them before use
    at: float
    source: str
    person: str | None
    conversation: str | None
    models: tuple[str, ...]  # that wrote the marked turns: what may be trained on is decided by their terms (L10)
    hosts: tuple[str, ...]
    messages: tuple[Message, ...]
    tools: tuple[dict[str, Any], ...]
    mine: tuple[int, ...]  # which messages are the model's own
    outcome: float | None = None  # how it went for the person, 0 to 1, if anybody said


@dataclass(slots=True)
class Heard:
    talks: list[Talk] = field(default_factory=list)
    left_out: Counter[str] = field(default_factory=Counter)  # why, and how many calls or runs


def listen(rows: Iterable[Row], outcomes: Mapping[str, float | None] | None = None) -> Heard:
    """Every conversation in these rows, which are of one kind of call (`TraceStore.training_rows` of one task)."""
    out, runs = Heard(), dict[str, list[Row]]()
    for row in rows:
        if row["run_id"]:
            runs.setdefault(row["run_id"], []).append(row)
        else:
            out.left_out["it isn't known which run the call belongs to"] += 1
    for run_id, run in runs.items():
        try:
            calls = [asked_of(r) for r in sorted(run, key=lambda r: (r["at"], r["request_id"]))]
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            out.left_out["a call of the run can't be read"] += 1
            continue
        out.talks += _talks(run_id, calls, (outcomes or {}).get(run_id), out.left_out)
    return out


def solved(talks: Iterable[Talk], least: float = 1.0) -> list[Talk]:
    """The ones that may be followed: it is known how they went, and they went well."""
    return [t for t in talks if t.outcome is not None and t.outcome >= least]


def dataset_row(t: Talk) -> dict[str, Any]:
    """A conversation as one row for `distill_evals`: its teachers are checked, and test data is looked for in all of
    it."""
    return {
        "request_id": t.id,
        "run_id": t.run_id,
        "at": t.at,
        "source": t.source,
        "user_code": t.person,
        "conversation_code": t.conversation,
        "model": t.models,
        "host": t.hosts,
        "request": json.dumps([m for i, m in enumerate(t.messages) if i not in t.mine], ensure_ascii=False),
        "reply": json.dumps([t.messages[i] for i in t.mine], ensure_ascii=False),
    }


def lesson(t: Talk) -> dict[str, Any]:
    """What a training job needs of it. Arguments become objects, as the models' templates write them."""
    return {
        "id": t.id,
        "run_id": t.run_id,
        "request_ids": list(t.request_ids),
        "messages": [_opened(m) for m in t.messages],
        "tools": list(t.tools),
        "mine": list(t.mine),
    }


def _opened(m: Message) -> Message:
    if not (calls := calls_of(m)):
        return dict(m)
    some = [{"type": "function", "function": {"name": c.name, "arguments": _object(c.arguments)}} for c in calls]
    return {**m, "tool_calls": some}


def _object(arguments: str) -> dict[str, Any] | None:
    found = read_arguments(arguments)
    return found if isinstance(found, dict) else None


# finding them


def _talks(run_id: str, calls: Sequence[Asked], outcome: float | None, left: Counter[str]) -> list[Talk]:
    used: set[int] = set()  # calls whose reply is a marked turn of an earlier conversation
    made: list[Talk] = []
    after = {i: _next_ones(i, calls) for i in range(len(calls))}
    ends = [i for i in range(len(calls)) if not after[i]]
    # the longest first: of two conversations that share a beginning, that one holds more of it
    for i in sorted(ends, key=lambda i: (-len(calls[i].messages), i)):
        last = calls[i]
        if any(j != i and _same_question(calls[j], last) and (after[j] or j > i) for j in range(len(calls))):
            left["it was asked again, and another reply was used"] += 1
            continue
        messages, reply = list(last.messages), _usable(last)
        marks = {len(calls[j].messages): j for j in range(len(calls)) if i in after[j]}
        if any(_object(c.arguments) is None for m in messages for c in calls_of(m)):
            left["a call in the conversation can't be read"] += 1
            continue
        if reply is not None:
            messages.append(reply)
            marks[len(last.messages)] = i
        else:
            left["the reply was cut off, is empty or can't be read"] += 1
        mine = {}
        for at, j in sorted(marks.items()):
            if j in used:
                continue
            if _way(calls[j]) != _way(last):
                left["it had other tools than the end of its conversation"] += 1
            else:
                mine[at] = j
        if not mine:
            continue
        used |= set(mine.values())
        wrote, row = [calls[j] for j in mine.values()], calls[min(mine.values())].row
        made.append(
            Talk(
                id=f"{run_id}#{len(made)}",
                run_id=run_id,
                request_ids=tuple(a.row["request_id"] for a in wrote),
                at=row["at"],
                source=str(row["source"]),
                person=row.get("user_code"),
                conversation=row.get("conversation_code"),
                models=told_apart(wrote, "model"),
                hosts=told_apart(wrote, "host"),
                messages=tuple(messages[: max(mine) + 1]),
                tools=last.tools,
                mine=tuple(mine),
                outcome=outcome,
            )
        )
    return made


def _next_ones(i: int, calls: Sequence[Asked]) -> list[int]:
    """The calls that go on from this one's reply, at once or many turns later: each repeats all that was said."""
    before = calls[i].messages
    return [
        j
        for j, c in enumerate(calls)
        if begins_with(c.messages, before) and any(is_reply(c.messages[len(before)], m) for m, _ in calls[i].replies)
    ]


def _same_question(a: Asked, b: Asked) -> bool:
    return len(a.messages) == len(b.messages) and a.messages == b.messages and _way(a) == _way(b)


def _way(a: Asked) -> str:
    return json.dumps([a.tools, a.answer_format], sort_keys=True)


def _usable(a: Asked) -> Message | None:
    for m, why in a.replies:
        calls = calls_of(m)
        if why in UNFINISHED or any(_object(c.arguments) is None for c in calls):
            continue
        if calls or text_of(m).strip():
            return m
    return None


# as tokens

Render = Callable[[Sequence[Message], Sequence[Mapping[str, Any]], bool], str]  # messages, tools, ask for a turn?
Encode = Callable[[str], tuple[Sequence[int], Sequence[tuple[int, int]]]]  # tokens, and which letters each stands for
DROPS_THINKING = "{%- if loop.index0 > ns.last_query_index %}"  # Qwen3 and 3.5: only the newest turns keep the part


def append_only(template: str) -> str:
    """The same chat template, but it leaves a turn as it was when the next question comes. Qwen's takes the thinking
    part out of every turn before the last question, the empty one too, so a server would ask with other words than the
    ones that were learnt, and could never go on from what it has read."""
    if template.count(DROPS_THINKING) != 1:
        raise ValueError("this template isn't one we know how to change")
    return template.replace(DROPS_THINKING, "{%- if true %}")


def labelled(row: Mapping[str, Any], render: Render, encode: Encode) -> tuple[list[int], list[int]]:
    """Tokens and labels of one lesson: a label is the token itself where the model learns, and `NOTHING` elsewhere.
    The sign that ends a turn is learnt with it."""
    messages, tools = row["messages"], row["tools"]
    whole = render(messages, tools, False)
    spans = []
    for i in row["mine"]:
        asked, done = render(messages[:i], tools, True), render(messages[: i + 1], tools, False)
        if not (whole.startswith(asked) and whole.startswith(done) and len(done) > len(asked)):
            raise ValueError(f"message {i} would not be asked for with the words it is learnt with")
        spans.append((len(asked), len(done.rstrip("\n"))))
    ids, letters = encode(whole)
    labels, at = [NOTHING] * len(ids), 0
    for k, (begin, end) in enumerate(letters):
        while at < len(spans) and begin >= spans[at][1]:
            at += 1
        if at == len(spans):
            break
        first, last = spans[at]
        if end > first and begin < last:
            if begin < first or end > last:
                raise ValueError("a token is half question and half answer")
            labels[k] = ids[k]
    return list(ids), labels
