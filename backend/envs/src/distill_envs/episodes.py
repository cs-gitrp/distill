"""Turns the recorded calls of agent runs into episodes: what was asked, with which tools, every call with what the tool
answered, and the final answer (L7).

- **Read from the last request.** An agent sends its whole conversation again with every step, so the last request holds
  all of it. Its text went through the scrubber in one piece, so a stand-in name is the same in a call and its result.
  The earlier requests are only checked against it.
- **By what was said, not by the clock.** A request that repeats another one, with its reply and the tool results
  after it, is its next step. So several agents in one run, or a retry, can't be mixed up.
- **Repeats means to the letter,** in the arguments of a call too. Only two things may differ: a name, since the
  scrubber works on every request by itself (`as_before`), and the time of day in a system prompt.
- **Calls beside the loop** (a planner, a title, a check afterwards) offer no tools and carry no results on. They are
  left out of the episode and counted.
- **All or nothing.** A loop with a gap, without an end or with an answer that was cut off is no episode. It is counted
  with the reason, so a recording that yields little says why.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from distill_learning.stand_ins import FAMILY, FAMILY_HI, GIVEN, GIVEN_HI

from distill_envs.arguments import Schema, leaves, read_arguments, same

Row = Mapping[str, Any]  # of `TraceStore.training_rows`
Message = dict[str, Any]
SENT = ("role", "content", "name", "tool_calls", "tool_call_id")  # a model's hidden reasoning is not handed on
NAMES = frozenset(n.casefold() for n in (*GIVEN, *FAMILY, *GIVEN_HI, *FAMILY_HI))  # what the scrubber calls people
WORD = re.compile(r"((?:[^\W_]|[\u0900-\u0963\u0966-\u097f])+)")  # a vowel sign of Hindi is no letter to Python
CLOCK = re.compile(r"(?<!\d)\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?!\d)")


@dataclass(frozen=True, slots=True)
class Call:
    name: str
    arguments: str  # JSON, as the model wrote it


@dataclass(frozen=True, slots=True)
class Step:
    """One turn in which the model asked for tools, and what each of them answered."""

    calls: tuple[Call, ...]
    results: tuple[str, ...]
    said: str = ""  # beside the calls


@dataclass(frozen=True, slots=True)
class Episode:
    id: str
    run_id: str
    request_ids: tuple[str, ...]  # every record it was made of: `TraceStore.gone` is asked about them before use
    at: float
    source: str
    person: str | None
    conversation: str | None
    models: tuple[str, ...]  # that answered: what may be trained on is decided by their terms (L10)
    opening: tuple[Message, ...]
    tools: tuple[dict[str, Any], ...]  # as the app declared them
    steps: tuple[Step, ...]
    answer: str
    answer_format: dict[str, Any] | None = None  # the request's `response_format`
    outcome: float | None = None  # how it went for the person, 0 to 1, if anybody said
    app: str = "tools"  # how results reach the model: as tool messages, or in the way of an app such as "documind"
    next_prompt: tuple[Message, ...] = ()  # of such an app: what it sends after the first turn
    hosts: tuple[str, ...] = ()  # the addresses the models were asked at, as far as they were recorded

    @property
    def calls(self) -> list[Call]:
        return [c for s in self.steps for c in s.calls]

    @property
    def letters(self) -> int:
        """The model wrote in all, its hidden reasoning not counted."""
        said = sum(len(s.said) for s in self.steps) + len(self.answer)
        return said + (sum(len(c.arguments) for c in self.calls) if self.app == "tools" else 0)

    def schema(self, tool: str) -> Schema | None:
        """What a tool takes. None when there is no such tool."""
        for t in self.tools:
            if t.get("function", {}).get("name") == tool:
                return t["function"].get("parameters") or {}
        return None


Chain = Callable[[Sequence["Asked"]], Episode | str | None]  # see `read`


@dataclass(slots=True)
class Found:
    episodes: list[Episode] = field(default_factory=list)
    left_out: Counter[str] = field(default_factory=Counter)  # why, and how many
    beside: int = 0  # calls next to a loop


@dataclass(frozen=True, slots=True)
class Asked:
    """One recorded request and its reply."""

    row: Row
    messages: list[Message]
    tools: tuple[dict[str, Any], ...]
    answer_format: dict[str, Any] | None
    replies: list[tuple[Message, str]]  # each with the reason it ended

    @property
    def goes_on(self) -> bool:
        return bool(self.messages[-1]["role"] == "tool")


@dataclass(slots=True)
class _Loop:
    opening: int  # messages before the model's first turn
    calls: list[Asked]
    last: list[Asked]  # the newest request, and the same one again if it was sent more than once
    broken: str | None = None


def read(
    rows: Iterable[Row], outcomes: Mapping[str, float | None] | None = None, chains: Sequence[Chain] = ()
) -> Found:
    """Every episode in these rows. `outcomes` says how a run went, by its id (`how_it_went`).

    `chains` read the runs of apps that never offer the model a tool and call their tools themselves. Each is given a
    whole run and answers with an episode, with the reason why there is none, or with None: not my app.
    """
    out, runs = Found(), dict[str, list[Row]]()
    for row in rows:
        if row["run_id"]:
            runs.setdefault(row["run_id"], []).append(row)
        else:
            out.left_out["it isn't known which run the call belongs to"] += 1
    for run in runs.values():
        try:
            calls = [_asked(r) for r in sorted(run, key=lambda r: (r["at"], r["request_id"]))]
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            out.left_out["a call of the run can't be read"] += 1
            continue
        found = next((x for chain in chains if (x := chain(calls)) is not None), None)
        made = [found] if found is not None else _loops(calls, out)
        for one in made:
            if isinstance(one, str):
                out.left_out[one] += 1
            else:
                out.episodes.append(replace(one, outcome=(outcomes or {}).get(one.run_id)))
    return out


def how_it_went(said: Mapping[str, str]) -> float | None:
    """What an app told of a run (`TraceStore.outcome`) as one number. Where it says more than one thing, the worst
    counts: work that was done and got a thumbs down is no model to follow. An event has no good or bad to it."""
    told = {kind: json.loads(value) for kind, value in said.items()}
    marks = [float(told[kind]) for kind in ("success", "score") if kind in told]
    if "thumbs" in told:
        marks.append(float(told["thumbs"] == "up"))
    return min(marks, default=None)


def _asked(row: Row) -> Asked:
    request, reply = json.loads(row["request"]), json.loads(row["reply"])
    return Asked(
        row,
        [sent(m) for m in request["messages"]],
        tuple(request.get("tools") or ()),
        request.get("response_format"),
        [(sent(c["message"]), c["finish_reason"]) for c in reply["choices"]],
    )


def sent(message: Message) -> Message:
    return {k: message[k] for k in SENT if message.get(k) is not None}


def text_of(message: Message) -> str:
    content = message.get("content") or ""
    return content if isinstance(content, str) else "\n".join(p.get("text", "") for p in content)


def calls_of(message: Message) -> tuple[Call, ...]:
    calls = message.get("tool_calls") or ()
    return tuple(Call(c["function"]["name"], c["function"].get("arguments") or "{}") for c in calls)


# following a loop from request to request


def _loops(calls: Sequence[Asked], out: Found) -> list[Episode | str]:
    loops: list[_Loop] = []
    for asked in sorted(calls, key=lambda a: len(a.messages)):  # a step always repeats what was said before it
        if again := next((x for x in loops if x.last[0].messages == asked.messages), None):
            again.last.append(asked)
            again.calls.append(asked)
        elif asked.goes_on:
            _go_on(loops, asked)
        elif asked.tools:
            loops.append(_Loop(len(asked.messages), [asked], [asked]))
        else:
            out.beside += 1
    return [_finish(x, n) for n, x in enumerate(loops)] or ["the run has no loop with tools"]


def _go_on(loops: list[_Loop], asked: Asked) -> None:
    """Add a request that ends with tool results to the loop it continues. Agents working side by side often begin
    alike: the one it repeats to the last name goes first, and then the one whose reply it carries on."""
    fits = [x for x in loops if _begins_with(asked.messages, x.last[0].messages)]
    if not fits:
        loops.append(_Loop(0, [asked], [asked], broken="the run was recorded from the middle on"))
        return

    def likeness(x: _Loop) -> tuple[int, bool, bool]:
        before = x.last[0].messages
        return len(before), asked.messages[: len(before)] == before, _missing(x, asked) is None

    mine = max(fits, key=likeness)
    mine.broken = mine.broken or _missing(mine, asked)
    mine.last = [asked]
    mine.calls.append(asked)


def _begins_with(messages: Sequence[Message], earlier: Sequence[Message]) -> bool:
    return len(messages) > len(earlier) and all(map(_repeats, messages, earlier))


def _repeats(a: Message, b: Message) -> bool:
    x, y = text_of(a), text_of(b)
    if a["role"] in ("system", "developer"):  # many apps write the time into it, anew for every request
        x, y = CLOCK.sub("", x), CLOCK.sub("", y)
    same_place = a["role"] == b["role"] and a.get("tool_call_id") == b.get("tool_call_id")
    return same_place and as_before(x, y) and _same_calls(a, b)


def as_before(a: str, b: str) -> bool:
    """Whether these are two copies of one text.

    The scrubber gives a detail the same stand-in throughout a run, but for names: which part of a name a word is, it
    works out from what it has read so far, and it can miss a name in one request and find it in the next. So a word may
    differ if one of the two is a name the scrubber gives. No number or code ever may."""
    x, y = WORD.split(a), WORD.split(b)
    return len(x) == len(y) and all(
        v == w or v.casefold() in NAMES or w.casefold() in NAMES for v, w in zip(x, y, strict=True)
    )


def _same_calls(a: Message, b: Message) -> bool:
    x, y = calls_of(a), calls_of(b)
    return [c.name for c in x] == [c.name for c in y] and all(map(_same_arguments, x, y))


def _same_arguments(a: Call, b: Call) -> bool:
    x, y = read_arguments(a.arguments), read_arguments(b.arguments)
    if x is None or y is None:
        return a.arguments == b.arguments
    mine, theirs = dict(leaves(x)), dict(leaves(y))
    return mine.keys() == theirs.keys() and all(_same_value(v, theirs[k]) for k, v in mine.items())


def _same_value(a: Any, b: Any) -> bool:
    return as_before(a, b) if isinstance(a, str) and isinstance(b, str) else same(a, b)


def _missing(loop: _Loop, asked: Asked) -> str | None:
    """What is missing between a loop's last request and the one that goes on from it."""
    turn, *results = asked.messages[len(loop.last[0].messages) :]
    if turn["role"] != "assistant" or any(m["role"] != "tool" for m in results):
        return "a call of the run is missing"
    if len(results) != len(calls_of(turn)):
        return "a tool's result is missing"
    if not any(_is_reply(turn, m) for x in loop.last for m, _ in x.replies):
        return "the app went on with another reply than the recorded one"
    tools = {json.dumps(x.tools, sort_keys=True) for x in (*loop.last, asked) if x.tools}
    return "the tools changed on the way" if len(tools) > 1 else None


def _is_reply(turn: Message, reply: Message) -> bool:
    """Whether the app went on with this reply. It may leave out what was said beside the calls."""
    said = text_of(turn).strip()
    return _same_calls(turn, reply) and (not said or as_before(said, text_of(reply).strip()))


def _finish(loop: _Loop, number: int) -> Episode | str:
    if loop.broken:
        return loop.broken
    first, last = loop.calls[0], loop.last[-1]
    ends = [(m, why) for x in loop.last for m, why in x.replies]
    done = [m for m, why in ends if not calls_of(m) and why not in ("length", "content_filter") and text_of(m).strip()]
    if not done:
        waiting = any(calls_of(m) for m, _ in ends)
        return "the run stops before an answer" if waiting else "the answer was cut off or empty"
    steps = steps_of(last.messages[loop.opening :])
    if steps is None:
        return "a tool's result is missing"
    row = first.row
    return Episode(
        id=f"{row['run_id']}#{number}",
        run_id=row["run_id"],
        request_ids=tuple(a.row["request_id"] for a in loop.calls),
        at=row["at"],
        source=str(row["source"]),
        person=row.get("user_code"),
        conversation=row.get("conversation_code"),
        models=told_apart(loop.calls, "model"),
        hosts=told_apart(loop.calls, "host"),
        opening=tuple(last.messages[: loop.opening]),
        tools=first.tools,
        steps=steps,
        answer=text_of(done[-1]).strip(),
        answer_format=last.answer_format,
    )


def told_apart(calls: Iterable[Asked], name: str) -> tuple[str, ...]:
    """Every value the calls have there. One that is missing counts as one."""
    return tuple(sorted({a.row.get(name) or "" for a in calls}))


def steps_of(messages: Sequence[Message]) -> tuple[Step, ...] | None:
    """The turns in a piece of conversation. None when a call has no result. Results may come back in any order: the
    ids say whose they are, and where the server gave none, or one for all, their order does."""
    steps: list[Step] = []
    at = 0
    while at < len(messages):
        turn, calls = messages[at], calls_of(messages[at])
        if turn["role"] != "assistant" or not calls:
            return None
        results = messages[at + 1 : at + 1 + len(calls)]
        if len(results) != len(calls) or any(m["role"] != "tool" for m in results):
            return None
        ids = [c.get("id") for c in turn["tool_calls"]]
        by_id = {m.get("tool_call_id"): text_of(m) for m in results}
        named = len(set(ids)) == len(ids) and set(ids) == by_id.keys()
        texts = [by_id[i] for i in ids] if named else [text_of(m) for m in results]
        steps.append(Step(calls, tuple(texts), text_of(turn).strip()))
        at += 1 + len(calls)
    return tuple(steps)


# keeping them


def dataset_row(e: Episode) -> dict[str, Any]:
    """An episode as one row for `distill_evals.datasets.build`, which splits by time and person, takes out test data
    and refuses teachers that may not teach: every model that answered in the run has to be one that may. The id is the
    episode's, so the split can be carried back."""
    said = [asdict(s) for s in e.steps]
    return {
        "request_id": e.id,
        "run_id": e.run_id,
        "at": e.at,
        "source": e.source,
        "user_code": e.person,
        "conversation_code": e.conversation,
        "model": e.models,
        "host": e.hosts,
        "request": json.dumps({"opening": e.opening}, ensure_ascii=False),
        "reply": json.dumps({"steps": said, "answer": e.answer}, ensure_ascii=False),
    }


def save(episodes: Iterable[Episode], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for e in episodes:
            f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")


def from_json(d: Mapping[str, Any]) -> Episode:
    steps = tuple(
        Step(tuple(Call(**c) for c in s["calls"]), tuple(s["results"]), s.get("said", "")) for s in d["steps"]
    )
    lists = {k: tuple(d[k]) for k in ("request_ids", "models", "hosts", "opening", "tools", "next_prompt")}
    return Episode(**{**d, **lists, "steps": steps})


def load(path: Path) -> list[Episode]:
    with path.open(encoding="utf-8") as f:
        return [from_json(json.loads(line)) for line in f]


def still_allowed(episodes: Iterable[Episode], gone: Callable[[Iterable[str]], set[str]]) -> list[Episode]:
    """The episodes none of whose records was deleted or is past its time. `gone` asks the store. Whoever holds a file
    of episodes calls this right before using it, for the pool as well as for practice."""
    kept = list(episodes)
    lost = gone({r for e in kept for r in e.request_ids})
    return [e for e in kept if not lost.intersection(e.request_ids)]
