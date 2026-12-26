"""One try at one episode: every call the student makes is answered as faithfully as it can be, and the answer says how
(TRD §7.10).

In this order:

1. **The episode's own recording (F1):** the same call, after the same changes. It is what the tool did say.
2. **The tool itself (F0)**, for tools that only read. If the episode has a world of its own (a private copy of what
   its tools work on), that answers everything, writes included, before any recording does.
3. **Another run's recording of the same call (F1)**, then of one that is **nearly the same (F2)**.
4. **A simulation (F3).**
5. **"Tool unavailable" (F4).** The student has left what is known. Such a try can't be graded in full.

Steps 2 to 4 are closed for a tool until `fidelity` has measured that they hold for it. A tool that changes something is
never answered by them: a payment nobody recorded was never made.

The same episode, calls and seed always give the same answers. What isn't certain by itself (a live tool, a model that
plays one) is measured for it or remembered.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from distill_envs.arguments import Arguments, Schema, misfit, normal, read_arguments
from distill_envs.episodes import Call, Episode
from distill_envs.live import Live, Unavailable
from distill_envs.replay import Kind, Pool, failed, key_of, recorded
from distill_envs.simulate import EXAMPLES, Simulator

MOST_CALLS = 64  # in one try; a student that is stuck would go on for ever
UNAVAILABLE = '{"error": "tool unavailable"}'


class Level(StrEnum):
    """How an answer came about, the most faithful first."""

    LIVE = "F0"
    EXACT = "F1"
    NEAR = "F2"
    SIMULATED = "F3"
    REFUSED = "F4"
    WRONG = "wrong"  # no tool was asked: there is none of that name, or it can't be called like that


FAITHFUL = (Level.LIVE, Level.EXACT)
ORDER = tuple(Level)


@dataclass(frozen=True, slots=True)
class Answered:
    call: Call
    result: str
    level: Level
    turn: int  # calls of one turn are made at the same time
    kind: Kind
    why: str = ""  # nothing better could be done


@dataclass(frozen=True, slots=True)
class Standing:
    """How things stood, as hashes: before the first call, after the teacher's calls, and after the student's."""

    start: str
    goal: str
    end: str


@dataclass(frozen=True, slots=True)
class Attempt:
    """What a student did with an episode. This, and nothing it says about itself, is what gets graded."""

    made: tuple[Answered, ...]
    answer: str  # "" when it never came to one
    letters: int  # it wrote in all
    standing: Standing | None  # None: the world was lost, so nobody can say

    @property
    def level(self) -> Level | None:
        """The least faithful answer it got. None when no tool was asked."""
        levels = {a.level for a in self.made} - {Level.WRONG}
        return max(levels, key=ORDER.index, default=None)

    @property
    def off_the_map(self) -> bool:
        return self.level is Level.REFUSED


@dataclass(slots=True)
class Tools:
    """How the calls of a whole set of episodes may be answered. Shared by all tries, also at the same time."""

    kinds: Mapping[str, Kind]
    pool: Pool | None = None
    allowed: Mapping[str, Collection[Level]] = field(default_factory=dict)  # by tool, from `fidelity.allowed`
    live: Live | None = None  # one process for every tool that only reads
    world: Callable[[Episode], Live] | None = None  # a private copy for each try, made with `keeps_state=True`
    simulator: Simulator | None = None
    _ends: dict[str, tuple[str, str] | None] = field(default_factory=dict)
    _told: dict[str, str] = field(default_factory=dict)  # by the live tool: once said, it stays said

    def kind(self, tool: str) -> Kind:
        return self.kinds.get(tool, Kind.WRITE)

    def open(self, tool: str, level: Level) -> bool:
        return level in self.allowed.get(tool, ())

    def ends(self, e: Episode) -> tuple[str, str] | None:
        """How an episode's world stands before and after the teacher's own calls. Worked out once."""
        if self.world is None:
            made = [k for k in recorded(e, self.kinds) if self.kind(k.call.name) is Kind.WRITE and not failed(k.result)]
            return _hash([]), _hash(sorted(key_of(k.call.name, k.key) for k in made))
        if e.id not in self._ends:
            world = self.world(e)
            try:
                start = _hash(world.state())
                for call in e.calls:
                    world.call(call.name, read_arguments(call.arguments) or {})
                self._ends[e.id] = start, _hash(world.state())
            except Unavailable:
                self._ends[e.id] = None
            finally:
                world.close()
        return self._ends[e.id]


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()  # in ASCII, or half an emoji fails


class Session:
    """Not for two threads at once; two sessions are independent of each other."""

    def __init__(self, episode: Episode, tools: Tools, seed: int = 0) -> None:
        self.episode = episode
        self.made: list[Answered] = []
        self.turn = 0  # whoever carries the messages counts it up
        self._tools = tools
        self._seed = seed
        self._own = list(recorded(episode, tools.kinds))
        self._changes: tuple[str, ...] = ()
        self._asked: dict[tuple[str, tuple[str, ...]], int] = {}
        self._world = tools.world(episode) if tools.world else None

    def call(self, name: str, arguments: str) -> str:
        """Answer one call as the app would show it to the model."""
        kind = self._tools.kind(name)
        result, level, why = self._answer(name, arguments, kind)
        result = result.encode("utf-8", "replace").decode()  # half an emoji would stop whoever reads it next
        self.made.append(Answered(Call(name, arguments), result, level, self.turn, kind, why))
        return result

    def attempt(self, answer: str, letters: int | None = None) -> Attempt:
        """What there is to grade now that the student has answered. `letters` it wrote: its calls and its answer,
        unless the caller knows of more."""
        written = sum(len(a.call.arguments) for a in self.made) + len(answer) if letters is None else letters
        return Attempt(tuple(self.made), answer, written, self._standing())

    def close(self) -> None:
        if self._world:
            self._world.close()

    def _standing(self) -> Standing | None:
        ends = self._tools.ends(self.episode)
        if ends is None:
            return None
        if self._world is None:
            return Standing(*ends, _hash(sorted(self._changes)))
        if not self.made:
            return Standing(*ends, ends[0])
        try:
            return Standing(*ends, _hash(self._world.state()))
        except Unavailable:
            return None

    def _answer(self, name: str, text: str, kind: Kind) -> tuple[str, Level, str]:
        schema = self.episode.schema(name)
        if schema is None:
            return _wrong(f"there is no tool called {name[:80]!r}")
        arguments = read_arguments(text)
        if arguments is None:
            return _wrong("the arguments are not a JSON object")
        if len(self.made) >= MOST_CALLS:
            return _wrong("too many calls")
        if self._world:
            return _run(self._world, name, arguments)
        key = normal(arguments, schema)
        if (own := self._recorded(name, key, kind)) is not None:
            return own, Level.EXACT, "own run"
        if problem := misfit(arguments, schema):
            return _wrong(problem)
        if kind is Kind.WRITE:
            return UNAVAILABLE, Level.REFUSED, "it changes something, and the recorded run did not do this"
        return self._elsewhere(name, key, arguments, schema, kind)

    def _recorded(self, name: str, key: str, kind: Kind) -> str | None:
        """What the run itself was told. A call made twice in a row gets the second recorded answer, if there is one."""
        changes = () if kind is Kind.READ else self._changes
        found = [k for k in self._own if k.call.name == name and k.key == key]
        if kind is not Kind.READ:
            found = [k for k in found if k.changes == changes]
        if not found:
            return None
        times = self._asked.get((key_of(name, key), changes), 0)
        self._asked[key_of(name, key), changes] = times + 1
        result = found[min(times, len(found) - 1)].result
        if kind is Kind.WRITE and not failed(result):
            self._changes = (*self._changes, key_of(name, key))
        return result

    def _elsewhere(
        self, name: str, key: str, arguments: Arguments, schema: Schema, kind: Kind
    ) -> tuple[str, Level, str]:
        t, e = self._tools, self.episode
        why = "nobody has recorded this call"
        if kind is Kind.READ and t.live and t.open(name, Level.LIVE):
            if (told := t._told.get(key_of(name, key))) is not None:
                return told, Level.LIVE, ""
            result, level, why = _run(t.live, name, arguments)
            if level is Level.LIVE:
                return t._told.setdefault(key_of(name, key), result), level, why
        if kind is Kind.READ and t.pool:
            if t.open(name, Level.EXACT) and (found := t.pool.exact(name, key, e.at, {e.run_id})):
                return found.result, Level.EXACT, "another run"
            own = [k for k in self._own if k.call.name == name]
            if t.open(name, Level.NEAR) and (found := t.pool.near(name, arguments, schema, own, {e.run_id})):
                return found.result, Level.NEAR, f"asked as {found.key[:200]}"
        if t.simulator and t.pool and t.open(name, Level.SIMULATED):
            so_far = [(a.call.name, a.call.arguments, a.result) for a in self.made]
            examples = t.pool.examples(name, EXAMPLES)
            try:
                played = t.simulator.answer(name, schema, arguments, examples, so_far, self._seed)
            except Exception as problem:  # the line to the model is down; not the student's doing, and not remembered
                return UNAVAILABLE, Level.REFUSED, f"the simulation failed ({type(problem).__name__})"
            if played is not None:
                return played, Level.SIMULATED, ""
            why = "the simulation gave no usable answer"
        return UNAVAILABLE, Level.REFUSED, why


def _run(live: Live, name: str, arguments: Arguments) -> tuple[str, Level, str]:
    try:
        return live.call(name, arguments), Level.LIVE, ""
    except Unavailable as e:
        return UNAVAILABLE, Level.REFUSED, str(e)


def _wrong(problem: str) -> tuple[str, Level, str]:
    return json.dumps({"error": problem}, ensure_ascii=False), Level.WRONG, problem
