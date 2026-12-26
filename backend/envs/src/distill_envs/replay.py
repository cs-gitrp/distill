"""What tools answered in recorded runs, to answer the same call again (F1) or one that is nearly the same (F2).

A recorded answer is only true for the moment it was given. So every recorded call remembers what its run had changed
by then, and a tool that reads something the run can change is only replayed after the very same changes. Another run's
answer is used for a tool that looks nothing up but its arguments, and only once that has been measured to hold.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from distill_envs.arguments import Alike, Arguments, nearness, normal, read_arguments, read_json, words_alike
from distill_envs.episodes import Call, Episode


class Kind(StrEnum):
    """What a tool does, as whoever runs the app declares it. Nothing is guessed from a name: a tool nobody has
    declared counts as one that changes things."""

    READ = "read"  # the answer depends on the arguments and nothing else: a search, a converter
    STATE = "state"  # it reads something this very run may have changed: a balance, an order
    WRITE = "write"  # it changes something, or reaches a person


@dataclass(frozen=True, slots=True)
class Kept:
    """One recorded call and its answer."""

    run_id: str
    at: float
    call: Call
    key: str  # its arguments in their one way of writing
    arguments: Arguments
    result: str
    changes: tuple[str, ...]  # what the run had changed before


def key_of(name: str, key: str) -> str:
    return f"{name}({key})"


def failed(result: str) -> bool:
    """Whether a tool says that it did not do it, in the way nearly every app puts it: {"error": …} or "Error: …"."""
    try:
        value = read_json(result)
    except ValueError:
        return result.lstrip().casefold().startswith("error")
    return isinstance(value, dict) and bool(value.get("error"))


def recorded(e: Episode, kinds: Mapping[str, Kind]) -> Iterator[Kept]:
    """The calls of one episode in order. One whose arguments are no JSON object can't be asked for again. A change that
    failed is none: a student that gets it right the first time stands where the teacher stood after the second."""
    changes: tuple[str, ...] = ()
    for step in e.steps:
        for call, result in zip(step.calls, step.results, strict=True):
            arguments = read_arguments(call.arguments)
            if arguments is None:
                continue
            key = normal(arguments, e.schema(call.name) or {})
            yield Kept(e.run_id, e.at, call, key, arguments, result, changes)
            if kinds.get(call.name, Kind.WRITE) is Kind.WRITE and not failed(result):
                changes = (*changes, key_of(call.name, key))


@dataclass(frozen=True, slots=True)
class Near:
    """When two calls are near enough to share an answer: the same in every field but free text, and that alike by its
    words. `meaning` compares two texts by what they mean (an embedding's cosine, say) and is asked second."""

    words: float = 0.8
    meaning: Alike | None = None
    meaning_bar: float = 0.92


class Pool:
    """The recorded answers of many runs. Build it from the episodes a student may learn from, never from goldens."""

    def __init__(self, episodes: Iterable[Episode], kinds: Mapping[str, Kind], near: Near | None = None) -> None:
        self._near = near or Near()
        self._by_tool: dict[str, list[Kept]] = {}
        self._by_key: dict[str, list[Kept]] = {}
        for e in episodes:
            for k in recorded(e, kinds):
                if kinds.get(k.call.name, Kind.WRITE) is Kind.READ:
                    self._by_key.setdefault(key_of(k.call.name, k.key), []).append(k)
                self._by_tool.setdefault(k.call.name, []).append(k)
        for found in (*self._by_tool.values(), *self._by_key.values()):
            found.sort(key=lambda k: (k.at, k.run_id, k.key))

    def exact(self, name: str, key: str, at: float, without: Collection[str] = ()) -> Kept | None:
        """What another run was told by the same call. Of several, the one nearest in time: documents and prices
        change. `without` names runs that may not be used."""
        found = [k for k in self._by_key.get(key_of(name, key), ()) if k.run_id not in without]
        return min(found, key=lambda k: abs(k.at - at), default=None)

    def near(
        self, name: str, arguments: Arguments, schema: Mapping[str, object], also: Sequence[Kept] = (),
        without: Collection[str] = (),
    ) -> Kept | None:  # fmt: skip
        """The recorded call most like this one, if any is near enough. `also` are the run's own calls, which win a
        tie."""
        found = [*also, *(k for k in self._by_tool.get(name, ()) if k.run_id not in without)]
        for alike, bar in ((words_alike, self._near.words), (self._near.meaning, self._near.meaning_bar)):
            if alike is None or not found:
                continue
            scores = [nearness(arguments, k.arguments, schema, alike) for k in found]
            best = max(range(len(found)), key=scores.__getitem__)  # the first of equals
            if scores[best] >= bar:
                return found[best]
        return None

    def examples(self, name: str, most: int, without: Collection[str] = ()) -> list[Kept]:
        """Recorded calls to show a simulator, spread over all there are."""
        found = [k for k in self._by_tool.get(name, ()) if k.run_id not in without]
        step = max(1.0, len(found) / most)
        return [found[int(i * step)] for i in range(min(most, len(found)))]
