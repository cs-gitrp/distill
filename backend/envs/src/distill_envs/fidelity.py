"""Measures how far each way of answering a tool can be believed, and opens it only where it holds (EVALS §6).

Recorded runs are held out and the teacher's own calls are asked again. The truth is what the tool said then. **Nothing
of the held-out run is in the pool it is answered from**, and nothing of another run in the same conversation: people
ask the same thing twice there, and the copy would answer for the original.

- **F0:** the live tool is asked, twice in two processes. It has to say what was recorded, and the same both times.
- **F1:** another run's recording of the very same call. This also finds the tool that was declared to depend on
  nothing but its arguments and does.
- **F2:** the nearest recorded call, for the held-out calls and for rewordings of them. A call that has an exact
  recording is left out, or this would measure F1 again.
- **F3:** the simulator, which sees the declaration and other runs' calls.

A way that answers too few calls to tell is as closed as one that answers wrongly. The bars are in `evals/bars/`.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from distill_envs.arguments import Arguments, Schema, leaves, normal, read_json, same, words
from distill_envs.episodes import Episode
from distill_envs.live import Live, Unavailable
from distill_envs.replay import Kept, Kind, Near, Pool, recorded
from distill_envs.session import Level
from distill_envs.simulate import EXAMPLES, Simulator

RESAMPLES = 2_000
PROSE = 5  # words; a text this long can say the same in other words
Equivalent = Callable[[str, str], bool]  # whether two texts say the same

MEASURED = (Level.LIVE, Level.EXACT, Level.NEAR, Level.SIMULATED)


@dataclass(frozen=True, slots=True)
class Bar:
    """What a way of answering has to reach for one tool."""

    fields: float  # the share of single values that agree
    text: float  # the share of prose that agrees word for word, or by a judge that was checked against people
    whole: float  # the share of answers that agree in every value: one wrong field in twenty can be the one that counts
    calls: int  # it answered, at least
    runs: int  # they came from, at least


@dataclass(frozen=True, slots=True)
class Agreement:
    """One answer against the truth: how many single values there are on either side, and how many are the same."""

    fields: int
    same_fields: int
    texts: int
    same_texts: int

    @property
    def whole(self) -> bool:
        return self.same_fields == self.fields and self.same_texts == self.texts


def compare(truth: str, answer: str, equivalent: Equivalent | None = None) -> Agreement:
    """Both as JSON, value by value; a value only one side has counts as wrong. Two plain texts are one value. Prose is
    counted apart, since it can be right in other words."""
    if (a := _structure(truth)) is None or (b := _structure(answer)) is None:
        a, b = {(): truth}, {(): answer}
    fields = same_fields = texts = same_texts = 0
    for path in a.keys() | b.keys():
        x, y = a.get(path, _Missing), b.get(path, _Missing)
        prose = any(isinstance(v, str) and len(words(v)) >= PROSE for v in (x, y))
        agree = same(x, y) if _Missing not in (x, y) else False
        if prose:
            texts += 1
            if not agree and equivalent and isinstance(x, str) and isinstance(y, str):
                agree = equivalent(x, y)
            same_texts += agree
        else:
            fields += 1
            same_fields += agree
    return Agreement(fields, same_fields, texts, same_texts)


class _Missing:
    pass


def _structure(text: str) -> dict[tuple[str | int, ...], Any] | None:
    try:
        value = read_json(text)
    except ValueError:
        return None
    return dict(leaves(value)) if isinstance(value, dict | list) else None


@dataclass(frozen=True, slots=True)
class Measured:
    """How one way of answering did for one tool."""

    asked: int
    answered: int
    runs: int  # the answered calls came from
    fields: float | None  # share that agrees; None when there were none
    fields_95: tuple[float, float] | None  # whole runs drawn again
    text: float | None
    text_95: tuple[float, float] | None
    whole: float | None
    whole_95: tuple[float, float] | None
    steady: bool | None = None  # F0 only: the same answer twice

    def passes(self, bar: Bar) -> bool:
        if self.answered < bar.calls or self.runs < bar.runs or self.steady is False:
            return False
        shares = ((self.fields, bar.fields), (self.text, bar.text), (self.whole, bar.whole))
        return all(share is None or share >= least for share, least in shares)


Report = dict[str, dict[Level, Measured]]


@dataclass(slots=True)
class Ways:
    """What there is to measure besides the recordings."""

    live: Callable[[], Live] | None = None  # makes a new process each time
    simulator: Simulator | None = None
    near: Near | None = None
    equivalent: Equivalent | None = None  # for prose, only a judge that was checked against people


@dataclass(frozen=True, slots=True)
class _Held:
    """One recorded call to ask again."""

    kept: Kept
    schema: Schema
    before: tuple[tuple[str, str, str], ...]  # what its run had called by then
    without: frozenset[str]  # runs that may not answer for it


def measure(episodes: Sequence[Episode], kinds: Mapping[str, Kind], ways: Ways | None = None, seed: int = 0) -> Report:
    """Every way for every tool that may be answered by it at all: a tool that changes something never is, and one that
    reads what the run changed only by a simulation."""
    ways = ways or Ways()
    pool = Pool(episodes, kinds, ways.near)
    out: Report = {}
    for tool, asked in sorted(_held(episodes, kinds).items()):
        kind = kinds.get(tool, Kind.WRITE)
        if kind is Kind.WRITE:
            continue
        found: dict[Level, Measured] = {}
        if kind is Kind.READ:
            if ways.live:
                found[Level.LIVE] = _live(asked, ways.live, ways.equivalent, seed)
            exact = [(h.kept, _exact(pool, h, h.kept.arguments)) for h in asked]
            found[Level.EXACT] = _tally(exact, ways.equivalent, seed)
            unseen = [(h, a) for h in asked for a in _said(h.kept, seed) if _exact(pool, h, a) is None]
            near = [(h.kept, _near(pool, h, a)) for h, a in unseen]
            found[Level.NEAR] = _tally(near, ways.equivalent, seed)
        if ways.simulator:
            played = [(h.kept, _played(ways.simulator, pool, h, seed)) for h in asked]
            found[Level.SIMULATED] = _tally(played, ways.equivalent, seed)
        out[tool] = found
    return out


def allowed(report: Report, bars: Mapping[Level, Bar]) -> dict[str, frozenset[Level]]:
    """The ways that hold for each tool, for `session.Tools`."""
    return {
        tool: frozenset(level for level, m in found.items() if level in bars and m.passes(bars[level]))
        for tool, found in report.items()
    }


def _held(episodes: Iterable[Episode], kinds: Mapping[str, Kind]) -> dict[str, list[_Held]]:
    """Every recorded call, by tool."""
    talks: dict[str, set[str]] = {}
    for e in (kept := list(episodes)):
        talks.setdefault(e.conversation or f"run:{e.run_id}", set()).add(e.run_id)
    out: dict[str, list[_Held]] = {}
    for e in kept:
        before: tuple[tuple[str, str, str], ...] = ()
        without = frozenset(talks[e.conversation or f"run:{e.run_id}"])
        for k in recorded(e, kinds):
            out.setdefault(k.call.name, []).append(_Held(k, e.schema(k.call.name) or {}, before, without))
            before = (*before, (k.call.name, k.call.arguments, k.result))
    return out


def _exact(pool: Pool, h: _Held, arguments: Arguments) -> str | None:
    found = pool.exact(h.kept.call.name, normal(arguments, h.schema), h.kept.at, h.without)
    return found.result if found else None


def _near(pool: Pool, h: _Held, arguments: Arguments) -> str | None:
    found = pool.near(h.kept.call.name, arguments, h.schema, without=h.without)
    return found.result if found else None


def _said(k: Kept, seed: int) -> Iterator[Arguments]:
    """The call as it was, and once more with its texts put a little differently: capitals, spaces, a full stop, two
    words changing places. What a student does, without changing what is asked."""
    yield k.arguments
    r = random.Random(f"{seed}{k.run_id}{k.key}")  # noqa: S311 (not for secrets)

    def reword(value: Any) -> Any:
        if isinstance(value, dict):
            return {n: reword(v) for n, v in value.items()}
        if isinstance(value, list):
            return [reword(v) for v in value]
        return _reworded(value, r) if isinstance(value, str) and len(words(value)) >= 3 else value

    other = reword(k.arguments)
    if other != k.arguments:
        yield other


def _reworded(text: str, r: random.Random) -> str:
    parts = text.split()
    at = r.randrange(len(parts) - 1) if len(parts) > 1 else 0
    swapped = [*parts[:at], *reversed(parts[at : at + 2]), *parts[at + 2 :]]
    full_stop = text.rstrip("?.!") + "."
    return r.choice((text.upper(), text.capitalize() + " ", "  ".join(parts), full_stop, " ".join(swapped)))


def _played(sim: Simulator, pool: Pool, h: _Held, seed: int) -> str | None:
    tool = h.kept.call.name
    return sim.answer(tool, h.schema, h.kept.arguments, pool.examples(tool, EXAMPLES, h.without), h.before, seed)


def _live(asked: Sequence[_Held], make: Callable[[], Live], equivalent: Equivalent | None, seed: int) -> Measured:
    def go() -> list[str | None]:
        live, out = make(), list[str | None]()
        try:
            for h in asked:
                try:
                    out.append(live.call(h.kept.call.name, h.kept.arguments))
                except Unavailable:
                    out.append(None)
            return out
        finally:
            live.close()

    first, second = go(), go()
    return _tally([(h.kept, x) for h, x in zip(asked, first, strict=True)], equivalent, seed, steady=first == second)


def _tally(
    pairs: Sequence[tuple[Kept, str | None]], equivalent: Equivalent | None, seed: int, steady: bool | None = None
) -> Measured:
    by_run: dict[str, list[Agreement]] = {}
    for k, answer in pairs:
        if answer is not None:
            by_run.setdefault(k.run_id, []).append(compare(k.result, answer, equivalent))
    answers = list(by_run.values())
    fields, fields_95 = _share([(sum(a.fields for a in x), sum(a.same_fields for a in x)) for x in answers], seed)
    text, text_95 = _share([(sum(a.texts for a in x), sum(a.same_texts for a in x)) for x in answers], seed)
    whole, whole_95 = _share([(len(x), sum(a.whole for a in x)) for x in answers], seed)
    answered = sum(map(len, answers))
    return Measured(len(pairs), answered, len(answers), fields, fields_95, text, text_95, whole, whole_95, steady)


def _share(runs: Sequence[tuple[int, int]], seed: int) -> tuple[float | None, tuple[float, float] | None]:
    """The share that agrees and its 95% interval. Calls of one run rise and fall together, so whole runs are drawn."""
    counted = [r for r in runs if r[0]]
    if not counted:
        return None, None
    r, shares = random.Random(seed), []  # noqa: S311
    for _ in range(RESAMPLES):
        drawn = r.choices(counted, k=len(counted))
        shares.append(sum(s for _, s in drawn) / sum(n for n, _ in drawn))
    shares.sort()
    whole = sum(s for _, s in counted) / sum(n for n, _ in counted)
    return whole, (shares[int(0.025 * RESAMPLES)], shares[int(0.975 * RESAMPLES) - 1])


def written(report: Report, bars: Mapping[Level, Bar]) -> dict[str, Any]:
    """The report for a file in `results/`, with what each number decides."""
    return {
        tool: {
            level.value: {**asdict(m), "open": m.passes(bars[level]) if level in bars else False}
            for level, m in found.items()
        }
        for tool, found in report.items()
    }


def read_bars(file: Mapping[str, Any]) -> dict[Level, Bar]:
    """The bars of a file in `evals/bars/`."""
    return {Level(level): Bar(**bar) for level, bar in file["levels"].items()}
