"""Makes up the traffic of one slice, with or without a drift in it. For tools/measure_drift.py and tests: nothing here
is real, and every word comes from evals/drift.

A slice has 28 days its model learnt from and then the days that are looked at. Its people have a language, topics, a
length and hours of their own; a few come nearly every day, most hardly ever, and new ones keep coming. At the weekend
there are fewer of them, and other ones. On many days one topic is on everybody's mind.
"""

# ruff: noqa: S311 (made-up data)

from __future__ import annotations

import json
import math
import random
import zlib
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

from distill_core.store import DAY
from distill_evals.drift_calls import Cut, Told

FOLDER = Path(__file__).resolve().parents[2] / "evals" / "drift"
START = 1_790_000_000.0 - 1_790_000_000.0 % DAY  # a midnight
LEARN = 28  # days
EACH, MOST = 20, 5_000  # as distill_control.drift reads the store: calls of one person a day, and calls in all
MODEL = "small-0123456789ab"
MAIN, ALSO = "en", ("hinglish", "hi")
DRIFTS = (
    "length", "language_mix", "topic", "outcomes", "new_tool", "new_language", "prompt_inside", "prompt_outside",
    "slow",
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class Plan:
    half: str  # which texts
    seed: int
    people: int  # on an ordinary weekday
    app: int = 0
    days: int = 28  # after the ones the model learnt from
    drift: str | None = None
    size: float = 0.0  # times as long, or a share from 0 to 1
    from_day: float = 0.0  # after the model's own days
    burst_on: int | None = None  # one person sends 5 times what everybody else does
    silent_on: tuple[int, ...] = ()
    small_from: float | None = None  # the small model answers from here on
    named: bool = True
    calm: bool = False  # every day is like the others


@dataclass(slots=True)
class Person:
    name: str
    office: bool
    language: str
    topics: tuple[str, ...]
    length: float
    luck: float
    often: float
    draw: float  # decides whether a drift reaches this person


@dataclass(slots=True)
class Talk:
    """One conversation. Its texts are only written when somebody asks for them."""

    seed: str
    person: Person
    at: float
    language: str
    topic: str
    length: float
    calls: int
    times: list[float]
    stranger: bool = False
    said: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Row:
    id: int
    at: float
    who: str
    talk: Talk = field(repr=False)
    n: int
    order: int


class Traffic:
    def __init__(self, plan: Plan) -> None:
        self.plan = plan
        self.texts: dict[str, Any] = _texts(plan.half)
        self.app: dict[str, Any] = self.texts["apps"][plan.app % len(self.texts["apps"])]
        self.until = START + LEARN * DAY
        self.onset = self.until + plan.from_day * DAY
        r = self._r = random.Random(f"{plan.half}|{plan.seed}")
        also = r.uniform(0.15, 0.45)
        part = r.uniform(0.3, 0.7)
        self.languages = {MAIN: 1 - also, ALSO[0]: also * part, ALSO[1]: also * (1 - part)}
        names = list(self.texts["topics"])
        self.liked = [[r.gammavariate(1.5, 1) for _ in names] for _ in range(2)]  # at home, in the office
        self.names = names
        self.weekend = 1.0 if plan.calm else r.uniform(0.2, 1.0)
        self.wordy = r.uniform(0.4, 1.6)
        self.good = 0.85
        self.outcomes: list[Told] = []
        self.rows: list[Row] = []
        self._people = [self._person(f"p{n}") for n in range(8 * plan.people)]
        want = 0.7 * plan.people
        scale = want / sum(p.often for p in self._people)
        for p in self._people:
            p.often = min(0.95, p.often * scale)
        for day in range(LEARN + plan.days):
            self._day(day)
        self.rows.sort(key=lambda row: row.at)
        self._at = [row.at for row in self.rows]

    @property
    def cut(self) -> Cut:
        return Cut(self.app["opening"], self.app["ending"], MODEL)

    def between(self, since: float, until: float, most: int = MOST, each: int = EACH) -> tuple[list[Row], float]:
        """A sample as `TraceStore.asked` draws it, and which share of all calls it is."""
        rows = self.rows[bisect_right(self._at, since) : bisect_right(self._at, until)]
        by: defaultdict[tuple[str, int], list[Row]] = defaultdict(list)
        for row in rows:
            by[row.who, int(row.at // DAY)].append(row)
        kept: list[Row] = []
        for unit in sorted(by, key=lambda u: zlib.crc32(f"{u[0]}|{u[1]}".encode())):
            mine = sorted(by[unit], key=lambda x: x.order)[:each]
            if len(kept) + len(mine) > most:
                break
            kept += mine
        return sorted(kept, key=lambda x: x.at), len(kept) / max(1, len(rows))

    def told(self, since: float, until: float) -> list[Told]:
        return [t for t in self.outcomes if since < t.at <= until]

    def asked(self, row: Row) -> dict[str, Any]:
        """The row as the store gives it."""
        t, drift = row.talk, self._drift_at(row.at)
        while len(t.said) <= row.n:
            t.said.append(self._message(t, len(t.said)))
        small = self.plan.small_from is not None and row.at >= self.until + self.plan.small_from * DAY
        return {
            "id": str(row.id),
            "at": row.at,
            "person": row.who if self.plan.named else None,
            "conversation": t.seed if self.plan.named else None,
            "run": t.seed,
            "route": f"student:{MODEL}" if small else "original",
            "request": json.dumps(self._request(t, row.n, drift, small), ensure_ascii=False),
        }

    # people and days

    def _person(self, name: str) -> Person:
        r = self._r
        office = r.random() < 0.6
        shift = 0.0 if self.plan.calm else (0.08 if office else -0.12)
        main = min(0.95, self.languages[MAIN] + shift)
        x = r.random()
        rest = x < main + (1 - main) * self.languages[ALSO[0]] / (self.languages[ALSO[0]] + self.languages[ALSO[1]])
        language = MAIN if x < main else ALSO[0] if rest else ALSO[1]
        liked = self.liked[0 if self.plan.calm else office]
        topics = tuple(r.choices(self.names, liked, k=2))
        length = r.lognormvariate(0, 0.4) * (1.0 if self.plan.calm or office else 0.8)
        return Person(name, office, language, topics, length, r.betavariate(8, 8), r.paretovariate(1.3), r.random())

    def _drift_at(self, at: float) -> float:
        """How much of the drift there is by then: 0 to 1, or how far a slow one has got."""
        if self.plan.drift is None or at < self.onset:
            return 0.0
        if self.plan.drift == "slow":
            return min(1.0, (at - self.onset) / (28 * DAY))
        return 1.0

    def _day(self, day: int) -> None:
        r, after = self._r, day - LEARN
        if after in self.plan.silent_on:
            return
        weekend = day % 7 in (5, 6)
        shock = None if self.plan.calm or r.random() < 0.5 else (r.choice(self.names), r.uniform(0, 0.25))
        busy = 1.0 if self.plan.calm else r.lognormvariate(0, 0.12)

        def comes(p: Person) -> float:
            if not weekend:
                return busy
            return busy * (self.weekend if p.office else min(1.0, self.weekend * 1.6))

        here = [p for p in self._people if r.random() < p.often * comes(p)]
        new = int(0.3 * self.plan.people + r.random())
        strangers = [self._person(f"n{day}-{i}") for i in range(new)]
        here += [p for p in strangers if r.random() < comes(p)]
        for p in here:
            for k in range(1 + (r.random() < 0.25)):
                self._talk(p, day, f"{p.name}|{day}|{k}", shock)
        if after == self.plan.burst_on:
            self._burst(day)

    def _talk(self, p: Person, day: int, name: str, shock: tuple[str, float] | None) -> None:
        r, plan = self._r, self.plan
        hour = r.gauss(13, 3) if p.office else r.gauss(18.5, 3.5)
        at = START + (day + min(23.9, max(0.0, hour)) / 24) * DAY
        drift, language, topic = self._drift_at(at), p.language, r.choice(p.topics)
        if shock and r.random() < shock[1]:
            topic = shock[0]
        moved = p.draw < drift * plan.size
        if plan.drift in ("language_mix", "slow") and drift and p.language == MAIN:
            # of all people `size` change, and only those who used the main language can
            language = ALSO[1] if p.draw < drift * plan.size / self.languages[MAIN] else language
        elif plan.drift == "new_language" and moved:
            language = "strange"
        elif plan.drift == "topic" and drift and r.random() < drift * plan.size:
            topic = "new"
        longer = plan.size if plan.drift == "length" and drift else 1.0
        n = 1
        while n < 8 and r.random() < 0.45:
            n += 1
        times = [at + i * 70.0 for i in range(n)]
        self._add(Talk(f"{plan.seed}|{name}", p, at, language, topic, longer, n, times))
        good = self.good - (plan.size if plan.drift == "outcomes" and drift else 0.0)
        ok = r.random() < min(1.0, max(0.0, good + 0.5 * (p.luck - 0.5)))
        who = p.name if plan.named else f"{plan.seed}|{name}"
        self.outcomes.append(Told(at + r.expovariate(1 / (4 if ok else 1) / 3600), who, "success", float(ok)))

    def _burst(self, day: int) -> None:
        r = random.Random(f"{self.plan.seed}|burst")  # of its own: the slice without a burst has the same days
        today = sum(START + day * DAY <= row.at < START + (day + 1) * DAY for row in self.rows)
        p = Person("one busy person", True, MAIN, ("new",), 1.0, 0.5, 1.0, 0.5)
        for k in range(math.ceil(5 * today / 8)):
            at = START + (day + r.random() * 0.98) * DAY
            times = [at + i for i in range(8)]
            self._add(Talk(f"{self.plan.seed}|burst|{day}|{k}", p, at, "strange", "new", 4.0, 8, times, stranger=True))

    def _add(self, t: Talk) -> None:
        for n, at in enumerate(t.times):
            order = zlib.crc32(f"{t.seed}|{n}".encode())
            self.rows.append(Row(len(self.rows), at, t.person.name if self.plan.named else t.seed, t, n, order))

    # words

    @cached_property
    def _strange(self) -> str:
        return str(sorted(self.texts["strangers"])[self.plan.seed % 2])

    @cached_property
    def _new_topic(self) -> dict[str, list[str]]:
        names = sorted(self.texts["new_topics"])
        return dict(self.texts["new_topics"][names[self.plan.seed % len(names)]])

    def _message(self, t: Talk, n: int) -> str:
        r = random.Random(f"{t.seed}|{n}")
        more = int(r.expovariate(1 / (self.wordy * t.person.length)) + 0.3)
        if t.language == "strange":
            words = [r.choice(self.texts["strangers"][self._strange]) for _ in range(1 + more)]
            return " ".join(w.replace("{x}", str(r.randrange(2, 90))) for w in words * max(1, int(t.length)))
        things = (self._new_topic if t.topic == "new" else self.texts["topics"][t.topic])[t.language]

        def fill(frame: str) -> str:
            return frame.replace("{n}", r.choice(things)).replace("{x}", str(r.randrange(2, 9_000)))

        frames, details = self.texts["frames"][t.language], self.texts["details"][t.language]
        said = " ".join([*(fill(r.choice(details)) for _ in range(more)), fill(r.choice(frames))])
        target = t.length * len(said)
        while len(said) < target - 20:
            said = f"{fill(r.choice(details))} {said}"
        return said

    def _request(self, t: Talk, n: int, drift: float, small: bool) -> dict[str, Any]:
        app, r = self.app, random.Random(f"{t.seed}|{n}|answers")
        inside, outside = (drift and self.plan.drift == f"prompt_{where}" for where in ("inside", "outside"))
        opening = app["new_opening" if outside else "opening"]
        answers = [r.choice(self.texts["answers"]).replace("{x}", str(r.randrange(2, 90))) for _ in range(n)]
        out: dict[str, Any] = {"model": MODEL if small else "big", "temperature": 0}
        if "before" not in app:  # everything in one message
            past = "".join(f"user: {q}\nassistant: {a}\n" for q, a in zip(t.said, answers, strict=False))
            out["messages"] = [{"role": "user", "content": f"{opening}{past}user: {t.said[n]}{app['ending']}"}]
            if inside:
                out["response_format"] = {"type": "json_object"}
        else:
            before = app["new_before" if inside else "before"]
            past_ = [
                m
                for q, a in zip(t.said, answers, strict=False)
                for m in ({"role": "user", "content": q}, {"role": "assistant", "content": a})
            ]
            asked = {"role": "user", "content": f"{before}{t.said[n]}{app['after']}"}
            out["messages"] = [{"role": "system", "content": opening + app["ending"]}, *past_, asked]
        if "schema" in app:
            schema = {"name": app["schema"], "schema": {"type": "object"}}
            out["response_format"] = {"type": "json_schema", "json_schema": schema}
        tools = list(app.get("tools", []))
        if self.plan.drift == "new_tool" and drift:
            tools.append(app.get("new_tool", "new_tool"))
        if tools:
            out["tools"] = [{"type": "function", "function": {"name": name, "parameters": {}}} for name in tools]
        return out


_READ: dict[str, dict[str, Any]] = {}


def _texts(half: str) -> dict[str, Any]:
    if half not in _READ:
        _READ[half] = json.loads((FOLDER / f"{half}.json").read_text(encoding="utf-8"))
    return _READ[half]
