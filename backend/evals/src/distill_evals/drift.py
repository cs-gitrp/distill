"""Whether a slice's calls still look like the ones its small model learnt from and was examined on (K1).

An exam says nothing about questions unlike its own. So the calls of the last day and of the last 7 days are compared
with those of the time the model learnt from: how long they are, in which language, in which words, which tools they
offer, whether the app's instructions are the same, and how the app says its runs went.

- **People count, not calls.** Everything a person sent in one day weighs as much as one message of somebody else. One
  busy person changes nothing, and twenty calls of one conversation aren't twenty opinions.
- **Days differ by themselves.** A Sunday isn't a Tuesday. How much the model's own days differed from each other is
  part of what counts as usual.
- **Sure and large.** With enough people any trifle is certain, and with few of them anything looks large. Only a change
  that is both is called drift.
- **"Can't tell" is an answer.** Without text, with few people, or with too few days to know what is usual, no check
  says that all is well.

`hard` is something the model has never seen: a tool, a language, other instructions around the question. No statistics
are needed for that, only enough people that it is no accident. A language is typed by people and not set by the app, so
there it takes more of them, and an app that says who they are.

This module only measures. What follows from it is up to `distill_control.drift`.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from distill_evals.drift_calls import UNCLEAR, Call, Told, pieces_of
from distill_evals.drift_counting import DAY, RARE, SEVERAL, Change, Floats, Units, above, bags, change, unlike
from distill_evals.drift_learnt import FEW, LEAST_DAYS, LEAST_PEOPLE, Learnt, Said, one_each, shared

WINDOWS = (1, 7)  # days looked at
ALARM = 0.0003  # chance that one look calls the calls drifted though nothing changed, over all its questions
ALARM_OUTCOMES = 0.001  # a run went well or it didn't, which tells less than a text: a fall would be seen too late
LEAST = 0.10  # a smaller change is no drift, however certain
LEAST_RARE, LEAST_UNLIKE = 0.12, 0.25  # the same for words: on some days up to 19 in 100 more people talk of one thing
LARGE = 0.30  # a check that would have missed even this much has seen nothing
MANY, SHARE = 10, 0.05  # people, and share of them: a language is something users choose

Answer = Literal["ok", "drifted", "can't tell"]
Verdict = Literal["ok", "soft", "hard", "can't tell"]
INPUTS = ("length", "language", "words", "tools", "prompt")
CHECKS = (*INPUTS, "outcomes")


@dataclass(frozen=True, slots=True)
class Finding:
    check: str
    answer: Answer
    says: str  # for the owner of the app
    before: float | None = None
    now: float | None = None
    by: float | None = None  # how far apart, from 0 to 1
    chance: float | None = None  # of seeing this much though nothing changed
    calls: tuple[int, int] = (0, 0)  # before, now
    people: tuple[int, int] = (0, 0)
    days: int | None = None  # looked at
    never_seen: bool = False


@dataclass(frozen=True, slots=True)
class Report:
    at: float
    verdict: Verdict
    findings: tuple[Finding, ...]  # one for each of CHECKS

    @property
    def drifted(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.answer == "drifted")

    @property
    def says(self) -> str:
        return " ".join(f.says for f in self.drifted or self.findings)


# looking


@dataclass(frozen=True, slots=True)
class Window:
    days: int
    calls: list[Call]
    said: list[Said]
    units: Units


def look(
    learnt: Learnt,
    recent: Sequence[Call],
    now: float,
    outcomes: Sequence[Told] = (),
    said: Sequence[Said] | None = None,
    kept_text: bool = True,
    part: float = 1.0,
) -> Report:
    """`recent` are the task's calls since `learnt.until`, or the share `part` of them. `said` is `own_words` of each,
    when that is known already."""
    pairs = list(zip(recent, said or [learnt.own_words(c) for c in recent], strict=True))
    windows, whole_days = [], (now - learnt.until) / DAY
    for days in WINDOWS:
        mine = [(c, s) for c, s in pairs if c.inside and max(learnt.until, now - days * DAY) < c.at <= now]
        calls = [c for c, _ in mine]
        windows.append(Window(days, calls, [s for _, s in mine], Units.of_calls(calls, now)))
        if whole_days <= days:  # a longer window would hold the same calls
            break
    lately = [c for c in recent if max(learnt.until, now - DAY) < c.at <= now]
    findings = [
        _best([check(learnt, w, whole_days) for w in windows])
        for check in (_length, _language, _words, _tools, _prompt)
    ]
    if not kept_text:
        why = "Only counts are kept of these calls, not what was written."
        findings = [Finding(check, "can't tell", why) for check in INPUTS]
    elif (outside := _outside(learnt, lately, now, whole_days, part)) and findings[-1].answer != "drifted":
        findings[-1] = outside
    findings.append(_outcomes(learnt, outcomes, now, whole_days))
    if any(f.never_seen for f in findings):
        verdict: Verdict = "hard"
    elif any(f.answer == "drifted" for f in findings):
        verdict = "soft"
    else:
        verdict = "can't tell" if any(f.answer == "can't tell" for f in findings[: len(INPUTS)]) else "ok"
    return Report(now, verdict, tuple(findings))


def _best(found: Sequence[Finding]) -> Finding:
    """The one that says most: never seen, then drift, then all well, over whichever window."""
    order = {"drifted": 1, "ok": 2, "can't tell": 3}
    return min(found, key=lambda f: (0 if f.never_seen else order[f.answer], f.chance or 0.0))


Sentence = Callable[[Change], str]
Question = tuple[Floats, Floats, Sentence, float]  # per unit: before and now; what to say of a change; the least one


def _ask(check: str, learnt: Learnt, w: Window, whole_days: float, questions: Sequence[Question], fine: str) -> Finding:
    """Compares shares or averages, one per question, and reports the one that changed most surely."""
    if why := _too_little(learnt.units, w.units, whole_days):
        return Finding(check, "can't tell", why, **_sides(learnt.units, w))
    limit = ALARM / len(CHECKS) / len(WINDOWS) / max(1, len(questions))
    found = [(change(y0, learnt.units, y1, w.units), says, least) for y0, y1, says, least in questions]
    return _judge(check, found, limit, fine, **_sides(learnt.units, w))


Changed = tuple[Change, Sentence, float]


def _judge(check: str, found: Sequence[Changed], limit: float, fine: str, **sides: Any) -> Finding:
    if not found:
        return Finding(check, "ok", fine, **sides)
    drifted = [(c, says) for c, says, least in found if c.chance < limit and abs(c.by) >= least]
    if drifted:
        c, says = min(drifted, key=lambda x: (x[0].chance, -abs(x[0].by)))
        return Finding(check, "drifted", says(c), c.before, c.now, abs(c.by), c.chance, **sides)
    c = min((c for c, *_ in found), key=lambda c: c.chance)
    needed = _z(limit) + 1  # standard errors, to see a change five times out of six
    if max(c.se for c, *_ in found) * needed > LARGE:
        why = f"Too few people to tell: only a change of more than {LARGE:.0%} would show."
        return Finding(check, "can't tell", why, c.before, c.now, abs(c.by), c.chance, **sides)
    return Finding(check, "ok", fine, c.before, c.now, abs(c.by), c.chance, **sides)


def _z(p: float) -> float:
    low, high = 0.0, 40.0
    for _ in range(60):
        z = (low + high) / 2
        low, high = (z, high) if math.erfc(z / math.sqrt(2)) > p else (low, z)
    return high


def _too_little(before: Units, now: Units, whole_days: float) -> str | None:
    if before.people < LEAST_PEOPLE:
        return f"Calls of only {before.people} people are left from the time the model learnt from."
    if before.days < LEAST_DAYS:
        return f"The model learnt from {before.days} days. That is too few to know how much days differ by themselves."
    if whole_days < 1:
        return "Less than a day has passed since the time the model learnt from."
    if now.people < LEAST_PEOPLE:
        return f"Only {now.people} people sent something. It takes {LEAST_PEOPLE}."
    return None


def _sides(before: Units, w: Window) -> dict[str, Any]:
    return {"calls": (len(before.of), len(w.calls)), "people": (before.people, w.units.people), "days": w.days}


def _length(learnt: Learnt, w: Window, whole_days: float) -> Finding:
    sizes = np.array([c.size for c in w.calls], dtype=np.float64)
    before = np.array([c.size for c in learnt.calls], dtype=np.float64)

    def typical(_: Change) -> str:
        times = float(np.median(sizes)) / max(1.0, float(np.median(before)))
        how = f"about {times:.1f} times as long as" if times >= 1 else f"only {times:.0%} as long as"
        return f"What the model gets is now {how} what it learnt from."

    def longest(c: Change) -> str:
        return f"{c.now:.0%} of what the model gets is longer than nearly everything it learnt from ({c.before:.0%})."

    questions: list[Question] = []
    if len(before) and len(sizes):
        far = float(np.quantile(before, 0.95))
        old, new = learnt.units.average, w.units.average
        questions = [
            (old(above(learnt.sizes, before)), new(above(learnt.sizes, sizes)), typical, LEAST),
            (old((before > far).astype(np.float64)), new((sizes > far).astype(np.float64)), longest, LEAST),
        ]
    return _ask("length", learnt, w, whole_days, questions, "Messages are about as long as before.")


def _language(learnt: Learnt, w: Window, whole_days: float) -> Finding:
    before, now = ([language for language, _ in said] for said in (learnt.said, w.said))
    if (new := _new_language(learnt, w, before, now)) is not None:
        return new
    questions: list[Question] = []
    for name in sorted({*before, *now}):

        def says(c: Change, name: str = name) -> str:
            return f"{c.now:.0%} of what people write is now in {name}. It was {c.before:.0%}."

        shares = learnt.units.average(_is(before, name)), w.units.average(_is(now, name))
        questions.append((*shares, says, LEAST))
    return _ask("language", learnt, w, whole_days, questions, "People write in the same languages as before.")


def _new_language(learnt: Learnt, w: Window, before: list[str], now: list[str]) -> Finding | None:
    if learnt.units.people < LEAST_PEOPLE or not learnt.whole:
        return None
    for name, _ in Counter(n for n in now if n != UNCLEAR).most_common():
        was, share = (float(u.average(_is(x, name)).mean()) for u, x in ((learnt.units, before), (w.units, now)))
        people = len({c.who for c, n in zip(w.calls, now, strict=True) if n == name and c.named})
        if was < RARE and people >= MANY and share >= SHARE:
            says = f"{people} people ({share:.0%}) write in {name}. The model has {_ever(was)} seen {name}."
            return _new("language", says, was, share, _sides(learnt.units, w))
    return None


def _is(values: Sequence[str], name: str) -> Floats:
    return np.array([v == name for v in values], dtype=np.float64)


def _words(learnt: Learnt, w: Window, whole_days: float) -> Finding:
    if _too_little(learnt.units, w.units, whole_days):
        return _ask("words", learnt, w, whole_days, [], "")
    vocabulary = dict(learnt.vocabulary)
    today = bags(w.calls, [words for _, words in w.said], w.units, vocabulary)

    def new(c: Change) -> str:
        now = f"{c.now:.0%} of people write about things the model has rarely seen."
        return f"{now} On an ordinary day it was {c.before:.0%}."

    def other(c: Change) -> str:
        now = f"{c.now:.0%} of people write unlike most of those the model learnt from."
        return f"{now} On an ordinary day it was {c.before:.0%}."

    least, now = (LEAST_RARE, LEAST_UNLIKE), unlike(learnt.bags, today, len(vocabulary))
    questions = list(zip(learnt.unlike, now, (new, other), least, strict=True))
    return _ask("words", learnt, w, whole_days, questions, "People write about the same things as before.")


def _tools(learnt: Learnt, w: Window, whole_days: float) -> Finding:
    before = Counter(t for c in learnt.calls for t in c.tools)
    now = Counter(t for c in w.calls for t in c.tools)
    for tool, n in now.most_common() if learnt.whole and learnt.calls else ():
        whose = {c.who for c in w.calls if tool in c.tools}
        was, share = before[tool] / len(learnt.calls), n / len(w.calls)
        if _is_new(was, share) and _no_slip(len(whose), n):
            says = f"The app now offers the tool {_named(tool)}. The model has {_ever(was)} seen it."
            return _new("tools", says, was, share, _sides(learnt.units, w))
    questions: list[Question] = []
    for tool, _ in (before + now).most_common(20):

        def says_tool(c: Change, tool: str = tool) -> str:
            return f"The tool {_named(tool)} is offered in {c.now:.0%} of the calls. It was {c.before:.0%}."

        shares = learnt.units.average(_has(learnt.calls, tool)), w.units.average(_has(w.calls, tool))
        questions.append((*shares, says_tool, LEAST))
    fine = "The app offers the same tools as before." if before or now else "The app offers no tools, as before."
    return _ask("tools", learnt, w, whole_days, questions, fine)


def _no_slip(people: int, calls: int) -> bool:
    """Several people, or many calls in an app that says "robot" for everybody."""
    return people >= SEVERAL or calls >= LEAST_PEOPLE


def _is_new(was: float, share: float) -> bool:
    """Not there before, or so rarely that somebody may just have tried it out."""
    return was == 0 or (was < RARE and share >= SHARE)


def _ever(was: float) -> str:
    return "hardly ever" if was else "never"


def _new(check: str, says: str, was: float, share: float, sides: Mapping[str, Any]) -> Finding:
    """Something the model doesn't know. While it is in few of the calls, a trial maybe, it is told and the model stays:
    that is no reason to take it from everybody."""
    return Finding(check, "drifted", says, was, share, share - was, None, **sides, never_seen=share >= SHARE)


def _named(tool: str) -> str:
    """A name comes from the app, and what we say of it may be read by a planner: letters only, no sentences."""
    return f"'{tool}'" if re.fullmatch(r"[\w.:-]{1,64}", tool) else "with a name we don't repeat"


def _has(calls: Sequence[Call], tool: str) -> Floats:
    return np.array([tool in c.tools for c in calls], dtype=np.float64)


def _prompt(learnt: Learnt, w: Window, whole_days: float) -> Finding:
    """The app's words that the slice isn't known by: they may change, and the calls still reach the small model."""
    sides = _sides(learnt.units, w)
    if learnt.units.people < LEAST_PEOPLE:
        return Finding("prompt", "can't tell", _too_little(learnt.units, w.units, 1) or "", **sides)
    if not w.calls:
        return Finding("prompt", "can't tell", "Nobody sent anything.", **sides)
    shapes = Counter(c.shape for c in learnt.calls)
    known = {shape for shape, n in shapes.items() if n >= RARE * len(learnt.calls)}
    other = [c for c in w.calls if c.shape not in known]
    was, share = (
        sum(n for shape, n in shapes.items() if shape not in known) / len(learnt.calls),
        len(other) / len(w.calls),
    )
    if learnt.whole and _is_new(was, share) and _no_slip(len({c.who for c in other}), len(other)):
        says = "The app now asks for the answer in another form than the model learnt."
        return _new("prompt", says, was, share, sides)
    sample = one_each([c for c in w.calls if not c.cut])
    if not sample or 2 * len(learnt.uncut) < len(learnt.calls):
        return Finding("prompt", "can't tell", "In most of these texts the app's own words can't be found.", **sides)
    says = "The app writes other instructions around the question than the model learnt."
    pieces = [pieces_of(c.text) for c in sample]
    without = sum(len(learnt.always - p) >= max(FEW, len(learnt.always) / 5) for p in pieces)
    if learnt.whole and _no_slip(without, without):
        return _new("prompt", says, 0.0, without / len(sample), sides)
    # words that were only added: people may all paste the same thing, so it takes nearly everybody, and many of them
    if learnt.whole and sum(c.named for c in sample) >= LEAST_PEOPLE and len(learnt.never_had(shared(pieces))) >= FEW:
        return _new("prompt", says, 0.0, 1.0, sides)
    return Finding("prompt", "ok", "The app gives the same instructions as before.", **sides)


def _outside(learnt: Learnt, lately: Sequence[Call], now: float, whole_days: float, part: float) -> Finding | None:
    """The slice is known by the app's instructions. When the app changes those, its calls go to the original model by
    themselves, and the small one is left without work: nothing to protect anybody from, but time for a new one."""
    if not learnt.calls or whole_days < 1:
        return None
    before, today = Units.of_calls(learnt.task, learnt.until), Units.of_calls(lately, now)
    if today.people < SEVERAL:
        return None
    x0, x1 = (np.array([c.inside for c in calls], dtype=np.float64) for calls in (learnt.task, lately))
    was, is_ = float(before.average(x0).mean()), float(today.average(x1).mean())
    a_day = len(learnt.calls) / learnt.part / before.days
    if is_ > was / 2 or float(x1.sum()) / part > a_day / 2:
        return None
    says = (
        f"Only {is_:.0%} of this task's calls still come with the instructions the model learnt. It was {was:.0%}. "
        "The others already go to the original model."
    )
    sides = {"calls": (len(learnt.task), len(lately)), "people": (before.people, today.people), "days": 1}
    return Finding("prompt", "drifted", says, was, is_, was - is_, None, **sides)  # type: ignore[arg-type]


def _outcomes(learnt: Learnt, outcomes: Sequence[Told], now: float, whole_days: float) -> Finding:
    """Only a fall counts. Each outcome belongs to the day it was told: good news may take longer to come than bad."""
    found = []
    kinds = sorted({t.kind for t in learnt.outcomes})
    limit = ALARM_OUTCOMES / len(CHECKS) / len(WINDOWS) / max(1, len(kinds))
    for kind in kinds:
        old = [t for t in learnt.outcomes if t.kind == kind]
        before = Units.of_calls(old, learnt.until)
        for days in WINDOWS:
            new = [t for t in outcomes if t.kind == kind and max(learnt.until, now - days * DAY) < t.at <= now]
            today = Units.of_calls(new, now)
            sides = {"calls": (len(old), len(new)), "people": (before.people, today.people), "days": days}
            if why := _too_little(before, today, whole_days):
                found.append(Finding("outcomes", "can't tell", why, **sides))  # type: ignore[arg-type]
                continue
            y0, y1 = (u.average(np.array([t.value for t in s])) for u, s in ((before, old), (today, new)))
            c = change(y0, before, y1, today)
            if c.by > 0:
                c = Change(c.before, c.now, c.se, 1.0)
            fine = "Runs end as well as before."
            found.append(_judge("outcomes", [(c, _worse, LEAST)], limit, fine, **sides))
    if not found:
        return Finding("outcomes", "can't tell", "The app didn't say how its runs went when the model learnt.")
    return _best(found)


def _worse(c: Change) -> str:
    return f"Fewer runs end well: {c.now:.0%}, by what the app says. It was {c.before:.0%}."
