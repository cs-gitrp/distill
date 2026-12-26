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

import json
import math
import re
import unicodedata
import zlib
from array import array
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from distill_evals.contamination import words as words_of

DAY = 86_400.0
WINDOWS = (1, 7)  # days looked at
ALARM = 0.0003  # chance that one look calls the calls drifted though nothing changed, over all its questions
ALARM_OUTCOMES = 0.001  # a run went well or it didn't, which tells less than a text: a fall would be seen too late
LEAST_PEOPLE = 20  # on either side
LEAST_DAYS = 7  # the model has to have learnt from, or nobody knows how much its days differ
LEAST = 0.10  # a smaller change is no drift, however certain
LEAST_RARE, LEAST_UNLIKE = 0.12, 0.25  # the same for words: on some days up to 19 in 100 more people talk of one thing
LARGE = 0.30  # a check that would have missed even this much has seen nothing
SEVERAL = 3  # people; what the app does for so many is no slip of a test
MANY, SHARE = 10, 0.05  # people, and share of them: a language is something users choose
PIECE = 4  # words in a row
FEW = 6  # pieces, and a fifth of them all: a name that is scrubbed by now and wasn't then changes up to five
NEARLY_ALL = 0.95
LEAST_SPREAD = 0.075  # that of a share of 1 in 12: with fewer, chance has a longer tail than Student's t knows of
FOLDS = 4
RARE = 0.005  # what fewer than 1 in 200 had is something the model hardly knows
KEPT = 5_000  # letters at each end of a text that are looked at

Answer = Literal["ok", "drifted", "can't tell"]
Verdict = Literal["ok", "soft", "hard", "can't tell"]
Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

INPUTS = ("length", "language", "words", "tools", "prompt")
CHECKS = (*INPUTS, "outcomes")
UNCLEAR = "a language we can't name"
SMALL_WORDS = {
    name: frozenset(text.split())
    for name, text in {
        "English": "the of and to is are was were what how when where why who which can could do does did my your it "
        "this that for with from have has not there be will i you we they me my no an or if at by so about",
        "Hinglish": "hai hain tha thi hoga hogi ka ki ke ko mein kya kaise kitna kitne kab kahan kaun kis kyun nahi "
        "aur ya mera meri mujhe karna kar raha rahe gaya batao bhi se agar",
        "Spanish": "el la los las de que y en un una es por para con no se lo mi me qué cómo cuándo del su está hay",
        "French": "le la les de des du et en un une est que qui pour pas je vous nous sur avec ce il elle mon dans au",
        "German": "der die das und ist ich nicht ein eine zu mit für auf wie was wann den dem es wir sie von mein im",
        "Portuguese": "o a os as de que e em um uma é por para com não se do da no na meu minha como quando está",
        "Italian": "il lo la gli le di che e in un una è per con non si mi del della come quando sono mio questo",
        "Indonesian": "yang dan di ke dari untuk dengan ini itu tidak apa bagaimana kapan saya kami ada bisa adalah",
    }.items()
}
DATES = frozenset(
    "january february march april may june july august september october november december monday tuesday wednesday "
    "thursday friday saturday sunday".split()
)
SCRIPTS = {"DEVANAGARI": "Hindi", "CJK": "Chinese", "HIRAGANA": "Japanese", "KATAKANA": "Japanese", "HANGUL": "Korean"}


@dataclass(frozen=True, slots=True)
class Cut:
    """Which calls are the slice's: the app's own words at both ends of the first message, or the model's own route."""

    opening: str
    ending: str = ""
    model: str = ""


@dataclass(frozen=True, slots=True)
class Call:
    at: float
    who: str
    named: bool  # the app said who asked; otherwise each conversation or run counts as somebody
    inside: bool  # it is the slice's, so it is one the small model gets
    size: int  # letters around and between the app's own words
    text: str = field(repr=False)
    cut: bool  # no telling the app's words in it: its middle was left out, or it begins like no call of the slice
    tools: frozenset[str]
    shape: str  # of the answer that is asked for


@dataclass(frozen=True, slots=True)
class Told:
    """What the app said of a run: 1 is good, 0 is bad."""

    at: float
    who: str
    kind: str
    value: float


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


# reading


def read(row: Mapping[str, Any], cut: Cut) -> Call | None:
    """One row of `TraceStore.asked` with its scrubbed request. None when there is no making sense of it."""
    try:
        request = json.loads(row["request"])
        messages = [(str(m["role"]), _text(m.get("content"))) for m in request["messages"]]
        tools = [t["function"]["name"] for t in request.get("tools") or [] if isinstance(t.get("function"), dict)]
        wanted = request.get("response_format") or {}
        shape = f"{wanted.get('type') or 'text'} {(wanted.get('json_schema') or {}).get('name') or ''}".strip()
        first = messages[0][1]
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError):
        return None
    fits = len(first) >= len(cut.opening) + len(cut.ending)
    fits = fits and first.startswith(cut.opening) and first.endswith(cut.ending)
    if fits:
        messages[0] = (messages[0][0], first[len(cut.opening) : len(first) - len(cut.ending)])
    person = row.get("person")
    asked = "\n".join(text for role, text in messages if role not in ("assistant", "tool"))
    return Call(
        at=float(row["at"]),
        who=str(person or row.get("conversation") or row.get("run") or row["id"]),
        named=bool(person),
        inside=fits or row.get("route") in (f"student:{cut.model}", f"escalated:{cut.model}"),
        size=sum(len(text) for _, text in messages),
        text=_ends(asked),
        cut=len(asked) > 2 * KEPT or not fits,
        tools=frozenset(str(t)[:64] for t in tools),
        shape=shape[:80],
    )


def told(rows: Iterable[Mapping[str, Any]]) -> list[Told]:
    """Rows of `TraceStore.outcomes_between`. An `event` is left out: only the app knows which ones are good."""
    good = {"true": 1.0, "false": 0.0, '"up"': 1.0, '"down"': 0.0}
    out = []
    for r in rows:
        if r["kind"] in ("success", "thumbs", "score"):
            value = good[r["value"]] if r["value"] in good else float(r["value"])
            out.append(Told(float(r["at"]), str(r["person"] or r["run"]), r["kind"], value))
    return out


def _text(content: Any) -> str:
    if isinstance(content, list):
        return "\n".join(str(p.get("text") or "") for p in content)
    return str(content or "")


def _ends(text: str) -> str:
    return text if len(text) <= 2 * KEPT else f"{text[:KEPT]}\n{text[-KEPT:]}"


def _plain(text: str) -> list[str]:
    """Its words. Numbers and dates are all the same one: an app that writes today's date into its prompt says something
    new every day."""
    return [
        w if w.isalpha() and w not in DATES else "0" if w in DATES or any(c.isdigit() for c in w) else w
        for w in words_of(text)
    ]


def language(text: str) -> str:
    letters = [c for c in text if c.isalpha()][:1_000]
    other = Counter(unicodedata.name(c, "?").split()[0] for c in letters if c > "\u024f")
    if other and (most := other.most_common(1)[0])[1] >= 0.3 * len(letters):
        return SCRIPTS.get(most[0], most[0].capitalize())
    said = Counter(words_of(text))
    hits = sorted(((sum(said[w] for w in small), name) for name, small in SMALL_WORDS.items()), reverse=True)
    return hits[0][1] if hits[0][0] >= 2 and hits[0][0] > hits[1][0] else UNCLEAR


# comparing


@dataclass(frozen=True, slots=True)
class Units:
    """What each person did on each day, which is what is counted."""

    of: Ints  # call -> unit
    who: Ints  # unit -> person
    day: Ints  # unit -> day
    people: int
    days: int

    @classmethod
    def of_calls(cls, calls: Sequence[Call] | Sequence[Told], end: float) -> Units:
        """Days are counted back from `end`, so a day is 24 hours of the clock like the one just gone."""
        units: dict[tuple[str, int], int] = {}
        who: dict[str, int] = {}
        of = [units.setdefault((c.who, int((end - c.at) // DAY)), len(units)) for c in calls]
        whose = [who.setdefault(w, len(who)) for w, _ in units]
        day = np.array([d for _, d in units], dtype=np.int64)
        return cls(np.array(of, dtype=np.int64), np.array(whose, dtype=np.int64), day, len(who), len(np.unique(day)))

    def average(self, x: Floats) -> Floats:
        n = np.bincount(self.of, minlength=len(self.who))
        return np.asarray(np.bincount(self.of, weights=x, minlength=len(self.who)) / n, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class Change:
    before: float
    now: float
    se: float
    chance: float

    @property
    def by(self) -> float:
        return self.now - self.before


def change(y0: Floats, u0: Units, y1: Floats, u1: Units) -> Change:
    """The difference of two averages over units, and how likely one as large would be without drift."""
    v0 = float(y0.var(ddof=1))  # without drift the new ones spread like the old ones do
    own = max(v0, LEAST_SPREAD) * _repeated(y1, u1.who) / len(y1)
    learnt = v0 * _repeated(y0, u0.who) / len(y0)
    days = _between_days(y0, u0.day) * (1 / u1.days + 1 / u0.days)
    total = own + learnt + days
    df = total**2 / (own**2 / (u1.people - 1) + learnt**2 / (u0.people - 1) + days**2 / max(1, u0.days - 1))
    before, now, se = float(y0.mean()), float(y1.mean()), math.sqrt(total)
    return Change(before, now, se, chance((now - before) / se, df))


def chance(t: float, df: float) -> float:
    """Two-sided tail of Student's t, after Wallace (1959): right to a few percent of itself, also far out."""
    z = (8 * df + 1) / (8 * df + 3) * math.sqrt(df * math.log1p(t * t / df))
    return math.erfc(z / math.sqrt(2))


def _repeated(y: Floats, who: Ints) -> float:
    """How much less the same people on several days tell than as many different ones."""
    d = y - y.mean()
    alone = float(d @ d)
    together = np.bincount(who, weights=d)
    return max(1.0, float(together @ together) / alone) if alone > 0 else 1.0


def _between_days(y: Floats, day: Ints) -> float:
    """The spread of the days themselves, without what comes from having other people on each."""
    _, of, n = np.unique(day, return_inverse=True, return_counts=True)
    d, total = len(n), len(y)
    if d < 2 or total <= d:
        return 0.0
    means = np.bincount(of, weights=y) / n
    within = float(((y - means[of]) ** 2).sum()) / (total - d)
    between = float((n * (means - y.mean()) ** 2).sum()) / (d - 1)
    return max(0.0, (between - within) / ((total - float((n**2).sum()) / total) / (d - 1)))


# words: which texts does a simple reader tell from the old ones?


@dataclass(frozen=True, slots=True)
class Bags:
    """The different words of each unit, one after the other."""

    word: Ints
    of: Ints  # word -> unit
    fold: Ints  # unit -> fold, the same for all that one person says
    units: Units

    def only(self, keep: NDArray[np.bool_]) -> Bags:
        renamed = np.cumsum(keep) - 1
        mine = keep[self.of]
        u = self.units
        kept = Units(renamed[:0], u.who[keep], u.day[keep], len(np.unique(u.who[keep])), len(np.unique(u.day[keep])))
        return Bags(self.word[mine], renamed[self.of[mine]], self.fold[keep], kept)


def bags(calls: Sequence[Call], said: Sequence[tuple[str, ...]], units: Units, vocabulary: dict[str, int]) -> Bags:
    whole: defaultdict[int, set[str]] = defaultdict(set)
    fold = np.zeros(len(units.who), dtype=np.int64)
    for c, words, u in zip(calls, said, units.of.tolist(), strict=True):
        whole[u].update(words)
        fold[u] = zlib.crc32(c.who.encode()) % FOLDS
    word, of = array("q"), array("q")
    for u, theirs in whole.items():
        word.extend(vocabulary.setdefault(w, len(vocabulary)) for w in sorted(theirs))
        of.extend([u] * len(theirs))
    return Bags(np.array(word, dtype=np.int64), np.array(of, dtype=np.int64), fold, units)


def unlike(old: Bags, new: Bags, size: int) -> tuple[Floats, Floats]:
    """Which of the new units read unlike the old ones, by a reader that knows the old ones and three quarters of the
    new people, and has never seen this person: by words that were rare before, and by any words.

    It gives each word a weight, by how much more common it is in the new texts, and a unit the average of its words.
    Unlike is what scores higher than 19 of 20 old ones. What only one person says never counts for anybody else.
    """
    rare, any_ = np.zeros(len(new.fold)), np.zeros(len(new.fold))
    for f in range(FOLDS):
        sides, count, people = (old, new), [], []
        for b in sides:
            count.append(np.bincount(b.word[b.fold[b.of] != f], minlength=size).astype(np.float64))
            people.append(max(1.0, float((b.fold != f).sum())))
        usual = (count[0] + count[1] + 0.5) / (people[0] + people[1] + 1)
        before, now = ((c + usual) / (n + 1) for c, n in zip(count, people, strict=True))
        weight = np.log(now) - np.log(before)
        weight[count[0] + count[1] < SEVERAL] = 0.0
        for out, w in ((any_, weight), (rare, np.where(before <= RARE, weight, 0.0))):
            score = [_average(b, w, b.fold == f) for b in sides]
            if len(score[0]) and len(score[1]):
                out[new.fold == f] = _above(score[0], score[1]) > 0.95
    return rare, any_


def _average(b: Bags, weight: Floats, mine: NDArray[np.bool_]) -> Floats:
    theirs = mine[b.of]
    total = np.bincount(b.of[theirs], weights=weight[b.word[theirs]], minlength=len(mine))
    many = np.bincount(b.of[theirs], minlength=len(mine))
    return np.asarray((total / np.maximum(many, 1))[mine], dtype=np.float64)


def _above(others: Floats, mine: Floats) -> Floats:
    """The share of the others each one lies above. Equal ones count half."""
    s = np.sort(others)
    both = np.searchsorted(s, mine, "left") + np.searchsorted(s, mine, "right")
    return np.asarray(both / (2 * len(s)), dtype=np.float64)


# the time the model learnt from

Said = tuple[str, tuple[str, ...]]  # the language of a call, and its different words


class Learnt:
    """The slice's calls the model learnt from and was examined on, made ready to compare with.

    `whole` says whether all of that time is still on record. When a part is past its keeping time, a tool that isn't
    in the rest may well have been in it, so nothing can be called never seen any more. `part` is the share of all calls
    that these are, when only a sample was read.
    """

    def __init__(
        self,
        calls: Sequence[Call],
        until: float,
        outcomes: Sequence[Told] = (),
        whole: bool = True,
        part: float = 1.0,
    ) -> None:
        self.until, self.whole, self.outcomes, self.part = until, whole, list(outcomes), part
        self.task = list(calls)
        self.calls = [c for c in calls if c.inside]
        self.uncut = [c for c in self.calls if not c.cut]
        pieces = [_pieces(c.text) for c in _one_each(self.uncut)]
        self.seen = frozenset().union(*pieces)
        self.always = self._always(pieces)
        self.units = Units.of_calls(self.calls, until)
        self._same: dict[str, str] = {}
        self.said = [self.own_words(c) for c in self.calls]
        self.sizes = np.sort(np.array([c.size for c in self.calls], dtype=np.float64))
        self.vocabulary: dict[str, int] = {}
        self.bags = bags(self.calls, [w for _, w in self.said], self.units, self.vocabulary)
        self.unlike = self._unlike() if self.enough else (np.zeros(0), np.zeros(0))

    @property
    def enough(self) -> bool:
        return self.units.people >= LEAST_PEOPLE and self.units.days >= LEAST_DAYS

    def _always(self, pieces: Sequence[frozenset[str]]) -> frozenset[str]:
        """What the app writes into every call, apart from the words the slice is known by."""
        if len(pieces) < LEAST_PEOPLE:
            return frozenset()
        always, without = frozenset.intersection(*pieces), defaultdict[str, set[str]](set)
        for c in self.uncut if always else ():
            for p in always - _pieces(c.text):
                without[p].add(c.who)
        return frozenset(p for p in always if len(without[p]) < SEVERAL)

    def never_had(self, pieces: Iterable[str]) -> frozenset[str]:
        """Those of the pieces that next to nobody's calls had, on no day. None at all when the app is known to write
        something else every day, like the news."""
        new = frozenset(pieces) - self.seen
        if len(new) < FEW or self._changes_daily:
            return frozenset()
        had = defaultdict[str, set[str]](set)
        for c in self.uncut:
            for p in new & _pieces(c.text):
                had[p].add(c.who)
        return frozenset(p for p in new if len(had[p]) < SEVERAL)

    @cached_property
    def _changes_daily(self) -> bool:
        by = defaultdict[int, list[Call]](list)
        for c in self.uncut:
            by[int((self.until - c.at) // DAY)].append(c)
        days = [[_pieces(c.text) for c in _one_each(calls, 40)] for calls in by.values()]
        on = Counter(p for day in days for p in frozenset().union(*day))
        return any(sum(on[p] == 1 for p in _shared(day)) >= FEW for day in days if len(day) >= LEAST_PEOPLE)

    def own_words(self, c: Call) -> Said:
        """The language and the words of a call, without what the app writes around every question."""
        w = _plain(c.text)
        if self.always:
            app = [False] * len(w)
            for i in range(len(w) - PIECE + 1):
                if " ".join(w[i : i + PIECE]) in self.always:
                    app[i : i + PIECE] = [True] * PIECE
            w = [x for x, theirs in zip(w, app, strict=True) if not theirs]
        # one string for each word, however many calls it is in: long texts would fill the memory otherwise
        return language(" ".join(w)), tuple(self._same.setdefault(x, x) for x in set(w) - {"0"})

    def _unlike(self) -> tuple[Floats, Floats]:
        """Each of the model's own days read as if it were today, to know what an ordinary day looks like."""
        out = np.zeros(len(self.units.who)), np.zeros(len(self.units.who))
        for d in np.unique(self.units.day):
            today = self.units.day == d
            for whole, part in zip(
                out, unlike(self.bags.only(~today), self.bags.only(today), len(self.vocabulary)), strict=True
            ):
                whole[today] = part
        return out


def _one_each(calls: Sequence[Call], most: int = 200) -> list[Call]:
    """One call of each of up to `most` people, whoever they are."""
    by = {c.who: c for c in calls}
    return [by[w] for w in sorted(by, key=lambda w: zlib.crc32(w.encode()))[:most]]


def _pieces(text: str) -> frozenset[str]:
    w = _plain(text)
    return frozenset(" ".join(w[i : i + PIECE]) for i in range(len(w) - PIECE + 1))


def _shared(pieces: Sequence[frozenset[str]]) -> list[str]:
    count = Counter(p for ps in pieces for p in ps)
    return [p for p, n in count.items() if n >= NEARLY_ALL * len(pieces)]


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
            (old(_above(learnt.sizes, before)), new(_above(learnt.sizes, sizes)), typical, LEAST),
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
    sample = _one_each([c for c in w.calls if not c.cut])
    if not sample or 2 * len(learnt.uncut) < len(learnt.calls):
        return Finding("prompt", "can't tell", "In most of these texts the app's own words can't be found.", **sides)
    says = "The app writes other instructions around the question than the model learnt."
    pieces = [_pieces(c.text) for c in sample]
    without = sum(len(learnt.always - p) >= max(FEW, len(learnt.always) / 5) for p in pieces)
    if learnt.whole and _no_slip(without, without):
        return _new("prompt", says, 0.0, without / len(sample), sides)
    # words that were only added: people may all paste the same thing, so it takes nearly everybody, and many of them
    if learnt.whole and sum(c.named for c in sample) >= LEAST_PEOPLE and len(learnt.never_had(_shared(pieces))) >= FEW:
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
