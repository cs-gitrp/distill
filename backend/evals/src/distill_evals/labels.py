"""What people say about answers, and which answers they are asked about (P3, EVALS §5).

A judge is compared with these labels and its mistakes are corrected with them. That only works if chance alone chose
what was labelled, and if nobody was led:

- **Drawn at random, from a list that is written down.** The order comes from the seed and the ids alone, so whoever has
  the list can draw again and find the same. A larger draw begins with the smaller one, and when a person deletes their
  conversation, the next in line takes its place.
- **A draw counts when all of it is labelled.** Whoever may pass over the hard ones labels an easier list. "Can't tell"
  is an answer; leaving something out isn't one.
- **Blind.** `next_item` names the item and nothing else. Once somebody was shown the judge's verdict on an item, what
  they say about it later doesn't count, and what they said before does.
- **Ids, never text.** A changed mind is a new row, and the latest one counts.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from distill_core.clock import now

CANT_TELL = "can't tell"
CODE = re.compile(r"[\w.:@~-]{1,200}")  # an id or a code: nothing with a space in it, so no sentence fits


class Refused(ValueError):
    """The labels can't be used for this, and why."""


# which items


@dataclass(frozen=True, slots=True)
class Task:
    """One thing a model was asked. `answers` are the records people label: one, or two when two models are compared,
    the new model's first and the current one's second."""

    answers: tuple[str, ...]
    conversation: str  # tasks of one conversation succeed and fail together
    kind: str = ""  # drawn apart from other kinds, when a rare kind needs more labels than its share


@dataclass(frozen=True, slots=True)
class Draw:
    """`number` of the listed tasks, or so many of each kind. The list is everything the result will be about."""

    question: str  # `Rubric.name`
    listed: tuple[Task, ...]
    number: Mapping[str, int]
    seed: int
    twice: int = 0  # the first ones are labelled by two people, to see how far people agree
    drawn: tuple[Task, ...] = field(init=False)

    def __post_init__(self) -> None:
        ids = [a for t in self.listed for a in t.answers]
        if len(set(ids)) != len(ids) or any(not CODE.fullmatch(i) for i in ids):
            raise ValueError("every answer in the list needs an id of its own, and an id is no text")
        if len({len(t.answers) for t in self.listed}) != 1 or not ids:
            raise ValueError("a list holds tasks, all with one answer or all with two")
        there = Counter(t.kind for t in self.listed)
        if self.number.keys() != there.keys() or any(not 0 < n <= there[k] for k, n in self.number.items()):
            raise ValueError(f"can't draw {dict(self.number)} from {dict(there)}: every kind needs at least one")
        left, drawn = Counter(self.number), []
        for t in sorted(self.listed, key=lambda t: self._place(t.answers[0])):
            if left[t.kind]:
                left[t.kind] -= 1
                drawn.append(t)
        object.__setattr__(self, "drawn", tuple(drawn))

    def _place(self, item: str) -> str:
        return hashlib.sha256(f"{self.seed}|{item}".encode()).hexdigest()

    @property
    def items(self) -> list[str]:
        """Every record to label, in the order they are asked. Which of two answers comes first is chance as well."""
        return [a for t in self.drawn for a in sorted(t.answers, key=lambda a: self._place(f"first|{a}"))]

    @property
    def frame(self) -> str:
        """The list, the seed and the number in one hash: another list is another draw."""
        rows = sorted([*t.answers, t.conversation, t.kind] for t in self.listed)
        said = json.dumps([self.question, self.seed, sorted(self.number.items()), rows], separators=(",", ":"))
        return "sha256:" + hashlib.sha256(said.encode()).hexdigest()

    def without(self, gone: Collection[str]) -> Draw:
        """The same draw from what is left of the list: `gone` is what `TraceStore.gone` said. Labels already given
        stay good, and the next in line are drawn for the lost ones."""
        left = tuple(t for t in self.listed if not set(t.answers) & set(gone))
        there = Counter(t.kind for t in left)
        number = {k: min(n, there[k]) for k, n in self.number.items() if there[k]}
        return Draw(self.question, left, number, self.seed, self.twice)


def draw(tasks: Iterable[Task], question: str, number: int | Mapping[str, int], seed: int, twice: int = 0) -> Draw:
    """A plain number draws from the whole list; for that the tasks may not be of several kinds."""
    listed = tuple(tasks)
    return Draw(question, listed, {"": number} if isinstance(number, int) else dict(number), seed, twice)


# what was said


@dataclass(frozen=True, slots=True)
class Label:
    item: str  # a request or run id
    question: str  # `Rubric.name`, its version included
    label: str
    by: str  # a code, no name
    at: float


@dataclass(frozen=True, slots=True)
class Shown:
    """Somebody was shown what the judge (or another person) had said about an item."""

    item: str
    question: str
    what: Literal["verdict", "label"]
    by: str
    at: float


Row = Label | Shown


class LabelBook:
    """The rows on disk, one JSON line each, only ever added to. Deleting is the one thing that rewrites the file."""

    def __init__(self, path: Path, clock: Callable[[], float] = now) -> None:
        self._path = path
        self._clock = clock
        self._lock = threading.Lock()
        self._rows = _read(path)

    @property
    def rows(self) -> list[Row]:
        with self._lock:
            return list(self._rows)

    def say(self, item: str, question: str, label: str, by: str, allowed: Collection[str]) -> Label:
        """`allowed` are the labels of the rubric. "Can't tell" always is one."""
        if label != CANT_TELL and label not in allowed:
            raise Refused(f"{label!r} is no label of {question}: {', '.join(allowed)}")
        return self._add(Label(item, question, label, by, self._clock()))

    def show(self, item: str, question: str, what: Literal["verdict", "label"], by: str) -> Shown:
        """To be written down before it is shown, so that a crash in between can't leave it unsaid."""
        return self._add(Shown(item, question, what, by, self._clock()))

    def forget(self, gone: Collection[str]) -> int:
        """Remove every row about these records. Returns how many went."""
        with self._lock:
            kept = [r for r in self._rows if r.item not in gone]
            if (n := len(self._rows) - len(kept)) and self._path.exists():
                fresh = self._path.with_name(self._path.name + ".fresh")
                fresh.write_text("".join(map(_line, kept)), encoding="utf-8", newline="\n")
                fresh.replace(self._path)
            self._rows = kept
            return n

    def _add[R: Row](self, row: R) -> R:
        if not CODE.fullmatch(row.item) or not CODE.fullmatch(row.by):
            raise Refused("an item and a person are named by a code, never by text")
        with self._lock:
            with self._path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(_line(row))
                f.flush()
                os.fsync(f.fileno())
            self._rows.append(row)
        return row


def _line(row: Row) -> str:
    return json.dumps(asdict(row), ensure_ascii=False) + "\n"


def _read(path: Path) -> list[Row]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):  # the power went while the last one was written, so nobody was told it is kept
        text = text[: text.rfind("\n") + 1]
        path.write_text(text, encoding="utf-8", newline="\n")
    rows = [json.loads(line) for line in text.splitlines()]
    return [Shown(**r) if "what" in r else Label(**r) for r in rows]


# what counts


@dataclass(frozen=True, slots=True)
class Standing:
    """Where the labelling of a draw stands."""

    settled: Mapping[str, str]  # item -> the label people came to
    cant_tell: tuple[str, ...]  # a person looked and couldn't
    apart: tuple[str, ...]  # people disagree, and none of the labels has more than half of them
    open: tuple[str, ...]  # nobody has labelled it yet
    too_late: int  # labels by somebody who had been shown the judge's verdict on that item

    @property
    def unclear(self) -> tuple[str, ...]:
        return *self.cant_tell, *self.apart


def standing(draw: Draw, rows: Iterable[Row]) -> Standing:
    said, too_late = _counted(draw, rows)
    settled, cant_tell, apart, unseen = {}, [], [], []
    for item in draw.items:
        labels = Counter(said.get(item, {}).values())
        if not labels:
            unseen.append(item)
            continue
        label, n = labels.most_common(1)[0]
        if 2 * n <= labels.total():
            apart.append(item)
        elif label == CANT_TELL:
            cant_tell.append(item)
        else:
            settled[item] = label
    return Standing(settled, tuple(cant_tell), tuple(apart), tuple(unseen), too_late)


def next_item(draw: Draw, rows: Iterable[Row], by: str) -> str | None:
    """What this person is asked next, or None when nothing is left for them. First what needs a label, then what two
    others disagree on. It is only an id: whoever shows its text leaves out the model's name and the judge's verdict."""
    said, _ = _counted(draw, rows)
    twice = {a for t in draw.drawn[: draw.twice] for a in t.answers}
    apart = set(standing(draw, rows).apart)
    for wanted in (lambda i, n: n < (2 if i in twice else 1), lambda i, n: i in apart):
        for item in draw.items:
            theirs = said.get(item, {})
            if by not in theirs and wanted(item, len(theirs)):
                return item
    return None


def pairs(draw: Draw, rows: Iterable[Row]) -> list[tuple[str, str, str]]:
    """The items two people labelled, with what each said before either saw the other's: how far people agree."""
    said, _ = _counted(draw, rows, until=("verdict", "label"))
    both = ((i, said.get(i, {})) for i in draw.items)
    return [(i, *(theirs[by] for by in sorted(theirs)[:2])) for i, theirs in both if len(theirs) > 1]  # type: ignore[misc]


def _counted(
    draw: Draw, rows: Iterable[Row], until: Sequence[str] = ("verdict",)
) -> tuple[dict[str, dict[str, str]], int]:
    """Each person's latest label for each drawn item, and how many came too late to count."""
    items, said, told, too_late = set(draw.items), defaultdict[str, dict[str, str]](dict), set[tuple[str, str]](), 0
    for r in rows:
        if r.question != draw.question or r.item not in items:
            continue
        if isinstance(r, Shown):
            if r.what in until:
                told.add((r.item, r.by))
        elif (r.item, r.by) in told:
            too_late += 1
        else:
            said[r.item][r.by] = r.label
    return said, too_late


def written(draw: Draw) -> dict[str, Any]:
    """The draw as a file: enough to draw it again."""
    return {
        "question": draw.question,
        "seed": draw.seed,
        "number": dict(draw.number),
        "twice": draw.twice,
        "listed": [asdict(t) for t in draw.listed],
        "frame": draw.frame,
    }


def read_draw(body: Mapping[str, Any]) -> Draw:
    listed = tuple(Task(tuple(t["answers"]), t["conversation"], t["kind"]) for t in body["listed"])
    found = Draw(body["question"], listed, body["number"], body["seed"], body["twice"])
    if found.frame != body["frame"]:
        raise Refused("the list was changed after it was drawn from")
    return found
