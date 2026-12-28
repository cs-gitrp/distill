"""Where the work is done, as the Engineer needs it: jobs that take hours somewhere else, and a book that is only ever
added to. `made_up` has one that needs no card."""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from distill_evals import ledger
from distill_evals.decide import Rule
from distill_evals.ledger import Entry
from meridian_harness.actions import Outcome

from distill_engineer.shapes import Facts, Recipe

ROOM = "room:"  # a handle that says: waiting for hours, nothing has begun


@dataclass(frozen=True, slots=True)
class Work:
    """One job. What it needs of the ones before it, it finds by their names."""

    kind: Literal["prepare", "try_exam", "train", "score", "exam", "card"]
    job: str
    dataset: str = ""
    model: str = ""
    recipe: Recipe | None = None
    hours: float = 0.0  # of a card, at most; it is stopped then
    entry: int | None = None  # the announcement it is done under
    rule: Rule | None = None  # what was announced to decide: a card is made by this one and no other


class Lab(Protocol):
    def facts(self, job: str) -> Facts: ...

    def terms(self, job: str) -> Mapping[str, Any]:
        """What the announcement has to say about this job in particular."""
        ...

    def hours_left(self) -> float:
        """Of the cards, this week, over everything that uses them."""
        ...

    def hours_a_week(self) -> float:
        """The most there ever is. What needs more is not waited for."""
        ...

    def start(self, work: Work, key: str) -> Outcome:
        """Starts it once: a key it has seen gets the same job back. It keeps the job to its hours. When the week has
        fewer left than the job may take, nothing begins and it says `Pending(ROOM + key, ...)`. It counts and starts in
        one go: two runs can ask at the same moment."""
        ...

    def find(self, work: Work, key: str) -> Outcome | None:
        """What became of the job with this key; None when there is none. An exam that failed counts as one that opened
        the goldens. Only `goldens_stayed_closed` says that it surely didn't."""
        ...

    def how(self, work: Work, handle: str) -> Outcome: ...

    def stop(self, handle: str) -> None: ...

    def show(self, card: str, key: str) -> None:
        """Puts a card where the person who may approve it will see it. Showing it twice is harmless."""
        ...


class Book:
    """The experiment ledger, written to once per key, by one at a time."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def entries(self) -> list[Entry]:
        return ledger.read(self._path)

    def find(self, key: str) -> Entry | None:
        return next((e for e in self.entries() if e.body.get("key") == key), None)

    def plan(self, entry: int, job: str) -> Entry | None:
        """The announcement with this number, if it is there and about this job."""
        found = next((e for e in self.entries() if e.seq == entry and e.kind == "preregister"), None)
        return found if found and found.body.get("slice") == job else None

    def end(self, entry: int) -> Entry | None:
        """What came out of the announcement with this number."""
        return next((e for e in self.entries() if e.kind == "result" and e.body["of"] == entry), None)

    def write(self, kind: str, body: Mapping[str, Any], key: str) -> Entry:
        with self._alone():
            return self._write(kind, body, key)

    def announce(self, body: Mapping[str, Any], key: str) -> Entry | None:
        """None when these goldens were announced before. Then they were opened, or may have been: a run can end between
        opening them and writing down what came out. Only `stopped` says that they stayed closed."""
        with self._alone():
            plans = [e for e in self.entries() if e.kind == "preregister" and e.body.get("dataset") == body["dataset"]]
            before = {e.seq for e in plans if e.body.get("key") != key}
            closed = {e.body["of"] for e in self.entries() if e.kind == "result" and e.body["outcome"] == "stopped"}
            return None if before - closed else self._write("preregister", body, key)

    def _write(self, kind: str, body: Mapping[str, Any], key: str) -> Entry:
        return self.find(key) or ledger.append(self._path, kind, {**body, "key": key})

    @contextlib.contextmanager
    def _alone(self) -> Iterator[None]:
        """Two at once would both go on from the same last entry, and break the chain. A lock of SQLite's ends with the
        process that has it, however it ends."""
        db = sqlite3.connect(self._path.with_suffix(".lock"), timeout=60, isolation_level=None)
        try:
            db.execute("BEGIN EXCLUSIVE")
            yield
        finally:
            db.close()
