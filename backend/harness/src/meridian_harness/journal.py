"""Runs on disk: entries that are only ever added, a lease on who may add them, and messages from outside.

SQLite, so one file and no server. The three tables are plain SQL and move to Postgres as they are.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from meridian_harness.actions import Entry

TABLES = (
    """CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, holder TEXT, until REAL NOT NULL DEFAULT 0,
        behind REAL NOT NULL DEFAULT 0, lease REAL NOT NULL DEFAULT 60)""",
    """CREATE TABLE IF NOT EXISTS entries (run TEXT NOT NULL REFERENCES runs, n INTEGER NOT NULL, at REAL NOT NULL,
        kind TEXT NOT NULL, body TEXT NOT NULL, PRIMARY KEY (run, n))""",
    """CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, run TEXT NOT NULL REFERENCES runs, at REAL NOT NULL,
        body TEXT NOT NULL)""",
)


A_LITTLE = 60.0  # seconds a clock may step back without anybody minding


class Busy(RuntimeError):
    """Somebody else is running this."""


class Lost(RuntimeError):
    """This process no longer holds the run, so it must not write to it."""


class Journal:
    def __init__(
        self,
        path: Path | str,
        lease_s: float = 60.0,
        clock: Callable[[], float] = time.time,
        durable: bool = True,  # False only for tests: a power cut could then lose the last entries
    ) -> None:
        self._path, self._lease, self.clock = str(path), lease_s, clock
        self._sync = "EXTRA" if durable else "OFF"  # EXTRA: a power cut right after a commit can't undo it either
        with self._open() as db:
            for table in TABLES:
                db.execute(table)
            if "lease" not in {c[1] for c in db.execute("PRAGMA table_info(runs)")}:  # a file from before
                db.execute("ALTER TABLE runs ADD COLUMN lease REAL NOT NULL DEFAULT 60")

    @contextlib.contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        """One connection for one transaction: it is on the disk when this ends, or it never was."""
        db = sqlite3.connect(self._path, timeout=30, isolation_level=None)
        try:
            db.execute(f"PRAGMA synchronous={self._sync}")
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.execute("COMMIT")
        finally:
            db.close()  # an open transaction is undone

    def create(self, run: str, body: dict[str, Any]) -> bool:
        """False when the run is already there: then nothing changes, whatever the body says."""
        with self._open() as db:
            new = db.execute("INSERT OR IGNORE INTO runs (id) VALUES (?)", (run,)).rowcount == 1
            if new:
                self._add(db, run, "began", body)
        return new

    def read(self, run: str) -> list[Entry]:
        with self._open() as db:
            rows = db.execute("SELECT n, at, kind, body FROM entries WHERE run = ? ORDER BY n", (run,)).fetchall()
        if not rows:
            raise KeyError(run)
        return [Entry(n, at, kind, json.loads(body)) for n, at, kind, body in rows]

    def tell(self, run: str, body: dict[str, Any]) -> None:
        """A message for whoever runs it next: an answer, or a wish to stop."""
        with self._open() as db:
            at = self._time(db, run)
            db.execute("INSERT INTO messages (run, at, body) VALUES (?, ?, ?)", (run, at, json.dumps(body)))

    @contextlib.contextmanager
    def hold(self, run: str) -> Iterator[Hold]:
        me = uuid.uuid4().hex
        got, odd = self._get(run, me)
        if odd:  # whoever still runs it renews its lease three times before it ends, by the clock as it is now
            time.sleep(min(odd[1] / 2, 60.0))
            got, _ = self._get(run, me, odd[0])
        if not got:
            raise Busy(run)
        hold = Hold(self, run, me)
        stop = threading.Event()

        def renew() -> None:
            while not stop.wait(self._lease / 3):
                with contextlib.suppress(sqlite3.Error, Lost):  # the next write finds out whether it is still ours
                    hold.renew()

        thread = threading.Thread(target=renew, name=f"lease-{run}", daemon=True)
        thread.start()
        try:
            yield hold
        finally:
            stop.set()
            thread.join()
            with contextlib.suppress(sqlite3.Error), self._open() as db:
                db.execute("UPDATE runs SET holder = NULL, until = 0 WHERE id = ? AND holder = ?", (run, me))

    def _get(self, run: str, me: str, unmoved: float | None = None) -> tuple[bool, tuple[float, float] | None]:
        """Whether the run is ours now. If not: the end and the length of a lease that ends later than any could. A
        clock that was ahead gave it, and nobody may be behind it any more. `unmoved` is such an end, seen before."""
        with self._open() as db:
            now = self.clock()  # in here, because waiting for the file may take a while
            row = db.execute("SELECT holder, until, lease FROM runs WHERE id = ?", (run,)).fetchone()
            if row is None:
                raise KeyError(run)
            holder, until, lease = row
            if holder is None or until < now or until == unmoved:
                changed = "UPDATE runs SET holder = ?, until = ?, lease = ? WHERE id = ?"
                db.execute(changed, (me, now + self._lease, self._lease, run))
                return True, None
            return False, (until, lease) if until > now + 1.5 * lease and unmoved is None else None

    def _time(self, db: sqlite3.Connection, run: str) -> float:
        """The run's own time: the clock's, except that it never goes back. When a clock that was ahead is put right,
        the run's time goes on from where it was, instead of standing still until the clock has caught up."""
        row = db.execute("SELECT behind FROM runs WHERE id = ?", (run,)).fetchone()
        if row is None:
            raise KeyError(run)
        last = db.execute("SELECT coalesce(max(at), 0) FROM entries WHERE run = ?", (run,)).fetchone()[0]
        now = self.clock() + row[0]
        if now < last - A_LITTLE:
            db.execute("UPDATE runs SET behind = behind + ? WHERE id = ?", (last - now, run))
        return float(max(now, last))

    def _add(self, db: sqlite3.Connection, run: str, kind: str, body: dict[str, Any]) -> Entry:
        n = db.execute("SELECT count(*) FROM entries WHERE run = ?", (run,)).fetchone()[0]
        entry = Entry(n, self._time(db, run), kind, body)
        db.execute("INSERT INTO entries VALUES (?, ?, ?, ?, ?)", (run, n, entry.at, kind, json.dumps(body)))
        return entry


class Hold:
    """The right to add to one run, for as long as the lease is renewed."""

    def __init__(self, journal: Journal, run: str, me: str) -> None:
        self._journal, self.run, self._me = journal, run, me

    def time(self) -> float:
        with self._journal._open() as db:
            return self._journal._time(db, self.run)

    def renew(self) -> None:
        with self._journal._open() as db:
            self._mine(db)

    def add(self, kind: str, body: dict[str, Any]) -> Entry:
        with self._journal._open() as db:
            self._mine(db)
            return self._journal._add(db, self.run, kind, body)

    def take(self) -> list[Entry]:
        """Move the messages into the run, so what was decided is part of its story, once."""
        with self._journal._open() as db:
            self._mine(db)
            rows = db.execute("SELECT id, at, body FROM messages WHERE run = ? ORDER BY id", (self.run,)).fetchall()
            db.executemany("DELETE FROM messages WHERE id = ?", [(i,) for i, _, _ in rows])
            told = [json.loads(body) | {"told_at": at} for _, at, body in rows]
            return [self._journal._add(db, self.run, "told", body) for body in told]

    def _mine(self, db: sqlite3.Connection) -> None:
        """Renew. Whoever let the lease run out may still go on, unless somebody took the run over meanwhile."""
        until = self._journal.clock() + self._journal._lease
        if not db.execute(
            "UPDATE runs SET until = ? WHERE id = ? AND holder = ?", (until, self.run, self._me)
        ).rowcount:
            raise Lost(self.run)
