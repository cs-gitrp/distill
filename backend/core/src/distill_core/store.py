"""The trace store (prototype engine: DuckDB, one file, one writer).

What it guarantees, whoever calls it:

- **No raw text.** A row's text comes from a scrubber. Without one, only counts, timings and codes are stored.
- **90 days at most.** `retention_days` cannot be set higher, `purge` removes what is older, and reads skip it anyway.
- **Deletions stay deleted.** Deleting by user, conversation, source or run, or all of an app since a moment, removes
  the rows, rewrites the file so the text isn't left in it, and leaves a block, so a record of the same thing arriving
  later (a retry, an answer that was still on its way) is refused. The blocks are in the same file: an old copy of the
  file knows nothing of deletions made since, so backups of it are not made. A deletion happens whole or, when the
  server is killed in the middle of it, not at all: then whoever asked for it got no answer, and asks again.
- **Copies can be checked.** `gone` says which records of an exported set may no longer be used, and
  `distill_core.lineage` which models have learned from somebody.
- **People read tags.** `runs` and `run` hand out the display text only, never the stand-ins made for training.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import logging
import re
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

from .clock import now
from .events import EVERYTHING, CaptureEvent, Keep

log = logging.getLogger(__name__)
MAX_RETENTION_DAYS = 90
DAY = 86_400.0

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    request_id VARCHAR PRIMARY KEY, tenant VARCHAR NOT NULL, app VARCHAR NOT NULL, started_at DOUBLE NOT NULL,
    run_id VARCHAR, task VARCHAR, endpoint VARCHAR, model VARCHAR, route VARCHAR, status INTEGER, streamed BOOLEAN,
    completed BOOLEAN, total_ms DOUBLE, upstream_ms DOUBLE, overhead_ms DOUBLE, first_byte_ms DOUBLE,
    input_tokens INTEGER, output_tokens INTEGER, source VARCHAR NOT NULL,
    user_code VARCHAR, conversation_code VARCHAR, shadow_of VARCHAR, first_word_ms DOUBLE);
ALTER TABLE requests ADD COLUMN IF NOT EXISTS shadow_of VARCHAR;
ALTER TABLE requests ADD COLUMN IF NOT EXISTS first_word_ms DOUBLE;
ALTER TABLE requests ADD COLUMN IF NOT EXISTS no_text VARCHAR;
ALTER TABLE requests ADD COLUMN IF NOT EXISTS host VARCHAR;
CREATE TABLE IF NOT EXISTS sources (tenant VARCHAR NOT NULL, request_id VARCHAR NOT NULL, source_code VARCHAR NOT NULL);
CREATE TABLE IF NOT EXISTS texts (
    tenant VARCHAR NOT NULL, request_id VARCHAR NOT NULL, side VARCHAR NOT NULL,
    display VARCHAR NOT NULL, train VARCHAR NOT NULL, tags VARCHAR NOT NULL);
CREATE TABLE IF NOT EXISTS outcomes (
    tenant VARCHAR NOT NULL, app VARCHAR NOT NULL, run_id VARCHAR NOT NULL, kind VARCHAR NOT NULL,
    value VARCHAR NOT NULL, told_at DOUBLE NOT NULL, PRIMARY KEY (tenant, app, run_id, kind));
CREATE TABLE IF NOT EXISTS blocked (
    tenant VARCHAR NOT NULL, kind VARCHAR NOT NULL, code VARCHAR NOT NULL, deleted_at DOUBLE NOT NULL);
ALTER TABLE blocked ADD COLUMN IF NOT EXISTS removed INTEGER;
ALTER TABLE blocked ADD COLUMN IF NOT EXISTS no BIGINT;
ALTER TABLE blocked ADD COLUMN IF NOT EXISTS newest DOUBLE;
ALTER TABLE blocked ADD COLUMN IF NOT EXISTS seen DOUBLE;
ALTER TABLE blocked ADD COLUMN IF NOT EXISTS since DOUBLE;
CREATE TABLE IF NOT EXISTS unclean (since DOUBLE NOT NULL);
"""

# What a model may learn from: only what the original model wrote for this very request. A student must not learn from
# its own answers, and one from the cache is a copy, perhaps of the answer to other words. A new route stays out until
# it is named here. `import` is what the app's model answered before Distill was there; that is the app's word.
MAY_TEACH = "r.shadow_of IS NULL AND (r.route IN ('original', 'import') OR r.route LIKE 'escalated:%')"

# Blocks that follow from a deletion and that nobody asked for by name: word of how a run went, and the other calls of a
# run that read a deleted document. Its code is the app and the run, as two apps may use the same run ids.
FOLLOWS = OUTCOME, REST = "outcome", "rest of a run"

FIND = {
    "user": "user_code = ?",
    "conversation": "conversation_code = ?",
    "run": "run_id = ?",
    # the whole run: an agent may have read the document before its app named it, and quoted it after
    "source": """(tenant, app, coalesce(run_id, request_id)) IN (
        SELECT (r.tenant, r.app, coalesce(r.run_id, r.request_id)) FROM requests r
        JOIN sources s ON s.tenant = r.tenant AND s.request_id = r.request_id WHERE s.source_code = ?)""",
}


@dataclass(frozen=True, slots=True)
class Scrubbed:
    """One side of a request with personal details removed: tags for display, stand-in values for training."""

    display: str
    train: str
    tags: tuple[str, ...]


Row = tuple[Any, ...]
Ready = tuple[CaptureEvent, tuple[Scrubbed, ...], str | None]  # its scrubbed text, or why there is none

LATER = "not scrubbed yet"  # what a record says of its text until `add_text`, and for good if that never comes

# Given a run id (or request id), the request body and the reply. Returns None if it could not be scrubbed safely.
Scrubber = Callable[[str, bytes, bytes], tuple[Scrubbed, Scrubbed] | None]


class TraceStore:
    def __init__(
        self,
        path: Path | str,
        scrub: Scrubber | None = None,
        retention_days: float = MAX_RETENTION_DAYS,
        clock: Callable[[], float] = now,
        source: str = "real",
    ) -> None:
        if not 0 < retention_days <= MAX_RETENTION_DAYS:
            raise ValueError(f"records may be kept for at most {MAX_RETENTION_DAYS} days")
        self._path = None if str(path) == ":memory:" else Path(path)
        if self._path:
            self._fresh.unlink(missing_ok=True)  # left by a crash during `_compact`
        self._db = self._connect(str(path))
        self._db.execute(SCHEMA)
        self._types = {
            t: [kind for (kind,) in self._db.execute(f"SELECT column_type FROM (DESCRIBE {t})").fetchall()]  # noqa: S608
            for t in ("requests", "sources", "texts")
        }
        # The clock was ahead at these deletions, or is behind now. Either way the time to replace a model that they
        # reached only gets shorter.
        self._db.execute("UPDATE blocked SET seen = $now WHERE deleted_at > $now AND seen IS NULL", {"now": clock()})
        self._scrub = scrub
        self._keep_s = retention_days * DAY
        self._clock = clock
        self._source = source
        self._lock = threading.Lock()
        self._over = False
        try:
            self._clean()
        except (duckdb.Error, OSError) as e:  # recording goes on; the regular purge tries again
            log.error("store: the file still holds deleted text and could not be rewritten (%s)", type(e).__name__)

    @property
    def kept_for_days(self) -> float:
        return self._keep_s / DAY

    def now(self) -> float:
        return self._clock()

    @property
    def keeps_text(self) -> bool:
        return self._scrub is not None

    def close(self) -> None:
        with self._lock:  # not in the middle of a deletion
            self._over = True
            self._db.close()

    @contextlib.contextmanager
    def _held(self) -> Iterator[None]:
        """The store, for one caller at a time. A connection that is of no use any more is opened again here: it was
        closed when another program had the file while it was swapped (see `_compact`), or the disk failed once, after
        which DuckDB refuses everything. Or it holds a file that another server has swapped since: what is written there
        is lost."""
        with self._lock:
            try:
                self._db.execute("SELECT 1")
                lost = self._path is not None and _identity(self._path) != self._file
            except duckdb.Error:
                if self._over:
                    raise
                lost = True
            if lost:
                self._reopen()
            yield

    @contextlib.contextmanager
    def transaction(self) -> Iterator[duckdb.DuckDBPyConnection]:
        """For what belongs in the same file and has to fit with it (distill_core.lineage)."""
        with self._held(), self._together():
            yield self._db

    # writing

    def write(self, events: list[CaptureEvent]) -> None:
        """All or none. Scrubbing is the slow part and happens before the store is locked, so a deletion never waits
        for it; one that arrives in between is still seen, because blocks are looked up after."""
        self._keep([(e, *self._sides(e)) for e in events if e.keep is not Keep.OFF])

    def write_counts(self, events: list[CaptureEvent]) -> list[CaptureEvent]:
        """All or none, and at once: neither a slow scrubber nor a crash costs the record of a call. Gives back those
        whose text is still to come, by `add_text`."""
        ready: list[Ready] = [(e, (), self._why_not(e) or LATER) for e in events if e.keep is not Keep.OFF]
        return [e for e, _, why_not in self._keep(ready) if why_not is LATER]

    def add_text(self, e: CaptureEvent) -> None:
        """Only to a record that is there and still waits for it, so one that was deleted meanwhile stays gone."""
        waits = "tenant = ? AND request_id = ? AND no_text = ?"
        it = [e.tenant, e.request_id, LATER]
        with self._held():
            if not self._db.execute(f"SELECT 1 FROM requests WHERE {waits}", it).fetchone():  # noqa: S608
                return
        sides, why_not = self._sides(e)
        with self._held(), self._together():
            sql = f"UPDATE requests SET no_text = ? WHERE {waits} RETURNING 1"  # noqa: S608
            if self._db.execute(sql, [why_not, *it]).fetchone():
                self._insert("texts", _texts(e, sides))

    def _keep(self, ready: Sequence[Ready]) -> list[Ready]:
        """Gives back what nobody had deleted before it came."""
        with self._held():
            with self._together():
                events = [e for e, _, _ in ready]
                blocked, read = self._blocked(events)
                if read:  # the calls beside these were made with the same document, whenever they come
                    removed = sum(self._take_the_rest(*run, at) for run, at in read.items())
                    blocked, _ = self._blocked(events)
                for e in blocked:
                    if e.run_id:  # word of how this run went may have come before it did
                        self._forget_outcomes(e.tenant, [e.run_id])
                gone = {id(e) for e in blocked}
                kept = [r for r in ready if id(r[0]) not in gone]
                # an import may bring a call for the second time, and what comes last counts
                for imported, rows in itertools.groupby(kept, lambda r: r[0].route == "import"):
                    for batch in _no_id_twice(rows) if imported else [list(rows)]:
                        self._write_all(batch, imported)
            if read and removed:
                self._clean()
            return kept

    def _take_the_rest(self, tenant: str, app: str, run_id: str, at: float) -> int:
        """The calls of a run that began before one of its documents was deleted, those that are here and those that
        are still on their way."""
        block = """INSERT INTO blocked (tenant, kind, code, deleted_at) SELECT $tenant, $rest, $run, $at
            WHERE NOT EXISTS (SELECT 1 FROM blocked WHERE tenant = $tenant AND kind = $rest AND code = $run
                AND greatest(deleted_at, coalesce(newest, 0)) >= $at)"""
        self._db.execute(block, {"tenant": tenant, "rest": REST, "run": f"{app} {run_id}", "at": at})
        return self._remove("tenant = ? AND app = ? AND run_id = ? AND started_at <= ?", [tenant, app, run_id, at])

    @contextlib.contextmanager
    def _together(self) -> Iterator[None]:
        """One transaction. After any failure the connection can be used again."""
        self._db.execute("BEGIN")
        try:
            yield
            self._db.execute("COMMIT")
        except BaseException:
            try:
                self._db.execute("ROLLBACK")
            except duckdb.Error:  # a failed commit may have closed it already; a fresh connection holds nothing open
                self._reopen()
            raise

    def _why_not(self, e: CaptureEvent) -> str | None:
        """Why there is no text to scrub."""
        if e.keep is not Keep.CONTENT:
            return "counts only"
        if not e.completed or e.status != 200:
            return "no whole answer"
        if self._scrub is None:
            return "counts only"
        if e.request_body is None or e.response_body is None:  # capture had no room for it
            return "too much at once"
        return None

    def _sides(self, e: CaptureEvent) -> tuple[tuple[Scrubbed, ...], str | None]:
        """The scrubbed text, or why there is none."""
        if why_not := self._why_not(e):
            return (), why_not
        assert self._scrub and e.request_body is not None and e.response_body is not None  # noqa: S101
        sides = self._scrub(e.run_id or e.request_id, e.request_body, e.response_body)
        return (sides, None) if sides else ((), "not safely scrubbed")

    def _write_all(self, rows: Sequence[Ready], imported: bool) -> None:
        """One statement for a table, however many rows: one for each row takes about twenty times as long."""
        requests, sources, texts = list[Row](), list[Row](), list[Row]()
        for e, sides, why_not in rows:
            used_in, used_out = token_counts(e.usage_tail)
            requests.append((
                e.request_id, e.tenant, e.app, e.at, e.run_id, e.task, e.endpoint, e.model, e.route, e.status,
                e.streamed, e.completed, e.total_ms, e.upstream_ms, e.overhead_ms, e.first_byte_ms, used_in, used_out,
                self._source, e.links.user, e.links.conversation, e.shadow_of, e.first_word_ms, why_not, e.host,
            ))  # fmt: skip
            sources += [(e.tenant, e.request_id, code) for code in e.links.sources]
            texts += _texts(e, sides)
        if imported:  # it may bring the text of a call of which only counts were kept before
            again = "tenant = ? AND request_id IN (SELECT unnest(?::VARCHAR[]))"
            for tenant, of in itertools.groupby(sorted((r[1], r[0]) for r in requests), lambda r: r[0]):
                ids = [i for _, i in of]
                for table in ("sources", "texts"):
                    self._db.execute(f"DELETE FROM {table} WHERE {again}", [tenant, ids])  # noqa: S608
        self._insert("requests", requests, "INSERT OR REPLACE" if imported else "INSERT")
        self._insert("sources", sources)
        self._insert("texts", texts)

    def _insert(self, table: str, rows: Sequence[Row], how: str = "INSERT") -> None:
        if rows:
            columns = ", ".join(f"unnest(?::{kind}[])" for kind in self._types[table])
            self._db.execute(f"{how} INTO {table} SELECT {columns}", [list(c) for c in zip(*rows, strict=True)])

    def _blocked(self, events: Sequence[CaptureEvent]) -> tuple[list[CaptureEvent], dict[tuple[str, str, str], float]]:
        """Those that somebody has deleted before they came, and the runs among them that read a deleted document, with
        the time of that deletion."""
        if not events:
            return [], {}
        wanted = [(e.tenant, kind, code) for e in events for kind, code in _codes(e)]
        # `newest` counts too, or records come back that were deleted while the clock was behind
        found = self._db.execute(
            """SELECT tenant, kind, code, max(greatest(deleted_at, coalesce(newest, 0))) FROM blocked
            WHERE (tenant, kind, code) IN (SELECT (unnest(?::VARCHAR[]), unnest(?::VARCHAR[]), unnest(?::VARCHAR[])))
            GROUP BY ALL""",
            [list(c) for c in zip(*wanted, strict=True)] or [[], [], []],
        ).fetchall()
        until = {(tenant, kind, code): at for tenant, kind, code, at in found}
        spans = self._db.execute(
            "SELECT tenant, code, since, greatest(deleted_at, coalesce(newest, 0)) FROM blocked WHERE kind = ?",
            [EVERYTHING],
        ).fetchall()

        def refused(e: CaptureEvent) -> bool:
            # A user who deleted everything may carry on using the app: only what is older than the deletion is refused.
            # So it is with the rest of a run. Anything else that was deleted stays blocked for good.
            ends = ((kind, until.get((e.tenant, kind, code))) for kind, code in _codes(e))
            if any(at is not None and (kind not in ("user", REST) or at >= e.at) for kind, at in ends):
                return True
            return any((e.tenant, e.app) == (tenant, app) and since <= e.at <= at for tenant, app, since, at in spans)

        read = dict[tuple[str, str, str], float]()
        for e in events:
            when = [at for code in e.links.sources if (at := until.get((e.tenant, "source", code))) is not None]
            if e.run_id and when:
                run = (e.tenant, e.app, e.run_id)
                read[run] = max(*when, read.get(run, 0.0))
        return [e for e in events if refused(e)], read

    def note_outcome(self, tenant: str, app: str, run_id: str, said: Mapping[str, str]) -> bool:
        """How a run went, as the app tells it. The last word on each kind counts. False if the run was deleted.

        The run itself may still be on its way here, so one nobody has seen yet is no mistake."""
        with self._held(), self._together():
            sql = "SELECT 1 FROM blocked WHERE tenant = ? AND kind IN ('run', 'outcome') AND code = ? LIMIT 1"
            if self._db.execute(sql, [tenant, run_id]).fetchone():
                return False
            for kind, value in said.items():
                row = [tenant, app, run_id, kind, value, self._clock()]
                self._db.execute("INSERT OR REPLACE INTO outcomes VALUES (?, ?, ?, ?, ?, ?)", row)
        return True

    # forgetting

    def delete(self, tenant: str, kind: str, code: str) -> int:
        """Remove every record of a user, conversation, source or run, and block it. Returns how many went."""
        return self._delete(tenant, kind, code, FIND[kind], [code])

    def delete_since(self, tenant: str, app: str, since: float) -> int:
        """Remove every call that an app has made from this moment until now, and what it has told since. There is no
        "until a moment": the calls after it repeat what was said before."""
        return self._delete(tenant, EVERYTHING, app, "app = ? AND started_at >= ?", [app, since], since)

    def knows(self, tenant: str, app: str) -> bool:
        """Whether anything of this app is kept."""
        with self._held():
            sql = "SELECT 1 FROM requests WHERE tenant = ? AND app = ? LIMIT 1"
            return self._db.execute(sql, [tenant, app]).fetchone() is not None

    def _delete(
        self, tenant: str, kind: str, code: str, where: str, args: list[Any], since: float | None = None
    ) -> int:
        """Deletions are numbered (`no`), because a clock may be put right between two of them."""
        with self._held():
            with self._together():
                # what became of these runs goes too, and word of it that is still on its way is refused
                theirs = f"SELECT DISTINCT run_id FROM requests WHERE tenant = ? AND {where} AND run_id IS NOT NULL"  # noqa: S608
                runs = [r[0] for r in self._db.execute(theirs, [tenant, *args]).fetchall()] + [code] * (kind == "run")
                self._forget_outcomes(tenant, runs)
                if since is not None:
                    told = "DELETE FROM outcomes WHERE tenant = ? AND app = ? AND told_at >= ?"
                    self._db.execute(told, [tenant, *args])
                last = f"SELECT max(started_at) FROM requests WHERE tenant = ? AND {where}"  # noqa: S608
                (newest,) = self._db.execute(last, [tenant, *args]).fetchone() or (None,)
                if kind == "source":
                    rest = f"""INSERT INTO blocked (tenant, kind, code, deleted_at, newest)
                        SELECT DISTINCT tenant, ?, concat(app, ' ', run_id), ?, ?::DOUBLE FROM requests
                        WHERE tenant = ? AND {where} AND run_id IS NOT NULL"""  # noqa: S608
                    self._db.execute(rest, [REST, self._clock(), newest, tenant, code])
                removed = self._remove(f"tenant = ? AND {where}", [tenant, *args])
                block = """INSERT INTO blocked (tenant, kind, code, deleted_at, removed, no, newest, since)
                    SELECT ?, ?, ?, ?, ?, coalesce(max(no), 0) + 1, ?, ? FROM blocked"""
                self._db.execute(block, [tenant, kind, code, self._clock(), removed, newest, since])
            self._clean()
            return removed

    def _forget_outcomes(self, tenant: str, runs: list[str]) -> None:
        """What became of these runs, and word of it that is still on its way."""
        late = """INSERT INTO blocked (tenant, kind, code, deleted_at)
            SELECT ?, 'outcome', run, ? FROM (SELECT unnest(?::VARCHAR[]) AS run)
            WHERE run NOT IN (SELECT code FROM blocked WHERE tenant = ? AND kind = 'outcome')"""
        self._db.execute(late, [tenant, self._clock(), runs, tenant])
        of_these = "tenant = ? AND run_id IN (SELECT unnest(?::VARCHAR[]))"
        self._db.execute(f"DELETE FROM outcomes WHERE {of_these}", [tenant, runs])  # noqa: S608

    def purge(self) -> int:
        """Remove everything past its keeping time."""
        with self._held():
            with self._together():
                self._db.execute("DELETE FROM outcomes WHERE told_at < ?", [self._clock() - self._keep_s])
                removed = self._remove("started_at < ?", [self._clock() - self._keep_s])
            self._clean()
            return removed

    def gone(self, tenant: str, request_ids: Iterable[str]) -> set[str]:
        """Which of these records may no longer be used: deleted, or past their keeping time. Whoever holds an exported
        copy (a training set) has to ask right before using it."""
        asked = set(request_ids)
        sql = "SELECT request_id FROM requests WHERE tenant = ? AND started_at >= ?"
        with self._held():
            kept = self._db.execute(sql, [tenant, self._clock() - self._keep_s]).fetchall()
        return asked - {r[0] for r in kept}

    def found(self, tenant: str, request_ids: Iterable[str]) -> dict[str, str | None]:
        """Which of these records are here, each with the reason why it has no text, or None when it has."""
        sql = (
            "SELECT request_id, no_text FROM requests WHERE tenant = ? AND request_id IN (SELECT unnest(?::VARCHAR[]))"
        )
        with self._held():
            return dict(self._db.execute(sql, [tenant, list(request_ids)]).fetchall())

    def _remove(self, where: str, args: list[Any]) -> int:
        found = self._db.execute(f"SELECT request_id FROM requests WHERE {where}", args).fetchall()  # noqa: S608
        ids = [r[0] for r in found]
        if ids:
            for table in ("texts", "sources", "requests"):
                self._db.execute(f"DELETE FROM {table} WHERE request_id IN (SELECT unnest(?::VARCHAR[]))", [ids])  # noqa: S608
            self._db.execute("INSERT INTO unclean VALUES (?)", [self._clock()])
        return len(ids)

    def _clean(self) -> None:
        """Rewrite the file when deleted text may still be in it. The note that it is stays until that has worked, so
        after a full disk or a crash the next deletion, purge or start tries again."""
        if self._db.execute("SELECT count(*) FROM unclean").fetchone() != (0,):
            self._compact()

    def _reopen(self) -> None:
        if self._path is None:
            raise RuntimeError("a store in memory can't be opened again")
        self._db.close()
        self._db = self._connect(str(self._path))

    def _connect(self, path: str) -> duckdb.DuckDBPyConnection:
        # which file it is, looked up before it's opened: if it is swapped in between, it's opened once more
        file = _identity(self._path) if self._path and self._path.exists() else None
        db = duckdb.connect(path)
        self._file = file or (_identity(self._path) if self._path else None)
        return db

    @property
    def _fresh(self) -> Path:
        assert self._path is not None  # noqa: S101 - only called for stores on disk
        return self._path.with_name(self._path.name + ".fresh")

    def _compact(self) -> None:
        """Copy what is left into a new file and swap it in: DuckDB keeps deleted text in the old one."""
        if self._path is None:
            self._db.execute("DELETE FROM unclean")
            return
        self._fresh.unlink(missing_ok=True)
        row = self._db.execute("SELECT current_database()").fetchone()
        name = row[0] if row else ""
        self._db.execute(f"ATTACH '{str(self._fresh).replace(chr(39), chr(39) * 2)}' AS fresh")
        try:
            self._db.execute(f'COPY FROM DATABASE "{name}" TO fresh')
            self._db.execute("DELETE FROM fresh.unclean")
        finally:
            self._db.execute("DETACH fresh")
        self._db.close()
        try:
            self._fresh.replace(self._path)
            self._path.with_name(self._path.name + ".wal").unlink(missing_ok=True)
        finally:
            self._db = self._connect(str(self._path))

    # reading

    def training_rows(self, tenant: str, task: str | None = None, app: str | None = None) -> list[dict[str, Any]]:
        """Scrubbed text of the records that may still be used and may teach a model, oldest first."""
        sql = f"""
            SELECT r.request_id, r.run_id, r.task, r.started_at, r.model, r.host, r.source, r.user_code,
                r.conversation_code, q.train, a.train
            FROM requests r
            JOIN texts q ON q.request_id = r.request_id AND q.tenant = r.tenant AND q.side = 'request'
            JOIN texts a ON a.request_id = r.request_id AND a.tenant = r.tenant AND a.side = 'reply'
            WHERE r.tenant = ? AND r.started_at >= ? AND {MAY_TEACH}
              AND r.task IS NOT DISTINCT FROM coalesce(?, r.task) AND r.app = coalesce(?, r.app)
            ORDER BY r.started_at, r.request_id"""  # noqa: S608
        names = (
            "request_id", "run_id", "task", "at", "model", "host", "source", "user_code", "conversation_code",
            "request", "reply",
        )  # fmt: skip
        with self._held():
            rows = self._db.execute(sql, [tenant, self._clock() - self._keep_s, task, app]).fetchall()
        return [dict(zip(names, r, strict=True)) for r in rows]

    def runs(
        self, tenant: str, app: str, *, task: str | None = None, before: tuple[float, str] | None = None, most: int = 50
    ) -> list[dict[str, Any]]:
        """Runs that began before `before` (its start and id), the latest first. Copies made for a small model in
        shadow are no steps of a run: nobody saw them."""
        having = "HAVING (began, id) < (?, ?)" if before else ""
        sql = f"""
            SELECT coalesce(run_id, request_id) AS id, min(started_at) AS began,
                CASE WHEN count(total_ms) = count(*)
                    THEN max(started_at + total_ms / 1000) - min(started_at) END AS took_s, count(*) AS calls,
                bool_or(run_id IS NOT NULL) AS in_a_run,
                count(*) FILTER (NOT completed OR status <> 200) AS failed,
                list(task ORDER BY started_at, request_id) FILTER (task IS NOT NULL) AS tasks,
                list(route ORDER BY started_at, request_id) AS routes,
                CASE WHEN count(input_tokens) = count(*) THEN sum(input_tokens) END::BIGINT AS input_tokens,
                CASE WHEN count(output_tokens) = count(*) THEN sum(output_tokens) END::BIGINT AS output_tokens,
                count(*) FILTER (request_id IN (SELECT request_id FROM texts)) AS with_text
            FROM requests
            WHERE tenant = ? AND app = ? AND started_at >= ? AND shadow_of IS NULL
            GROUP BY ALL {having} {"AND" if having else "HAVING"} (?::VARCHAR IS NULL OR list_contains(tasks, ?))
            ORDER BY began DESC, id DESC LIMIT ?"""  # noqa: S608 - no value of a caller's is in it
        args = [tenant, app, self._clock() - self._keep_s, *(before or ()), task, task, most]
        with self._held():
            found = self._rows(sql, args)
            said = self._outcomes(tenant, app, [r["id"] for r in found])
        return [r | {"outcome": said.get(r["id"], {})} for r in found]

    def run(self, tenant: str, app: str, run_id: str) -> list[dict[str, Any]]:
        """Every call of a run in the order they were made, with copies made in shadow. Empty when there is none."""
        sql = """
            SELECT r.request_id AS id, r.started_at AS at, r.task, r.endpoint, r.model, r.route, r.status, r.completed,
                r.streamed, r.total_ms, r.first_word_ms, r.overhead_ms, r.input_tokens, r.output_tokens, r.shadow_of,
                r.no_text, q.display AS request, a.display AS reply, q.tags AS request_tags, a.tags AS reply_tags,
                r.run_id IS NOT NULL AS in_a_run, r.user_code IS NOT NULL AS of_user,
                r.conversation_code IS NOT NULL AS of_conversation,
                (SELECT count(DISTINCT s.source_code) FROM sources s
                 WHERE s.tenant = r.tenant AND s.request_id = r.request_id) AS documents
            FROM requests r
            LEFT JOIN texts q ON q.request_id = r.request_id AND q.tenant = r.tenant AND q.side = 'request'
            LEFT JOIN texts a ON a.request_id = r.request_id AND a.tenant = r.tenant AND a.side = 'reply'
            WHERE r.tenant = ? AND r.app = ? AND r.started_at >= ?
                AND (r.run_id = ? OR (r.run_id IS NULL AND r.request_id = ?))
            ORDER BY r.started_at, r.shadow_of IS NOT NULL, r.request_id"""
        with self._held():
            return self._rows(sql, [tenant, app, self._clock() - self._keep_s, run_id, run_id])

    def calls(self, tenant: str, app: str) -> list[dict[str, Any]]:
        """Every call the original model answered, oldest first, to work out what kinds of work there are. With the
        text only of those the app gave no name, since for the others its name says what they are."""
        sql = f"""
            SELECT r.request_id AS id, coalesce(r.run_id, r.request_id) AS run, r.task, r.started_at AS at, r.model,
                r.input_tokens, r.output_tokens, r.total_ms, r.user_code AS person, r.conversation_code AS conversation,
                r.no_text, md5(q.train) AS text_code, CASE WHEN r.task IS NULL THEN q.train END AS request
            FROM requests r
            LEFT JOIN texts q ON q.request_id = r.request_id AND q.tenant = r.tenant AND q.side = 'request'
            WHERE r.tenant = ? AND r.app = ? AND r.started_at >= ? AND r.status = 200 AND r.completed AND {MAY_TEACH}
                AND r.endpoint = 'chat/completions'
            ORDER BY r.started_at, r.request_id"""  # noqa: S608
        with self._held():
            return self._rows(sql, [tenant, app, self._clock() - self._keep_s])

    def asked(
        self, tenant: str, app: str, task: str, since: float, until: float, *, most: int = 5_000, each: int = 20
    ) -> tuple[list[dict[str, Any]], int, int]:
        """What a task's models were asked after `since` and up to `until`, whichever answered, to compare one time with
        another. Oldest first and without the text (`requests_of`). Also how many calls there were, and how many of
        them have a text: only those are in the list.

        More than `most` calls make a sample: a person's day is in it (up to `each` calls) or it isn't. Single calls
        drawn at random would bring more of the busy days, and look like other people."""
        sql = """
            WITH those AS (
                SELECT r.request_id AS id, r.started_at AS asked_at, r.user_code AS person,
                    r.conversation_code AS conversation, r.run_id AS run, r.route,
                    r.request_id IN (SELECT request_id FROM texts WHERE tenant = ? AND side = 'request') AS has_text,
                    md5(coalesce(r.user_code, r.conversation_code, r.run_id, r.request_id) || '|'
                        || floor((? - r.started_at) / 86400)::BIGINT) AS their_day
                FROM requests r
                WHERE r.tenant = ? AND r.app = ? AND r.task = ? AND r.started_at > ? AND r.started_at <= ?
                    AND r.started_at >= ? AND r.shadow_of IS NULL AND r.endpoint = 'chat/completions'
                    AND r.route <> 'cache'),
            few AS (
                SELECT *, row_number() OVER (PARTITION BY their_day ORDER BY md5(id)) AS nth FROM those WHERE has_text),
            counted AS (
                SELECT *, row_number() OVER (ORDER BY their_day, nth) AS so_far FROM few WHERE nth <= ?)
            SELECT id, asked_at AS at, person, conversation, run, route, (SELECT count(*) FROM those) AS calls,
                (SELECT count(*) FROM few) AS with_text
            FROM counted WHERE so_far <= ? ORDER BY asked_at, id"""
        oldest = self._clock() - self._keep_s
        with self._held():
            rows = self._rows(sql, [tenant, until, tenant, app, task, since, until, oldest, each, most])
            if not rows:
                count = """SELECT count(*) FROM requests WHERE tenant = ? AND app = ? AND task = ? AND started_at > ?
                    AND started_at <= ? AND started_at >= ? AND shadow_of IS NULL AND endpoint = 'chat/completions'
                    AND route <> 'cache'"""
                found = self._db.execute(count, [tenant, app, task, since, until, oldest]).fetchone()
                return [], found[0] if found else 0, 0
        return rows, rows[0]["calls"], rows[0]["with_text"]

    def requests_of(self, tenant: str, request_ids: list[str]) -> dict[str, str]:
        """The scrubbed requests that are still there."""
        sql = """SELECT request_id, train FROM texts
            WHERE tenant = ? AND side = 'request' AND request_id IN (SELECT unnest(?::VARCHAR[]))"""
        with self._held():
            return dict(self._db.execute(sql, [tenant, request_ids]).fetchall())

    def outcomes_between(
        self, tenant: str, app: str, task: str, since: float, until: float, most: int = 20_000
    ) -> list[dict[str, Any]]:
        """What the app told, in that time, of runs with a call of this task."""
        sql = """
            SELECT o.run_id AS run, o.kind, o.value, o.told_at AS at, r.person
            FROM outcomes o JOIN (
                SELECT run_id, max(user_code) AS person FROM requests
                WHERE tenant = ? AND app = ? AND task = ? AND shadow_of IS NULL AND started_at >= ? GROUP BY run_id
            ) r ON r.run_id = o.run_id
            WHERE o.tenant = ? AND o.app = ? AND o.told_at > ? AND o.told_at <= ? AND o.told_at >= ?
            ORDER BY md5(coalesce(r.person, o.run_id)), o.run_id, o.kind LIMIT ?"""
        oldest = self._clock() - self._keep_s
        with self._held():
            return self._rows(sql, [tenant, app, task, oldest, tenant, app, since, until, oldest, most])

    def examples(self, tenant: str, app: str, of_each: int = 60, most: int = 2_000) -> list[dict[str, Any]]:
        """The text of the newest calls of each job the app gave a name, to see what kind of work it is."""
        sql = f"""
            SELECT r.request_id AS id, coalesce(r.run_id, r.request_id) AS run, r.task, r.user_code AS person,
                q.train AS request
            FROM requests r
            JOIN texts q ON q.request_id = r.request_id AND q.tenant = r.tenant AND q.side = 'request'
            WHERE r.tenant = ? AND r.app = ? AND r.started_at >= ? AND r.status = 200 AND r.completed AND {MAY_TEACH}
                AND r.endpoint = 'chat/completions' AND r.task IS NOT NULL AND q.train IS NOT NULL
            QUALIFY row_number() OVER (PARTITION BY r.task ORDER BY r.started_at DESC, r.request_id) <= ?
            ORDER BY row_number() OVER (PARTITION BY r.task ORDER BY r.started_at DESC, r.request_id), r.task
            LIMIT ?"""  # noqa: S608
        with self._held():
            return self._rows(sql, [tenant, app, self._clock() - self._keep_s, of_each, most])

    def outcome(self, tenant: str, app: str, run_id: str) -> dict[str, str]:
        with self._held():
            return self._outcomes(tenant, app, [run_id]).get(run_id, {})

    def _outcomes(self, tenant: str, app: str, runs: list[str]) -> dict[str, dict[str, str]]:
        sql = """SELECT run_id, kind, value FROM outcomes
            WHERE tenant = ? AND app = ? AND run_id IN (SELECT unnest(?::VARCHAR[])) ORDER BY kind"""
        out: dict[str, dict[str, str]] = {}
        for run, kind, value in self._db.execute(sql, [tenant, app, runs]).fetchall():
            out.setdefault(run, {})[kind] = value
        return out

    def _rows(self, sql: str, args: list[Any]) -> list[dict[str, Any]]:
        found = self._db.execute(sql, args)
        names = [d[0] for d in found.description]
        return [dict(zip(names, r, strict=True)) for r in found.fetchall()]

    def count(self, tenant: str) -> int:
        with self._held():
            row = self._db.execute("SELECT count(*) FROM requests WHERE tenant = ?", [tenant]).fetchone()
        return int(row[0]) if row else 0


def _texts(e: CaptureEvent, sides: tuple[Scrubbed, ...]) -> list[Row]:
    named = zip(("request", "reply"), sides, strict=False)
    return [(e.tenant, e.request_id, side, t.display, t.train, json.dumps(t.tags)) for side, t in named]


def _codes(e: CaptureEvent) -> list[tuple[str, str]]:
    """What a deletion could name to reach this record."""
    whose = [("user", e.links.user), ("conversation", e.links.conversation), ("run", e.run_id)]
    whose += [(REST, f"{e.app} {e.run_id}")] if e.run_id else []
    return [(kind, code) for kind, code in [*whose, *(("source", s) for s in e.links.sources)] if code]


def _no_id_twice(rows: Iterable[Ready]) -> Iterator[list[Ready]]:
    """In pieces, because one statement can't replace a row that it has just written."""
    piece = dict[str, Ready]()
    for r in rows:
        if r[0].request_id in piece:
            yield [*piece.values()]
            piece.clear()
        piece[r[0].request_id] = r
    if piece:
        yield [*piece.values()]


def _identity(path: Path) -> tuple[int, int]:
    s = path.stat()
    return s.st_dev, s.st_ino


COUNTS = re.compile(rb'"(prompt|completion)_tokens"\s*:\s*(\d+)')


def token_counts(tail: bytes) -> tuple[int | None, int | None]:
    """Token counts from the end of a reply, streamed or not. The last mention wins."""
    found = {kind: int(n) for kind, n in COUNTS.findall(tail)}
    return found.get(b"prompt"), found.get(b"completion")


class CountsFirst:
    """The store as the gateway's recorder uses it: what is known of a call at once, its text when scrubbed."""

    def __init__(self, store: TraceStore) -> None:
        self.write, self.add_text = store.write_counts, store.add_text
