"""The trace store (prototype engine: DuckDB, one file, one writer).

What it guarantees, whoever calls it:

- **No raw text.** A row's text comes from a scrubber. Without one, only counts, timings and codes are stored.
- **90 days at most.** `retention_days` cannot be set higher, `purge` removes what is older, and reads skip it anyway.
- **Deletions stay deleted.** Deleting by user, conversation, source or run removes the rows, rewrites the file so the
  text isn't left in it, and leaves a block, so a record of the same thing arriving later (a retry, an answer that was
  still on its way) is refused. The blocks are in the same file: an old copy of the file knows nothing of deletions made
  since, so backups of it are not made. A deletion happens whole or, when the server is killed in the middle of it, not
  at all: then whoever asked for it got no answer, and asks again.
- **Copies can be checked.** `gone` says which records of an exported set may no longer be used, and
  `distill_core.lineage` which models have learned from somebody.
- **People read tags.** `runs` and `run` hand out the display text only, never the stand-ins made for training.
- **What the scrubber isn't sure of is never learnt from** (ADR-0035). If either side of a call has a doubt, no training
  text of that call is written, whatever the scrubber handed over. `piles` says how many calls that is.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

from .clock import now
from .events import CaptureEvent, Keep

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
ALTER TABLE requests ADD COLUMN IF NOT EXISTS doubts VARCHAR;
CREATE TABLE IF NOT EXISTS sources (tenant VARCHAR NOT NULL, request_id VARCHAR NOT NULL, source_code VARCHAR NOT NULL);
CREATE TABLE IF NOT EXISTS texts (
    tenant VARCHAR NOT NULL, request_id VARCHAR NOT NULL, side VARCHAR NOT NULL,
    display VARCHAR NOT NULL, train VARCHAR, tags VARCHAR NOT NULL);
ALTER TABLE texts ALTER COLUMN train DROP NOT NULL;
CREATE TABLE IF NOT EXISTS outcomes (
    tenant VARCHAR NOT NULL, app VARCHAR NOT NULL, run_id VARCHAR NOT NULL, kind VARCHAR NOT NULL,
    value VARCHAR NOT NULL, told_at DOUBLE NOT NULL, PRIMARY KEY (tenant, app, run_id, kind));
CREATE TABLE IF NOT EXISTS blocked (
    tenant VARCHAR NOT NULL, kind VARCHAR NOT NULL, code VARCHAR NOT NULL, deleted_at DOUBLE NOT NULL);
ALTER TABLE blocked ADD COLUMN IF NOT EXISTS removed INTEGER;
ALTER TABLE blocked ADD COLUMN IF NOT EXISTS no BIGINT;
CREATE TABLE IF NOT EXISTS unclean (since DOUBLE NOT NULL);
"""

# What a model may learn from: only what the original model wrote for this very request. A student must not learn from
# its own answers, and one from the cache is a copy, perhaps of the answer to other words. A new route stays out until
# it is named here. `import` is what the app's model answered before Distill was there; that is the app's word.
MAY_TEACH = "r.shadow_of IS NULL AND (r.route IN ('original', 'import') OR r.route LIKE 'escalated:%')"
# And only calls that have a training text: one the scrubber wasn't sure of has none
HAS_LESSON = """r.doubts IS NULL AND r.request_id IN
    (SELECT request_id FROM texts WHERE tenant = r.tenant AND train IS NOT NULL)"""
NOT_SAFE = "not safely scrubbed"

FIND = {
    "user": "user_code = ?",
    "conversation": "conversation_code = ?",
    "run": "run_id = ?",
    "source": "request_id IN (SELECT request_id FROM sources WHERE source_code = ?)",
}


@dataclass(frozen=True, slots=True)
class Scrubbed:
    """One side of a request with personal details removed: tags for display, stand-in values for training.

    `doubts` says what the scrubber wasn't sure of: name, address, birth_date, number or language."""

    display: str
    train: str
    tags: tuple[str, ...]
    doubts: tuple[str, ...] = ()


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
        self._db = duckdb.connect(str(path))
        self._db.execute(SCHEMA)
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
        """The store, for one caller at a time. If another program had the file when it was swapped (see `_compact`),
        the connection is closed since, and is opened again here."""
        with self._lock:
            try:
                self._db.execute("SELECT 1")
            except duckdb.ConnectionException:
                if self._over:
                    raise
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
        ready = [(e, self._sides(e)) for e in events if e.keep is not Keep.OFF]
        with self._held(), self._together():
            for e, (sides, why_not) in ready:
                self._write_one(e, sides, why_not)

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

    def _sides(self, e: CaptureEvent) -> tuple[tuple[Scrubbed, ...], str | None]:
        """The scrubbed text, or why there is none."""
        if e.keep is not Keep.CONTENT:
            return (), "counts only"
        if not e.completed or e.status != 200:
            return (), "no whole answer"
        if self._scrub is None or e.request_body is None or e.response_body is None:
            return (), "counts only"
        sides = self._scrub(e.run_id or e.request_id, e.request_body, e.response_body)
        return (sides, None) if sides else ((), NOT_SAFE)

    def _write_one(self, e: CaptureEvent, sides: tuple[Scrubbed, ...], why_not: str | None) -> None:
        if self._is_blocked(e):
            return
        used_in, used_out = token_counts(e.usage_tail)
        doubts = sorted({kind for side in sides for kind in side.doubts})
        row = [
            e.request_id, e.tenant, e.app, e.at, e.run_id, e.task, e.endpoint, e.model, e.route, e.status, e.streamed,
            e.completed, e.total_ms, e.upstream_ms, e.overhead_ms, e.first_byte_ms, used_in, used_out, self._source,
            e.links.user, e.links.conversation, e.shadow_of, e.first_word_ms, why_not, e.host,
            json.dumps(doubts) if doubts else None,
        ]  # fmt: skip
        insert = "INSERT"
        if e.route == "import":  # it may bring the text of a call of which only counts were kept before
            insert = "INSERT OR REPLACE"
            self._db.execute("DELETE FROM sources WHERE tenant = ? AND request_id = ?", [e.tenant, e.request_id])
        self._db.execute(f"{insert} INTO requests VALUES ({', '.join('?' * len(row))})", row)
        for code in e.links.sources:
            self._db.execute("INSERT INTO sources VALUES (?, ?, ?)", [e.tenant, e.request_id, code])
        for side, text in zip(("request", "reply"), sides, strict=False):
            train = None if doubts else text.train
            values = [e.tenant, e.request_id, side, text.display, train, json.dumps(text.tags)]
            self._db.execute("INSERT INTO texts VALUES (?, ?, ?, ?, ?, ?)", values)

    def _is_blocked(self, e: CaptureEvent) -> bool:
        pairs = [("user", e.links.user), ("conversation", e.links.conversation), ("run", e.run_id)]
        pairs += [("source", s) for s in e.links.sources]
        for kind, code in pairs:
            # A user who deleted everything may carry on using the app: only what is older than the deletion is refused.
            # Anything else that was deleted stays blocked for good.
            newer = " AND deleted_at >= ?" if kind == "user" else ""
            args: list[Any] = [e.tenant, kind, code] + ([e.at] if newer else [])
            sql = f"SELECT 1 FROM blocked WHERE tenant = ? AND kind = ? AND code = ?{newer} LIMIT 1"  # noqa: S608
            if code and self._db.execute(sql, args).fetchone():
                return True
        return False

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
        """Remove every record of a user, conversation, source or run, and block it. Returns how many went. Deletions
        are numbered (`no`), because a clock may be put right between two of them."""
        where = FIND[kind]
        with self._held():
            with self._together():
                # what became of these runs goes too, and word of it that is still on its way is refused
                theirs = f"SELECT DISTINCT run_id FROM requests WHERE tenant = ? AND {where} AND run_id IS NOT NULL"  # noqa: S608
                runs = [r[0] for r in self._db.execute(theirs, [tenant, code]).fetchall()] + [code] * (kind == "run")
                if runs:
                    late = """INSERT INTO blocked (tenant, kind, code, deleted_at)
                        SELECT ?, 'outcome', unnest(?::VARCHAR[]), ?"""
                    self._db.execute(late, [tenant, runs, self._clock()])
                    of_these = "tenant = ? AND run_id IN (SELECT unnest(?::VARCHAR[]))"
                    self._db.execute(f"DELETE FROM outcomes WHERE {of_these}", [tenant, runs])  # noqa: S608
                removed = self._remove(f"tenant = ? AND {where}", [tenant, code])
                block = """INSERT INTO blocked (tenant, kind, code, deleted_at, removed, no)
                    SELECT ?, ?, ?, ?, ?, coalesce(max(no), 0) + 1 FROM blocked"""
                self._db.execute(block, [tenant, kind, code, self._clock(), removed])
            self._clean()
            return removed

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
        self._db = duckdb.connect(str(self._path))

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
            self._db = duckdb.connect(str(self._path))

    # reading

    def training_rows(self, tenant: str, task: str | None = None, app: str | None = None) -> list[dict[str, Any]]:
        """Scrubbed text of the records that may still be used and may teach a model, oldest first."""
        sql = f"""
            SELECT r.request_id, r.run_id, r.task, r.started_at, r.model, r.host, r.source, r.user_code,
                r.conversation_code, q.train, a.train
            FROM requests r
            JOIN texts q ON q.request_id = r.request_id AND q.tenant = r.tenant AND q.side = 'request'
            JOIN texts a ON a.request_id = r.request_id AND a.tenant = r.tenant AND a.side = 'reply'
            WHERE r.tenant = ? AND r.started_at >= ? AND {MAY_TEACH} AND {HAS_LESSON}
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
                r.no_text, r.doubts, q.display AS request, a.display AS reply, q.tags AS request_tags,
                a.tags AS reply_tags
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
        text only of those the app gave no name, since for the others its name says what they are; and never of one the
        scrubber wasn't sure of."""
        sql = f"""
            SELECT r.request_id AS id, coalesce(r.run_id, r.request_id) AS run, r.task, r.started_at AS at, r.model,
                r.input_tokens, r.output_tokens, r.total_ms, r.user_code AS person, r.conversation_code AS conversation,
                md5(q.train) AS text_code, CASE WHEN r.task IS NULL THEN q.train END AS request
            FROM requests r
            LEFT JOIN texts q ON q.request_id = r.request_id AND q.tenant = r.tenant AND q.side = 'request'
            WHERE r.tenant = ? AND r.app = ? AND r.started_at >= ? AND r.status = 200 AND r.completed AND {MAY_TEACH}
                AND r.endpoint = 'chat/completions'
            ORDER BY r.started_at, r.request_id"""  # noqa: S608
        with self._held():
            return self._rows(sql, [tenant, app, self._clock() - self._keep_s])

    def piles(self, tenant: str, app: str) -> dict[str, Any]:
        """How many calls models may learn from, how many the scrubber wasn't sure of and why, how many it couldn't
        scrub safely, and of how many only counts were meant to be kept. Nothing of what was said."""
        sql = """
            SELECT CASE WHEN r.doubts IS NOT NULL THEN 'not_sure' WHEN r.no_text = ? THEN 'not_safely_scrubbed'
                    WHEN r.request_id IN (SELECT request_id FROM texts WHERE tenant = r.tenant) THEN 'sure'
                    ELSE 'counts_only' END AS pile, r.doubts, count(*)
            FROM requests r WHERE r.tenant = ? AND r.app = ? AND r.started_at >= ? AND r.shadow_of IS NULL
            GROUP BY ALL ORDER BY ALL"""
        with self._held():
            found = self._db.execute(sql, [NOT_SAFE, tenant, app, self._clock() - self._keep_s]).fetchall()
        piles, about = dict.fromkeys(("sure", "not_sure", "not_safely_scrubbed", "counts_only"), 0), Counter[str]()
        for pile, doubts, n in found:
            piles[pile] += n
            about.update(dict.fromkeys(json.loads(doubts or "[]"), n))
        return piles | {"not_sure_about": dict(sorted(about.items()))}  # a call with two doubts is in both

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


COUNTS = re.compile(rb'"(prompt|completion)_tokens"\s*:\s*(\d+)')


def token_counts(tail: bytes) -> tuple[int | None, int | None]:
    """Token counts from the end of a reply, streamed or not. The last mention wins."""
    found = {kind: int(n) for kind, n in COUNTS.findall(tail)}
    return found.get(b"prompt"), found.get(b"completion")
