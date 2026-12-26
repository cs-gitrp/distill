"""Which model learned from whom, so that a deletion reaches the models too (ADR-0022).

It lives in the trace store's file, next to the blocks a deletion leaves there, and guarantees:

- **No model learns unseen.** `begin` is asked right before training. In one step it says which records may not be used
  any more and notes whom the rest came from.
- **A list that can be asked, not read.** For every person, conversation, document and run a model learned from there is
  the hash of the model's own salt with their code. With a code one can ask whether it's in; without one the list says
  nothing.
- **Nothing to forget to write.** What a deletion reached is worked out from the blocks, each time it's asked.
- **The list goes with the model.** Once its files are gone, only the entries of deletions that reached it stay, for the
  report.
"""

from __future__ import annotations

import hashlib
import secrets
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

from .store import DAY, MAY_TEACH, TraceStore

REPLACE_WITHIN_DAYS = 7.0
LONGEST_DAYS = 30.0
KINDS = ("user", "conversation", "source", "run")

SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    tenant VARCHAR NOT NULL, app VARCHAR NOT NULL, task VARCHAR NOT NULL, name VARCHAR NOT NULL,
    base VARCHAR NOT NULL, dataset VARCHAR NOT NULL, plan VARCHAR NOT NULL, files VARCHAR NOT NULL,
    made_up BOOLEAN NOT NULL,
    records INTEGER NOT NULL, left_out INTEGER NOT NULL, people INTEGER NOT NULL, oldest DOUBLE, newest DOUBLE,
    salt VARCHAR NOT NULL, began DOUBLE NOT NULL, ready DOUBLE, weights VARCHAR, serves_as VARCHAR, ended DOUBLE,
    why VARCHAR, files_gone DOUBLE, PRIMARY KEY (tenant, name));
CREATE TABLE IF NOT EXISTS learned_from (tenant VARCHAR NOT NULL, model VARCHAR NOT NULL, mark VARCHAR NOT NULL);
"""

# Everybody and everything the records in `those` can be traced to: what a deletion can be asked for.
TRACES = """
    SELECT 'user' AS kind, user_code AS code FROM those WHERE user_code IS NOT NULL
    UNION SELECT 'conversation', conversation_code FROM those WHERE conversation_code IS NOT NULL
    UNION SELECT 'run', run_id FROM those WHERE run_id IS NOT NULL
    UNION SELECT 'source', s.source_code FROM sources s JOIN those t USING (tenant, request_id)"""
MARK = "sha256(concat({salt}, ' ', {of}.kind, ' ', {of}.code))"
REACHED = f"""
    SELECT m.name, b.kind, b.code, b.deleted_at AS at
    FROM models m JOIN blocked b ON b.tenant = m.tenant AND b.kind <> 'outcome' AND b.deleted_at >= m.began
    JOIN learned_from l ON l.tenant = m.tenant AND l.model = m.name AND l.mark = {MARK.format(salt="m.salt", of="b")}
    WHERE m.tenant = ? AND NOT m.made_up"""  # noqa: S608


class NotNow(ValueError):
    """What was asked doesn't fit with what is known about this model."""


@dataclass(frozen=True, slots=True)
class Plan:
    """What a training job says before it starts."""

    tenant: str
    app: str
    task: str
    name: str  # of this training, used once: the weights get theirs when they exist
    base: str
    dataset: str  # the hash of the training set
    files: str  # where the weights will be, for whoever has to delete them
    plan: str  # the hash of the ledger entry that announced it


@dataclass(frozen=True, slots=True)
class Start:
    ticket: str  # shown again with the finished weights: those of another start had another list
    leave_out: frozenset[str] = frozenset()  # records of the set that may not be used
    records: int = 0
    people: int = 0


class Lineage:
    def __init__(self, store: TraceStore, replace_within_days: float = REPLACE_WITHIN_DAYS) -> None:
        if not 0 < replace_within_days <= LONGEST_DAYS:
            raise ValueError(f"a model has to be replaced within {LONGEST_DAYS:.0f} days of a deletion, or sooner")
        self._store = store
        self._within_s = replace_within_days * DAY
        with store.transaction() as db:
            db.execute(SCHEMA)

    # what a training job says

    def begin(self, plan: Plan, records: Collection[str]) -> Start:
        """Right before training. A job that stopped may begin again under the same name, with a list made afresh."""
        asked = sorted(set(records))
        if not asked:
            raise NotNow("a model learns from records, or from made-up data and says so")
        those = f"""
            CREATE OR REPLACE TEMP TABLE those AS
            SELECT r.tenant, r.request_id, r.user_code, r.conversation_code, r.run_id, r.started_at FROM requests r
            WHERE r.tenant = ? AND r.app = ? AND r.started_at >= ? AND {MAY_TEACH}
                AND r.request_id IN (SELECT unnest(?::VARCHAR[]))
                AND r.request_id IN (SELECT request_id FROM texts WHERE tenant = r.tenant)"""  # noqa: S608
        count = """SELECT count(*), count(DISTINCT coalesce(user_code, run_id, request_id)), min(started_at),
            max(started_at) FROM those"""
        mark = MARK.format(salt="?", of="t")
        with self._store.transaction() as db:
            salt, at = self._make_room(db, plan), self._store.now()
            db.execute(those, [plan.tenant, plan.app, at - self._store.kept_for_days * DAY, asked])
            kept = {r[0] for r in db.execute("SELECT request_id FROM those").fetchall()}
            if not kept:
                raise NotNow("none of these records may be used any more")
            n, people, oldest, newest = db.execute(count).fetchone() or (0, 0, None, None)
            db.execute(
                f"INSERT INTO learned_from SELECT ?, ?, {mark} FROM ({TRACES}) t",  # noqa: S608
                [plan.tenant, plan.name, salt],
            )
            db.execute("DROP TABLE those")
            self._note(db, plan, (False, n, len(asked) - n, people, oldest, newest, salt, at))
        return Start(_ticket(salt), frozenset(asked) - kept, n, people)

    def begin_made_up(self, plan: Plan) -> Start:
        """A model that learns from made-up data only, on the word of whoever trains it. There is nobody to find."""
        with self._store.transaction() as db:
            salt = self._make_room(db, plan)
            self._note(db, plan, (True, 0, 0, 0, None, None, salt, self._store.now()))
        return Start(_ticket(salt))

    def ready(self, tenant: str, app: str, name: str, ticket: str, weights: str, serves_as: str) -> None:
        """The training is over. `serves_as` is the name its server will know the weights by."""
        with self._store.transaction() as db:
            m = self._one(db, tenant, app, name)
            if not secrets.compare_digest(_ticket(m["salt"]), ticket):
                raise NotNow(f"{name} was begun again since, so these are not its weights")
            if m["ended"] or (m["ready"] and (m["weights"], m["serves_as"]) != (weights, serves_as)):
                raise NotNow(f"{name} is finished already")
            sql = "SELECT name FROM models WHERE tenant = ? AND serves_as = ? AND name <> ?"
            if found := db.execute(sql, [tenant, serves_as, name]).fetchone():
                raise NotNow(f"{serves_as} is what {found[0]} is served as")
            if not m["ready"]:
                sql = "UPDATE models SET ready = ?, weights = ?, serves_as = ? WHERE tenant = ? AND name = ?"
                db.execute(sql, [self._store.now(), weights, serves_as, tenant, name])

    def end(self, tenant: str, app: str, name: str, why: str) -> None:
        """It answers nobody from now on: replaced, not good enough, or never finished."""
        with self._store.transaction() as db:
            if not self._one(db, tenant, app, name)["ended"]:
                sql = "UPDATE models SET ended = ?, why = ? WHERE tenant = ? AND name = ?"
                db.execute(sql, [self._store.now(), why, tenant, name])

    def files_are_gone(self, tenant: str, app: str, name: str) -> None:
        """Somebody has deleted its weights, everywhere, and says so. Its list goes too, but for what the report on a
        deletion needs."""
        with self._store.transaction() as db:
            m = self._one(db, tenant, app, name)
            if not m["ended"]:
                raise NotNow(f"{name} hasn't ended, so its files are still needed")
            if m["files_gone"]:
                return
            stay = [_mark(m["salt"], *who) for who in self._reached(db, tenant).get(name, {})]
            sql = "UPDATE models SET files_gone = ? WHERE tenant = ? AND name = ?"
            db.execute(sql, [self._store.now(), tenant, name])
            sql = """DELETE FROM learned_from
                WHERE tenant = ? AND model = ? AND mark NOT IN (SELECT unnest(?::VARCHAR[]))"""
            db.execute(sql, [tenant, name, stay])
            db.execute("INSERT INTO unclean VALUES (?)", [self._store.now()])  # the next purge rewrites the file

    # what others ask

    def models(self, tenant: str, app: str) -> list[dict[str, Any]]:
        """Every model, the newest first, with how many deletions reached it and until when it may answer."""
        sql = "SELECT * EXCLUDE (tenant, app, salt) FROM models WHERE tenant = ? AND app = ? ORDER BY began DESC, name"
        with self._store.transaction() as db:
            found = _rows(db, sql, [tenant, app])
            reached = self._reached(db, tenant)
        return [m | self._after(reached.get(m["name"], {})) for m in found]

    def may_answer(self) -> dict[tuple[str, str], float | None]:
        """The finished models that haven't ended, by tenant and the name they are served as, and until when each may
        answer: None when no deletion has reached it. Any other model that learned from people may not."""
        sql = "SELECT tenant, name, serves_as FROM models WHERE ready IS NOT NULL AND ended IS NULL"
        with self._store.transaction() as db:
            using = db.execute(sql).fetchall()
            reached = {t: self._reached(db, t) for t in {row[0] for row in using}}
        return {(t, served): self._after(reached[t].get(name, {}))["replace_by"] for t, name, served in using}

    def who_learned_from(self, tenant: str, app: str, kind: str, code: str) -> list[str]:
        """The models that learned from this person, conversation, document or run, and still exist somewhere."""
        with self._store.transaction() as db:
            sql = """SELECT name, salt FROM models WHERE tenant = ? AND app = ? AND files_gone IS NULL
                ORDER BY began DESC, name"""
            marks = {_mark(salt, kind, code): name for name, salt in db.execute(sql, [tenant, app]).fetchall()}
            sql = "SELECT mark FROM learned_from WHERE tenant = ? AND mark IN (SELECT unnest(?::VARCHAR[]))"
            found = {r[0] for r in db.execute(sql, [tenant, list(marks)]).fetchall()}
        return [name for mark, name in marks.items() if mark in found]

    def deletions(self, tenant: str, most: int = 200) -> list[dict[str, Any]]:
        """What became of each deletion, the latest first: how many records went, which models it reached and what
        still has to happen. It names no code. `done` is when the last file of the last model was gone."""
        asked = """SELECT kind, code, max(deleted_at) AS at, sum(removed)::BIGINT AS removed FROM blocked
            WHERE tenant = ? AND kind <> 'outcome' GROUP BY kind, code ORDER BY max(deleted_at) DESC, code LIMIT ?"""
        with self._store.transaction() as db:
            rows = _rows(db, asked, [tenant, most])
            about = {m["name"]: m for m in _rows(db, "SELECT * FROM models WHERE tenant = ?", [tenant])}
            reached = self._reached(db, tenant)
        out = []
        for r in rows:
            who = (r["kind"], r["code"])
            models = [
                {k: about[name][k] for k in ("name", "app", "files", "ended", "files_gone")}
                | {"replace_by": at[who] + self._within_s}
                for name, at in reached.items()
                if who in at
            ]
            ends = [r["at"], *(m["files_gone"] for m in models)]
            done = None if None in ends else max(ends)
            out.append({"kind": r["kind"], "at": r["at"], "removed": r["removed"], "models": models, "done": done})
        return out

    # inside

    def _reached(self, db: Any, tenant: str) -> dict[str, dict[tuple[str, str], float]]:
        """For each model the deletions that reached it, each with the first time it was asked for since."""
        out: dict[str, dict[tuple[str, str], float]] = {}
        for name, kind, code, at in db.execute(REACHED, [tenant]).fetchall():
            of = out.setdefault(name, {})
            of[kind, code] = min(at, of.get((kind, code), at))
        return out

    def _after(self, reached: Mapping[tuple[str, str], float]) -> dict[str, Any]:
        return {"deletions": len(reached), "replace_by": min(reached.values()) + self._within_s if reached else None}

    def _one(self, db: Any, tenant: str, app: str, name: str) -> dict[str, Any]:
        sql = "SELECT * FROM models WHERE tenant = ? AND app = ? AND name = ?"
        if not (found := _rows(db, sql, [tenant, app, name])):
            raise NotNow(f"no model {name} was ever begun")
        return found[0]

    def _make_room(self, db: Any, p: Plan) -> str:
        """Forgets a start that came to nothing. Returns the salt of the new one."""
        sql = "SELECT 1 FROM models WHERE tenant = ? AND name = ? AND (ready IS NOT NULL OR ended IS NOT NULL)"
        if db.execute(sql, [p.tenant, p.name]).fetchone():
            raise NotNow(f"there is a model {p.name} already, and another one needs another name")
        db.execute("DELETE FROM learned_from WHERE tenant = ? AND model = ?", [p.tenant, p.name])
        return secrets.token_hex(16)

    def _note(self, db: Any, p: Plan, about: tuple[Any, ...]) -> None:
        row = [p.tenant, p.app, p.task, p.name, p.base, p.dataset, p.plan, p.files, *about]
        db.execute(f"INSERT OR REPLACE INTO models VALUES ({', '.join('?' * len(row))}{', NULL' * 6})", row)  # noqa: S608


def _ticket(salt: str) -> str:
    return hashlib.sha256(f"ticket {salt}".encode()).hexdigest()[:32]


def _mark(salt: str, kind: str, code: str) -> str:
    """As `MARK` makes it in the database."""
    return hashlib.sha256(f"{salt} {kind} {code}".encode()).hexdigest()


def _rows(db: Any, sql: str, args: list[Any]) -> list[dict[str, Any]]:
    found = db.execute(sql, args)
    names = [d[0] for d in found.description]
    return [dict(zip(names, r, strict=True)) for r in found.fetchall()]
