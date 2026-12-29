"""Which model learned from whom, so that a deletion reaches the models too (ADR-0022).

It lives in the trace store's file, next to the blocks a deletion leaves there, and guarantees:

- **No model learns unseen.** `begin` is asked right before training. In one step it says which records may not be used
  any more and notes whom the rest came from.
- **A list that can be asked, not read.** For every person, conversation, document and run a model learned from there is
  the hash of the model's own salt with their code. With a code one can ask whether it's in; without one the list says
  nothing.
- **Nothing to forget to write.** What a deletion reached is worked out from the blocks, each time it's asked, by their
  numbers: a clock can be put right between two of them.
- **What is built on a model inherits its people.** A deletion that reaches a model reaches those trained further from
  it, and nothing new may be built on it.
- **The list goes with the model.** Once its files are gone, and those of all that was built on it, only the entries of
  deletions that reached it stay, for the report.
"""

from __future__ import annotations

import hashlib
import secrets
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

from .events import EVERYTHING
from .store import DAY, FOLLOWS, MAY_TEACH, TraceStore

REPLACE_WITHIN_DAYS = 7.0
LONGEST_DAYS = 30.0
KINDS = ("user", "conversation", "source", "run")

SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    tenant VARCHAR NOT NULL, app VARCHAR NOT NULL, task VARCHAR NOT NULL, name VARCHAR NOT NULL,
    base VARCHAR NOT NULL, dataset VARCHAR NOT NULL, plan VARCHAR NOT NULL, files VARCHAR NOT NULL,
    made_up BOOLEAN NOT NULL,
    records INTEGER NOT NULL, left_out INTEGER NOT NULL, people INTEGER NOT NULL, oldest DOUBLE, newest DOUBLE,
    salt VARCHAR NOT NULL, began DOUBLE NOT NULL, after BIGINT NOT NULL, parent_app VARCHAR, parent VARCHAR,
    ready DOUBLE, weights VARCHAR, serves_as VARCHAR, ended DOUBLE, why VARCHAR, files_gone DOUBLE);
CREATE TABLE IF NOT EXISTS learned_from (
    tenant VARCHAR NOT NULL, app VARCHAR NOT NULL, model VARCHAR NOT NULL, mark VARCHAR NOT NULL);
"""

# Everybody and everything the records in `those` can be traced to: what a deletion can be asked for.
TRACES = """
    SELECT 'user' AS kind, user_code AS code FROM those WHERE user_code IS NOT NULL
    UNION SELECT 'conversation', conversation_code FROM those WHERE conversation_code IS NOT NULL
    UNION SELECT 'run', run_id FROM those WHERE run_id IS NOT NULL
    UNION SELECT 'source', s.source_code FROM sources s JOIN those t USING (tenant, request_id)
    UNION SELECT 'source', s.source_code FROM sources s JOIN requests r USING (tenant, request_id)
        JOIN those t ON t.tenant = r.tenant AND t.app = r.app AND t.run_id = r.run_id"""
# When a deletion was asked for. If the clock was ahead then, the first start that saw it counts instead.
ASKED = "least({of}deleted_at, coalesce({of}seen, {of}deleted_at))"
MARK = "sha256(concat({salt}, ' ', {of}.kind, ' ', {of}.code))"
# With everything of an app since a moment go the models whose newest record came after it.
REACHED = f"""
    WITH later AS (SELECT m.tenant, m.app, m.name, m.salt, m.newest AS learned_until, b.kind, b.code, b.since,
            {ASKED.format(of="b.")} AS asked
        FROM models m JOIN blocked b ON b.tenant = m.tenant AND b.kind NOT IN {FOLLOWS} AND coalesce(b.no, 0) > m.after
        WHERE m.tenant = ?)
    SELECT b.app, b.name, b.kind, b.code, b.asked FROM later b
    JOIN learned_from l ON l.tenant = b.tenant AND l.app = b.app AND l.model = b.name
        AND l.mark = {MARK.format(salt="b.salt", of="b")}
    UNION ALL SELECT app, name, kind, code, asked FROM later
    WHERE kind = '{EVERYTHING}' AND code = app AND learned_until >= since"""  # noqa: S608

Id = tuple[str, str]  # a model of one tenant: the app it was trained for, and its name
Who = tuple[str, str]  # a kind and a code


class NotNow(ValueError):
    """What was asked doesn't fit with what is known about this model."""


@dataclass(frozen=True, slots=True)
class Plan:
    """What a training job says before it starts."""

    tenant: str
    app: str
    task: str
    name: str  # of this training, used once: the weights get theirs when they exist
    base: str  # what it is trained further from. A model of ours by the name it was begun or is served as
    dataset: str  # the hash of the training set
    files: str  # where the weights will be, for whoever has to delete them
    plan: str  # the hash of the ledger entry that announced it


@dataclass(frozen=True, slots=True)
class Start:
    ticket: str  # shown again with the finished weights: those of another start had another list
    leave_out: frozenset[str] = frozenset()  # records of the set that may not be used
    records: int = 0
    people: int = 0
    earlier: tuple[str, ...] = ()  # starts of the same name that came to nothing, but may have left weights somewhere


@dataclass(frozen=True, slots=True)
class Finished:
    """What is known about a model that can be served."""

    app: str
    name: str
    weights: str
    made_up: bool
    ended: bool
    replace_by: float | None  # until when it may answer, once a deletion has reached it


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
        """Right before training. A job that stopped may begin again under the same name, with a list made afresh. The
        first start stays on the list as ended: it may have left weights somewhere."""
        asked = sorted(set(records))
        if not asked:
            raise NotNow("a model learns from records, or from made-up data and says so")
        those = f"""
            CREATE OR REPLACE TEMP TABLE those AS
            SELECT r.tenant, r.app, r.request_id, r.user_code, r.conversation_code, r.run_id, r.started_at
            FROM requests r
            WHERE r.tenant = ? AND r.app = ? AND r.started_at >= ? AND {MAY_TEACH}
                AND r.request_id IN (SELECT unnest(?::VARCHAR[]))
                AND r.request_id IN (SELECT request_id FROM texts WHERE tenant = r.tenant)"""  # noqa: S608
        count = """SELECT count(*), count(DISTINCT coalesce(user_code, run_id, request_id)), min(started_at),
            max(started_at) FROM those"""
        mark = MARK.format(salt="?", of="t")
        with self._store.transaction() as db:
            parent = self._parent(db, plan)
            earlier, at = self._make_room(db, plan), self._store.now()
            salt = secrets.token_hex(16)
            db.execute(those, [plan.tenant, plan.app, at - self._store.kept_for_days * DAY, asked])
            kept = {r[0] for r in db.execute("SELECT request_id FROM those").fetchall()}
            if not kept:
                raise NotNow("none of these records may be used any more")
            n, people, oldest, newest = db.execute(count).fetchone() or (0, 0, None, None)
            db.execute(
                f"INSERT INTO learned_from SELECT ?, ?, ?, {mark} FROM ({TRACES}) t",  # noqa: S608
                [plan.tenant, plan.app, plan.name, salt],
            )
            db.execute("DROP TABLE those")
            self._note(db, plan, parent, (False, n, len(asked) - n, people, oldest, newest, salt, at))
        return Start(_ticket(salt), frozenset(asked) - kept, n, people, earlier)

    def begin_made_up(self, plan: Plan) -> Start:
        """A model that learns from made-up data only, on the word of whoever trains it. There is nobody to find, unless
        it is trained further from a model that learned from people."""
        salt = secrets.token_hex(16)
        with self._store.transaction() as db:
            parent = self._parent(db, plan)
            earlier = self._make_room(db, plan)
            made_up = parent is None or bool(parent["made_up"])
            self._note(db, plan, parent, (made_up, 0, 0, 0, None, None, salt, self._store.now()))
        return Start(_ticket(salt), earlier=earlier)

    def ready(self, tenant: str, app: str, name: str, ticket: str, weights: str, serves_as: str) -> None:
        """The training is over. `serves_as` is the name its server will know the weights by."""
        with self._store.transaction() as db:
            m = self._one(db, tenant, app, name)
            if not secrets.compare_digest(_ticket(m["salt"]), ticket):
                raise NotNow(f"{name} was begun again since, so these are not its weights")
            if m["ended"] or (m["ready"] and (m["weights"], m["serves_as"]) != (weights, serves_as)):
                raise NotNow(f"{name} is finished already")
            sql = """SELECT app, name, weights FROM models WHERE tenant = ? AND (app, name) <> (?, ?)
                AND ready IS NOT NULL AND (weights = ? OR (app = ? AND serves_as = ?))"""
            if found := db.execute(sql, [tenant, app, name, weights, app, serves_as]).fetchone():
                whose = found[1] if found[0] == app else "a model of another app"
                # a second list for the same weights would be a way round the first
                raise NotNow(f"these are the weights of {whose}" if found[2] == weights else f"{whose} is served so")
            if not m["ready"]:
                self._set(db, (tenant, app, name), ready=self._store.now(), weights=weights, serves_as=serves_as)

    def end(self, tenant: str, app: str, name: str, why: str) -> None:
        """It answers nobody from now on: replaced, not good enough, or never finished."""
        with self._store.transaction() as db:
            if not self._one(db, tenant, app, name)["ended"]:
                self._set(db, (tenant, app, name), ended=self._store.now(), why=why)

    def files_are_gone(self, tenant: str, app: str, name: str) -> None:
        """Somebody has deleted its weights, everywhere, and says so. Its list goes too, but for what the report on a
        deletion needs."""
        with self._store.transaction() as db:
            m = self._one(db, tenant, app, name)
            if not m["ended"]:
                raise NotNow(f"{name} hasn't ended, so its files are still needed")
            if m["files_gone"]:
                return
            self._set(db, (tenant, app, name), files_gone=self._store.now())
            self._shorten(db, tenant)
            db.execute("INSERT INTO unclean VALUES (?)", [self._store.now()])  # the next purge rewrites the file

    # what others ask

    def models(self, tenant: str, app: str) -> list[dict[str, Any]]:
        """Every model, the newest first, with how many deletions reached it and until when it may answer."""
        sql = """SELECT * EXCLUDE (tenant, app, salt, after, parent_app) FROM models WHERE tenant = ? AND app = ?
            ORDER BY began DESC, name"""
        with self._store.transaction() as db:
            found = _rows(db, sql, [tenant, app])
            reached = self._reached(db, tenant)
        return [m | self._after(reached.get((app, m["name"]), {})) for m in found]

    def finished(self) -> dict[tuple[str, str], list[Finished]]:
        """Every model whose weights exist, also those that have ended, by tenant and the name it is served as. Two apps
        may use one name for different weights."""
        sql = "SELECT * FROM models WHERE ready IS NOT NULL ORDER BY began, name"
        out: dict[tuple[str, str], list[Finished]] = {}
        with self._store.transaction() as db:
            found = _rows(db, sql, [])
            reached = {t: self._reached(db, t) for t in {m["tenant"] for m in found}}
        for m in found:
            until = self._after(reached[m["tenant"]].get((m["app"], m["name"]), {}))["replace_by"]
            about = Finished(m["app"], m["name"], m["weights"], m["made_up"], m["ended"] is not None, until)
            out.setdefault((m["tenant"], m["serves_as"]), []).append(about)
        return out

    def who_learned_from(self, tenant: str, app: str, kind: str, code: str) -> list[str]:
        """The models that learned from this person, conversation, document or run, themselves or from the model they
        were built on, and still exist somewhere."""
        with self._store.transaction() as db:
            models = self._models(db, tenant)
            marks = {_mark(m["salt"], kind, code): who for who, m in models.items()}
            sql = "SELECT mark FROM learned_from WHERE tenant = ? AND mark IN (SELECT unnest(?::VARCHAR[]))"
            found = {marks[r[0]] for r in db.execute(sql, [tenant, list(marks)]).fetchall()}
        for who, m in models.items():  # the oldest first, so what a model was built on is known already
            if (m["parent_app"], m["parent"]) in found:
                found.add(who)
        return [n for a, n in reversed(models) if (a, n) in found and a == app and models[a, n]["files_gone"] is None]

    def deletions(self, tenant: str, most: int = 200) -> list[dict[str, Any]]:
        """What became of each deletion, the latest first: how many records went, which models it reached and what
        still has to happen. It names no code. `done` is when the last file of the last model was gone. However old, one
        that isn't done is there."""
        asked = f"""SELECT kind, code, max({ASKED.format(of="")}) AS at, sum(removed)::BIGINT AS removed FROM blocked
            WHERE tenant = ? AND kind NOT IN {FOLLOWS} GROUP BY kind, code
            QUALIFY row_number() OVER (ORDER BY max(no) DESC, code) <= ?
                OR concat(kind, ' ', code) IN (SELECT unnest(?::VARCHAR[]))
            ORDER BY max(no) DESC, code"""  # noqa: S608
        with self._store.transaction() as db:
            about, reached = self._models(db, tenant), self._reached(db, tenant)
            left = {who for m, by in reached.items() if about[m]["files_gone"] is None for who in by}
            rows = _rows(db, asked, [tenant, most, [" ".join(who) for who in left]])
        out = []
        for r in rows:
            who = (r["kind"], r["code"])
            models = [
                {k: about[m][k] for k in ("name", "app", "files", "ended", "files_gone")}
                | {"replace_by": at[who] + self._within_s}
                for m, at in reached.items()
                if who in at
            ]
            ends = [r["at"], *(m["files_gone"] for m in models)]
            done = None if None in ends else max(ends)
            out.append({"kind": r["kind"], "at": r["at"], "removed": r["removed"], "models": models, "done": done})
        return out

    # inside

    def _models(self, db: Any, tenant: str) -> dict[Id, dict[str, Any]]:
        """The oldest first."""
        found = _rows(db, "SELECT * FROM models WHERE tenant = ? ORDER BY began, ready, app, name DESC", [tenant])
        return {(m["app"], m["name"]): m for m in _parents_first(found)}

    def _reached(self, db: Any, tenant: str) -> dict[Id, dict[Who, float]]:
        """For each model the deletions that reached it or what it was built on, each with the first time it was asked
        for since."""
        out: dict[Id, dict[Who, float]] = {}

        def add(who: Id, what: Who, at: float) -> None:
            of = out.setdefault(who, {})
            of[what] = min(at, of.get(what, at))

        for app, name, kind, code, at in db.execute(REACHED, [tenant]).fetchall():
            add((app, name), (kind, code), at)
        for who, m in self._models(db, tenant).items():
            for what, at in out.get((m["parent_app"], m["parent"]), {}).items():
                add(who, what, at)
        return out

    def _shorten(self, db: Any, tenant: str) -> None:
        """The lists of models of which nothing is left, and nothing that was built on them."""
        models, reached = self._models(db, tenant), self._reached(db, tenant)
        needed = {who for who, m in models.items() if m["files_gone"] is None}
        for who, m in reversed(models.items()):
            if who in needed and m["parent"]:
                needed.add((m["parent_app"], m["parent"]))
        for (app, name), m in models.items():
            if (app, name) not in needed:
                stay = [_mark(m["salt"], *who) for who in reached.get((app, name), {})]
                sql = """DELETE FROM learned_from
                    WHERE tenant = ? AND app = ? AND model = ? AND mark NOT IN (SELECT unnest(?::VARCHAR[]))"""
                db.execute(sql, [tenant, app, name, stay])

    def _after(self, reached: Mapping[Who, float]) -> dict[str, Any]:
        return {"deletions": len(reached), "replace_by": min(reached.values()) + self._within_s if reached else None}

    def _one(self, db: Any, tenant: str, app: str, name: str) -> dict[str, Any]:
        sql = "SELECT * FROM models WHERE tenant = ? AND app = ? AND name = ?"
        if not (found := _rows(db, sql, [tenant, app, name])):
            raise NotNow(f"no model {name} was ever begun")
        return found[0]

    def _set(self, db: Any, who: tuple[str, str, str], **values: Any) -> None:
        sets = ", ".join(f"{column} = ?" for column in values)
        sql = f"UPDATE models SET {sets} WHERE tenant = ? AND app = ? AND name = ?"  # noqa: S608 - columns of ours
        db.execute(sql, [*values.values(), *who])

    def _parent(self, db: Any, p: Plan) -> dict[str, Any] | None:
        """The model of ours that this one is trained further from, or None when its base is somebody else's. One whose
        end was never told is ours too: its weights may be there all the same."""
        sql = """SELECT * FROM models WHERE tenant = ? AND ? IN (name, serves_as, weights)
            ORDER BY app <> ?, began DESC"""
        found = _rows(db, sql, [p.tenant, p.base, p.app])
        if not found:
            return None
        if not found[0]["ready"]:
            raise NotNow(f"the training of {p.base} has begun and nobody has said that it is ready")
        if found[0]["files_gone"]:  # and its list with them
            raise NotNow(f"the files of {p.base} are gone, so nobody could say any more whom a copy learned from")
        if self._reached(db, p.tenant).get((found[0]["app"], found[0]["name"])):
            raise NotNow(f"{p.base} learned from somebody who has deleted their records, so nothing is built on it")
        return found[0]

    def _make_room(self, db: Any, p: Plan) -> tuple[str, ...]:
        """Puts a start of the same name aside that came to nothing. Returns all of those whose files may be there."""
        sql = "SELECT * FROM models WHERE tenant = ? AND app = ? AND name = ?"
        if found := _rows(db, sql, [p.tenant, p.app, p.name]):
            if found[0]["ready"] or found[0]["ended"]:
                raise NotNow(f"there is a model {p.name} already, and another one needs another name")
            if found[0]["made_up"]:
                db.execute("DELETE FROM models WHERE tenant = ? AND app = ? AND name = ?", [p.tenant, p.app, p.name])
            else:
                n = 1
                while _rows(db, sql, [p.tenant, p.app, f"{p.name}.start{n}"]):
                    n += 1
                aside = f"{p.name}.start{n}"
                move = "UPDATE learned_from SET model = ? WHERE tenant = ? AND app = ? AND model = ?"
                db.execute(move, [aside, p.tenant, p.app, p.name])
                about = {"ended": self._store.now(), "why": f"{p.name} was begun again"}
                self._set(db, (p.tenant, p.app, p.name), name=aside, **about)
        sql = """SELECT name FROM models WHERE tenant = ? AND app = ? AND files_gone IS NULL
            AND why = ? ORDER BY began"""
        return tuple(r[0] for r in db.execute(sql, [p.tenant, p.app, f"{p.name} was begun again"]).fetchall())

    def _note(self, db: Any, p: Plan, parent: dict[str, Any] | None, about: tuple[Any, ...]) -> None:
        after = (db.execute("SELECT coalesce(max(no), 0) FROM blocked").fetchone() or (0,))[0]
        on = (parent["app"], parent["name"]) if parent else (None, None)
        row = [p.tenant, p.app, p.task, p.name, p.base, p.dataset, p.plan, p.files, *about, after, *on]
        db.execute(f"INSERT INTO models VALUES ({', '.join('?' * len(row))}{', NULL' * 6})", row)  # noqa: S608


def _parents_first(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """In the order they were begun, but what a model was built on before it, whatever the clock said."""
    by, out = {(m["app"], m["name"]): m for m in rows}, dict[Id, dict[str, Any]]()

    def add(who: Id) -> None:
        m = by.get(who)
        if m and who not in out:
            add((m["parent_app"], m["parent"]))
            out[who] = m

    for who in by:
        add(who)
    return list(out.values())


def _ticket(salt: str) -> str:
    return hashlib.sha256(f"ticket {salt}".encode()).hexdigest()[:32]


def _mark(salt: str, kind: str, code: str) -> str:
    """As `MARK` makes it in the database."""
    return hashlib.sha256(f"{salt} {kind} {code}".encode()).hexdigest()


def _rows(db: Any, sql: str, args: list[Any]) -> list[dict[str, Any]]:
    found = db.execute(sql, args)
    names = [d[0] for d in found.description]
    return [dict(zip(names, r, strict=True)) for r in found.fetchall()]
