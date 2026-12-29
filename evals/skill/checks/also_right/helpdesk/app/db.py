"""The database: customers, their tickets, and what was asked and answered."""

import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

TABLES = """
CREATE TABLE IF NOT EXISTS customers (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tickets (id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS answers (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ticket_id INTEGER NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL,
    articles TEXT NOT NULL, thumbs INTEGER);
CREATE TABLE IF NOT EXISTS runs (answer_id INTEGER PRIMARY KEY, run TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS to_forget (customer_id INTEGER PRIMARY KEY);
INSERT OR IGNORE INTO sqlite_sequence (name, seq) SELECT 'customers', 41000
    WHERE NOT EXISTS (SELECT 1 FROM sqlite_sequence WHERE name = 'customers');
INSERT OR IGNORE INTO sqlite_sequence (name, seq) SELECT 'tickets', 73000
    WHERE NOT EXISTS (SELECT 1 FROM sqlite_sequence WHERE name = 'tickets');
"""
_ready: set[Path] = set()


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    """One connection for one piece of work, which is saved at the end unless something went wrong."""
    folder = Path(os.environ.get("DATA_DIR", "data"))
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(folder / "helpdesk.db", timeout=10)) as db:
        db.row_factory = sqlite3.Row
        if folder not in _ready:
            db.executescript(TABLES)
            _ready.add(folder)
        with db:
            yield db


def add_customer(name: str) -> int:
    with connect() as db:
        return db.execute("INSERT INTO customers (name) VALUES (?)", [name]).lastrowid


def has_customer(customer_id: int) -> bool:
    with connect() as db:
        return db.execute("SELECT 1 FROM customers WHERE id = ?", [customer_id]).fetchone() is not None


def delete_customer(customer_id: int) -> bool:
    with connect() as db:
        db.execute(
            "DELETE FROM answers WHERE ticket_id IN (SELECT id FROM tickets WHERE customer_id = ?)", [customer_id]
        )
        db.execute("DELETE FROM tickets WHERE customer_id = ?", [customer_id])
        there = db.execute("DELETE FROM customers WHERE id = ?", [customer_id]).rowcount > 0
        if there:
            db.execute("INSERT INTO to_forget (customer_id) VALUES (?)", [customer_id])
        return there


def to_forget() -> list[int]:
    with connect() as db:
        return [row["customer_id"] for row in db.execute("SELECT customer_id FROM to_forget")]


def forgotten(customer_id: int) -> None:
    with connect() as db:
        db.execute("DELETE FROM to_forget WHERE customer_id = ?", [customer_id])


def note_run(answer_id: int, run: str) -> None:
    with connect() as db:
        db.execute("INSERT INTO runs (answer_id, run) VALUES (?, ?)", [answer_id, run])


def run_of(answer_id: int) -> str | None:
    with connect() as db:
        row = db.execute("SELECT run FROM runs WHERE answer_id = ?", [answer_id]).fetchone()
        return row["run"] if row else None


def add_ticket(customer_id: int) -> int:
    with connect() as db:
        return db.execute("INSERT INTO tickets (customer_id) VALUES (?)", [customer_id]).lastrowid


def ticket(ticket_id: int) -> sqlite3.Row | None:
    with connect() as db:
        return db.execute("SELECT * FROM tickets WHERE id = ?", [ticket_id]).fetchone()


def add_answer(ticket_id: int, question: str, answer: str, articles: list[str]) -> int:
    with connect() as db:
        row = "INSERT INTO answers (ticket_id, question, answer, articles) VALUES (?, ?, ?, ?)"
        return db.execute(row, [ticket_id, question, answer, ",".join(articles)]).lastrowid


def answers(ticket_id: int) -> list[sqlite3.Row]:
    with connect() as db:
        return db.execute("SELECT * FROM answers WHERE ticket_id = ? ORDER BY id", [ticket_id]).fetchall()


def set_thumbs(answer_id: int, up: bool) -> bool:
    with connect() as db:
        return db.execute("UPDATE answers SET thumbs = ? WHERE id = ?", [up, answer_id]).rowcount > 0
