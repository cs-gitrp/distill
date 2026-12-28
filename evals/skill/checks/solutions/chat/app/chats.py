"""The chats: saved ones in a database, incognito ones in memory only."""

import json
import os
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

TABLE = """CREATE TABLE IF NOT EXISTS chats (
    id TEXT PRIMARY KEY, user TEXT NOT NULL, title TEXT NOT NULL, messages TEXT NOT NULL)"""
TO_FORGET = "CREATE TABLE IF NOT EXISTS to_forget (chat_id TEXT PRIMARY KEY)"  # deleted here, not yet at Distill


@dataclass
class Chat:
    user: str
    incognito: bool = False
    title: str = "New chat"
    messages: list[dict[str, str]] = field(default_factory=list)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))


_open_incognito: dict[str, Chat] = {}


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    folder = Path(os.environ.get("DATA_DIR", "data"))
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(folder / "chats.db", timeout=10)) as db, db:
        db.execute(TABLE)
        db.execute(TO_FORGET)
        yield db


def save(chat: Chat) -> None:
    if chat.incognito:
        _open_incognito[chat.id] = chat
        return
    with connect() as db:
        row = [chat.id, chat.user, chat.title, json.dumps(chat.messages)]
        db.execute("INSERT OR REPLACE INTO chats (id, user, title, messages) VALUES (?, ?, ?, ?)", row)


def find(chat_id: str) -> Chat | None:
    if chat_id in _open_incognito:
        return _open_incognito[chat_id]
    with connect() as db:
        row = db.execute("SELECT id, user, title, messages FROM chats WHERE id = ?", [chat_id]).fetchone()
    return Chat(id=row[0], user=row[1], title=row[2], messages=json.loads(row[3])) if row else None


def of_user(user: str) -> list[Chat]:
    with connect() as db:
        rows = db.execute("SELECT id, title FROM chats WHERE user = ? ORDER BY rowid DESC", [user]).fetchall()
    return [Chat(id=row[0], user=user, title=row[1]) for row in rows]


def delete(chat_id: str) -> bool:
    if _open_incognito.pop(chat_id, None):
        return True
    with connect() as db:
        there = db.execute("DELETE FROM chats WHERE id = ?", [chat_id]).rowcount > 0
        if there:
            db.execute("INSERT OR IGNORE INTO to_forget (chat_id) VALUES (?)", [chat_id])
        return there


def to_forget() -> list[str]:
    with connect() as db:
        return [row[0] for row in db.execute("SELECT chat_id FROM to_forget")]


def forgotten(chat_id: str) -> None:
    with connect() as db:
        db.execute("DELETE FROM to_forget WHERE chat_id = ?", [chat_id])
