"""The experiment ledger (L9): what was going to be tested, written before; what came out, written after.

One JSON line per entry in `results/ledger.jsonl`. Each entry carries the hash of the one before it, so changing,
removing or reordering an old one breaks every hash after it. A result must name the entry that announced it, and an
announced experiment gets one result: a second try is a new entry with its own reason.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

KINDS = ("preregister", "result", "decision", "lesson", "denied")
NEEDED = {
    "preregister": ("experiment", "hypothesis", "data", "eval", "bar", "decision_rule"),
    "result": ("of", "outcome", "metrics", "evidence"),
    "decision": ("decision", "why"),
    "lesson": ("lesson",),
    "denied": ("action", "why"),
}
OUTCOMES = ("passed", "missed", "undecided", "stopped")
START = "0" * 64


class Refused(ValueError):
    """The entry would break a rule of the ledger, so it was not written."""


@dataclass(frozen=True, slots=True)
class Entry:
    seq: int
    at: str  # UTC
    kind: str
    body: dict[str, Any]
    prev: str
    hash: str

    @classmethod
    def after(cls, last: Entry | None, kind: str, body: dict[str, Any], at: str) -> Entry:
        seq, prev = (last.seq + 1, last.hash) if last else (1, START)
        body = json.loads(json.dumps(body))  # as it will be read back: a file knows no tuples
        return cls(seq, at, kind, body, prev, digest(seq, at, kind, body, prev))

    def line(self) -> str:
        row = {"seq": self.seq, "at": self.at, "kind": self.kind, "body": self.body, "prev": self.prev}
        return json.dumps(row | {"hash": self.hash}, ensure_ascii=False)


def text(e: Entry) -> str:
    """Exactly what an entry's hash is made from."""
    return _text(e.seq, e.at, e.kind, e.body, e.prev)


def digest(seq: int, at: str, kind: str, body: dict[str, Any], prev: str) -> str:
    return hashlib.sha256(_text(seq, at, kind, body, prev).encode()).hexdigest()


def _text(seq: int, at: str, kind: str, body: dict[str, Any], prev: str) -> str:
    return json.dumps([seq, at, kind, body, prev], sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def read(path: Path) -> list[Entry]:
    if not path.exists():
        return []
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if not line:
            continue
        try:
            entry = Entry(**json.loads(line))
        except (ValueError, TypeError) as e:
            raise Refused(f"line {n} of the ledger is not an entry") from e
        if entry.line() != line.rstrip("\r"):  # a key written twice shows people one thing and the hash another
            raise Refused(f"line {n} of the ledger does not read back as it is written")
        out.append(entry)
    return out


def problems(entries: list[Entry]) -> list[str]:
    """Everything wrong with the chain or the order of things. Empty means it holds."""
    out = []
    prev, at = START, ""
    announced: dict[int, bool] = {}
    for n, e in enumerate(entries, start=1):
        here = f"entry {n}"
        if e.seq != n:
            out.append(f"{here}: numbered {e.seq}")
        if e.prev != prev:
            out.append(f"{here}: does not follow the entry before it")
        if e.hash != digest(e.seq, e.at, e.kind, e.body, e.prev):
            out.append(f"{here}: was changed after it was written")
        if e.at < at:
            out.append(f"{here}: is older than the entry before it")
        out += [f"{here}: {why}" for why in _content(e, announced)]
        if e.kind == "preregister":
            announced[e.seq] = False
        elif e.kind == "result" and e.body.get("of") in announced:
            announced[e.body["of"]] = True
        prev, at = e.hash, e.at
    return out


def _content(e: Entry, announced: dict[int, bool]) -> list[str]:
    if e.kind not in KINDS:
        return [f"unknown kind {e.kind!r}"]
    if missing := [k for k in NEEDED[e.kind] if e.body.get(k) in (None, "", [], {})]:
        return [f"{e.kind} without {', '.join(missing)}"]
    if e.kind == "result":
        if e.body["outcome"] not in OUTCOMES:
            return [f"unknown outcome {e.body['outcome']!r}"]
        if e.body["of"] not in announced:
            return [f"a result of entry {e.body['of']}, which announced nothing"]
        if announced[e.body["of"]]:
            return [f"a second result of entry {e.body['of']}"]
    return []


def append(path: Path, kind: str, body: dict[str, Any], now: datetime | None = None) -> Entry:
    entries = read(path)
    if found := problems(entries):
        raise Refused(f"the ledger is already broken: {found[0]}")
    at = (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ")
    entry = Entry.after(entries[-1] if entries else None, kind, body, at)
    if found := problems([*entries, entry]):
        raise Refused(found[0])
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(entry.line() + "\n")
    return entry


def continues(old: list[Entry], new: list[Entry]) -> bool:
    """Nothing published was taken out or rewritten: a whole new chain can be valid on its own."""
    return new[: len(old)] == old
