"""The experiment ledger, results/ledger.jsonl, and the copy of it that the web app shows.

python tools/ledger.py verify                             the chain holds and continues the one on origin/main
python tools/ledger.py add <kind> <body.json|->           append an entry (preregister, result, decision, lesson)
python tools/ledger.py approve <card.json> <who> <why>    a person's yes to one evidence card
python tools/ledger.py rolled-back <card.json> <why>      the model of that card no longer answers anybody
python tools/ledger.py show

The web app calls a card approved while the last decision that names its hash is `approved`, not `rolled_back`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from distill_evals.card import NotReady, approvable, digest
from distill_evals.ledger import Entry, append, continues, problems, read, text, unfinished

ROOT = Path(__file__).resolve().parents[2]
WHERE, SHOWN = "results/ledger.jsonl", "frontend/web/data/ledger.json"


def published() -> str | None:
    """The ledger on main, or None when main has none yet."""

    def git(*args: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=False)

    if git("rev-parse", "--verify", "origin/main").returncode:
        raise SystemExit("there is no origin/main to compare the ledger with: git fetch origin main")
    r = git("show", f"origin/main:{WHERE}")
    return r.stdout.decode("utf-8") if r.returncode == 0 else None


def verify() -> list[str]:
    now = read(ROOT / WHERE)
    found = problems(now)
    if unfinished(ROOT / WHERE):
        found.append("the last line lacks its end")
    if (text := published()) is not None:
        with tempfile.TemporaryDirectory() as folder:
            old = Path(folder) / "ledger.jsonl"
            old.write_text(text, encoding="utf-8")
            if not continues(read(old), now):
                found.append("entries published on main were changed or removed")
    if (ROOT / SHOWN).read_text(encoding="utf-8") != copy(now):
        found.append("the web app shows another ledger")
    return found


def copy(entries: list[Entry]) -> str:
    """Each entry as the exact text its hash was made from, so the browser can check the chain itself."""
    return json.dumps([{"text": text(e), "hash": e.hash} for e in entries], ensure_ascii=False, indent=1) + "\n"


def record(kind: str, body: dict[str, Any], root: Path = ROOT) -> Entry:
    entry = append(root / WHERE, kind, body)
    (root / SHOWN).write_text(copy(read(root / WHERE)), encoding="utf-8", newline="\n")
    return entry


def approval(card: dict[str, Any], who: str, why: str, book: list[Entry]) -> dict[str, Any]:
    """What a yes says. Only for an untouched card that passed, whose result is in the ledger."""
    if not any(e.kind == "result" and e.body.get("card") == card["hash"] for e in book):
        raise NotReady("the ledger has no result with this card")
    if any(e.body.get("rolled_back") == card["hash"] for e in book):
        raise NotReady("its model was taken back once, and the server never lets that card in again")
    said = f"{card['serves']['model']} may start answering {card['slice']}, one step at a time"
    return {"decision": said, "why": why, "approved": approvable(card), "by": who}


def end(card: dict[str, Any], why: str, book: list[Entry]) -> dict[str, Any]:
    if card["hash"] != digest(card) or not any(e.body.get("approved") == card["hash"] for e in book):
        raise NotReady("nobody approved this card")
    return {"decision": f"{card['serves']['model']} no longer answers anybody", "why": why, "rolled_back": card["hash"]}


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if command == "add":
        body = sys.stdin.read() if sys.argv[3] == "-" else Path(sys.argv[3]).read_text(encoding="utf-8")
        print(record(sys.argv[2], json.loads(body)).line())
    elif command in ("approve", "rolled-back"):
        card, book = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")), read(ROOT / WHERE)
        said = approval(card, sys.argv[3], sys.argv[4], book) if command == "approve" else end(card, sys.argv[3], book)
        print(record("decision", said).line())
    elif command == "show":
        for e in read(ROOT / WHERE):
            print(e.seq, e.at, e.kind, json.dumps(e.body, ensure_ascii=False)[:300])
    else:
        bad = verify()
        print("\n".join(bad) or f"ledger: {len(read(ROOT / WHERE))} entries, the chain holds")
        sys.exit(bool(bad))
