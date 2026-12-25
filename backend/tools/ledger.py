"""The experiment ledger, results/ledger.jsonl.

python tools/ledger.py verify                       the chain holds and continues the one on origin/main
python tools/ledger.py add <kind> <body.json|->     append an entry (kinds: preregister, result, decision, lesson)
python tools/ledger.py show
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from distill_evals.ledger import append, continues, problems, read

ROOT = Path(__file__).resolve().parents[2]
WHERE = "results/ledger.jsonl"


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
    if (text := published()) is not None:
        with tempfile.TemporaryDirectory() as folder:
            old = Path(folder) / "ledger.jsonl"
            old.write_text(text, encoding="utf-8")
            if not continues(read(old), now):
                found.append("entries published on main were changed or removed")
    return found


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if command == "add":
        body = sys.stdin.read() if sys.argv[3] == "-" else Path(sys.argv[3]).read_text(encoding="utf-8")
        print(append(ROOT / WHERE, sys.argv[2], json.loads(body)).line())
    elif command == "show":
        for e in read(ROOT / WHERE):
            print(e.seq, e.at, e.kind, json.dumps(e.body, ensure_ascii=False)[:300])
    else:
        bad = verify()
        print("\n".join(bad) or f"ledger: {len(read(ROOT / WHERE))} entries, the chain holds")
        sys.exit(bool(bad))
