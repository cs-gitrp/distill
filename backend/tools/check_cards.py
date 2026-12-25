"""Fail if a published evidence card no longer fits the ledger or the files its numbers came from."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from distill_evals.card import wrong
from distill_evals.ledger import read

ROOT = Path(__file__).resolve().parents[2]


def bad_cards(root: Path) -> list[str]:
    ledger = read(root / "results" / "ledger.jsonl")
    files = sorted((root / "results" / "cards").glob("*.json"))
    cards = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in files}
    shown = json.loads((root / "frontend" / "web" / "data" / "proof.json").read_text(encoding="utf-8"))["cards"]
    out = [f"{name}: {why}" for name, c in cards.items() for why in wrong(c, ledger, root)]
    out += [
        f"the web app shows a card that isn't in results/cards: {c['hash']}" for c in shown if c not in cards.values()
    ]
    return out + [f"{name}: the web app doesn't show it" for name, c in cards.items() if c not in shown]


if __name__ == "__main__":
    found = bad_cards(ROOT)
    print("\n".join(found) or "cards: all fit the ledger and their files")
    sys.exit(bool(found))
