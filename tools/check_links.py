"""Fail if a relative link in a Markdown file points at nothing."""

from __future__ import annotations

import re
import sys
from pathlib import Path

LINK = re.compile(r"\]\((?!https?://|mailto:|#)([^)\s#]+)[^)]*\)")
SKIP = {".venv", "node_modules", ".git", ".kaggle-out"}


def broken_links(root: Path) -> list[str]:
    out = []
    for md in sorted(root.rglob("*.md")):
        if SKIP.intersection(md.relative_to(root).parts):
            continue
        for target in LINK.findall(md.read_text(encoding="utf-8")):
            if not (md.parent / target).exists():
                out.append(f"{md.relative_to(root).as_posix()}: {target}")
    return out


if __name__ == "__main__":
    found = broken_links(Path(__file__).resolve().parent.parent)
    print("\n".join(found) or "links: all resolve")
    sys.exit(bool(found))
