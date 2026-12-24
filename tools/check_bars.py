"""Fail if a pre-registered bar file differs from the version first committed, or was deleted."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

BARS = "evals/bars"


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True).stdout


def moved_bars(root: Path) -> list[str]:
    """Paths of bar files that no longer match their first commit."""
    log = _git(
        root, "log", "--reverse", "--no-renames", "--diff-filter=A", "--format=%x00%H", "--name-only", "--", BARS
    )
    first: dict[str, str] = {}
    for block in log.decode().split("\0")[1:]:
        commit, *paths = block.split()
        for path in paths:
            first.setdefault(path, commit)
    problems = []
    for path, commit in first.items():
        now = root / path
        original = _git(root, "show", f"{commit}:{path}")
        if not now.exists():
            problems.append(f"{path}: deleted")
        elif now.read_bytes().replace(b"\r\n", b"\n") != original.replace(b"\r\n", b"\n"):
            problems.append(f"{path}: changed since {commit[:8]}")
    return problems


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    if _git(root, "rev-parse", "--is-shallow-repository").strip() == b"true":
        sys.exit("check_bars needs the full history (fetch-depth: 0)")
    found = moved_bars(root)
    print("\n".join(found) or "bars: unchanged since they were registered")
    sys.exit(bool(found))
