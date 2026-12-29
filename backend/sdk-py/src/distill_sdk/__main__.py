"""Brings the calls an app has already made to Distill.

    python -m distill_sdk langfuse export.json --out calls.jsonl
    python -m distill_sdk import calls.jsonl --base-url https://distill.example.com

Bring only calls that did not go through Distill. The others are here already, and a small model must not learn from its
own answers.

The app's key is read from DISTILL_API_KEY. It is no argument, because those can be seen by other programs and stay in
the history of the terminal.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

from distill_sdk.importing import Stopped, send_file
from distill_sdk.langfuse import NoExport, Report, turned


def main(args: Sequence[str] | None = None) -> int:
    about = (__doc__ or "").split("\n", 1)
    parser = argparse.ArgumentParser(
        "python -m distill_sdk", description=about[0], epilog=about[1], formatter_class=argparse.RawTextHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    bring = commands.add_parser("import", help="send a file with one finished call on each line")
    bring.add_argument("file", type=Path)
    bring.add_argument("--base-url", required=True, help="where Distill runs")
    turn = commands.add_parser("langfuse", help="turn a Langfuse export into such a file, on this machine")
    turn.add_argument("export", type=Path, nargs="+", help="JSON or JSONL; with an older export, its traces file too")
    turn.add_argument("--out", type=Path, help="write here (in Windows PowerShell, > would write another encoding)")
    asked = parser.parse_args(args)
    try:
        return _import(asked.file, asked.base_url) if asked.command == "import" else _langfuse(asked.export, asked.out)
    except OSError as e:
        return _sorry(f"{e.strerror}: {e.filename}")
    except NoExport:
        return _sorry("This is not an export in JSON or JSONL, in UTF-8: nothing in it can be read.")


def _import(file: Path, base_url: str) -> int:
    key = os.environ.get("DISTILL_API_KEY", "").strip()
    if not key:
        return _sorry("Put the app's Distill key into the environment variable DISTILL_API_KEY first.")
    try:
        tally = send_file(file, base_url, key, _tell)
    except (Stopped, KeyboardInterrupt) as e:
        return _sorry(f"{e or 'Stopped.'}\nRun the same command again to go on: nothing is taken in twice.")
    print(tally)
    return 0


def _langfuse(exports: Sequence[Path], out: Path | None) -> int:
    report = Report()
    if out and out.exists() and any(out.samefile(e) for e in exports if e.exists()):
        return _sorry("The export would be written over. Give --out another name.")
    with _written(out) if out else contextlib.nullcontext(sys.stdout.buffer) as to:
        for line in turned(exports, report):
            to.write(json.dumps(line).encode() + b"\n")  # plain ASCII, so that no terminal can change a letter
        to.flush()
    _tell(str(report))
    return 0


@contextlib.contextmanager
def _written(out: Path) -> Iterator[BinaryIO]:
    """Beside the file at first, and in its place only when all went well: whatever fails, what was there stays."""
    out = out.resolve()  # a link stays one
    if out.exists() and not out.is_file():  # such as a pipe
        with out.open("wb") as f:
            yield f
        return
    beside = out.with_name(f"{out.name}.{uuid4().hex[:8]}.part")
    try:
        with beside.open("xb") as f:
            yield f
        beside.replace(out)
    finally:
        beside.unlink(missing_ok=True)


def _tell(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def _sorry(text: str) -> int:
    _tell(text)
    return 1


if __name__ == "__main__":
    sys.exit(main())
