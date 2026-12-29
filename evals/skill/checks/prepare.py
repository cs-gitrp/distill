"""Lays the exam out for the candidates: `python checks/prepare.py E:/chandan/.cache/exam` (a new or empty folder).

One folder for each app, the guide in `guide`, and in `python` a Python of their own with what the apps need. Both SDKs
are in there as packages. Everything is a copy, and nothing may show the way to this folder: neither a link nor a path.

`--check` at the end lays nothing out: it says which copies are not like their sources any more.
"""

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from importlib.metadata import distribution
from pathlib import Path

from packaging.requirements import Requirement
from world import APPS, NOT_COPIED, REPO, SDK_TS, packed_sdk

PYTHON_PACKAGES = ("fastapi", "uvicorn", "openai", "httpx", "pytest")
NODE_PACKAGES = ("openai", "typescript", "@types/node", "undici-types")  # the last one belongs to the types of Node
PLACES = [str(REPO), str(REPO.parent), "evals\\skill", "also_right", "breaks.json", "lines.json"]
OURS = {word.replace("\\", slash).lower() for word in PLACES for slash in ("\\", "\\\\", "/")}


Copies = Iterator[tuple[Path, Path]]  # where a file comes from, and where it goes


def tree(source: Path, to: Path) -> Copies:
    for here, folders, names in os.walk(source):
        skipped = NOT_COPIED(here, [*folders, *names])
        folders[:] = [f for f in folders if f not in skipped]
        yield from ((Path(here) / n, to / Path(here).relative_to(source) / n) for n in names if n not in skipped)


def app(name: str, to: Path) -> Copies:
    yield from tree(APPS / name, to)
    if (APPS / name / "package.json").exists():
        for package in NODE_PACKAGES:
            yield from tree(SDK_TS / "node_modules" / package, to / "node_modules" / package)
        yield from tree(packed_sdk(), to / "node_modules" / "distill-sdk")
        for start in ("tsc", "tsc.cmd", "tsc.ps1"):  # for `npm run types`; they find the package next to them
            yield SDK_TS / "node_modules" / ".bin" / start, to / "node_modules" / ".bin" / start


def python(there: Path) -> Copies:
    """What the Python that runs this has of these packages and of those that they need. No network."""
    left, seen = list(PYTHON_PACKAGES), set[str]()
    while left:
        name = re.sub(r"[-_.]+", "-", left.pop()).lower()
        if name in seen:
            continue
        seen.add(name)
        package = distribution(name)
        for need in map(Requirement, package.requires or []):
            if not need.marker or need.marker.evaluate({"extra": ""}):
                left.append(need.name)
        home = Path(str(package.locate_file(""))).resolve()
        for file in package.files or []:
            path = Path(str(package.locate_file(file))).resolve()
            if path.is_relative_to(home) and path.is_file() and "__pycache__" not in path.parts:  # no start scripts
                yield path, there / path.relative_to(home)
    yield from tree(REPO / "backend" / "sdk-py" / "src" / "distill_sdk", there / "distill_sdk")


def everything(names: list[str], to: Path) -> Copies:
    for name in names:
        yield from app(name, to / name)
    yield from tree(REPO / "skills" / "connect-distill", to / "guide")
    yield from python(to / "python" / "Lib" / "site-packages")


def changed(copies: list[tuple[Path, Path]]) -> list[str]:
    return [str(copy) for file, copy in copies if not copy.is_file() or copy.read_bytes() != file.read_bytes()]


def ways_out(folder: Path) -> list[str]:
    """Links, and files that name a place in this repository."""
    found = []
    for here, folders, names in os.walk(folder):
        paths = [Path(here) / n for n in [*folders, *names]]
        found += [f"{p} is a link" for p in paths if p.is_symlink() or p.is_junction()]
        for path in (Path(here) / n for n in names):
            text = path.read_bytes().lower()
            found += [f"{path} says {word}" for word in OURS if word.encode() in text]
    return found


def main(to: Path, only_check: bool) -> None:
    to = to.resolve()
    names = sorted(p.name for p in APPS.iterdir() if p.is_dir())
    copies = list(everything(names, to))
    if not only_check:
        if any((parent / ".git").exists() for parent in (to, *to.parents)):
            raise SystemExit(f"{to} is in a git repository")
        if to.exists() and any(to.iterdir()):
            raise SystemExit(f"{to} is not empty")
        base = Path(sys.base_exec_prefix) / "python.exe"
        subprocess.run([str(base), "-m", "venv", "--without-pip", str(to / "python")], check=True)  # noqa: S603
        (to / "tmp").mkdir()
        for file, copy in copies:
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, copy)
    if found := [f"{path} is not like its source" for path in changed(copies)] + ways_out(to):
        raise SystemExit("not ready:\n" + "\n".join(found))
    print(f"{to}: {', '.join(names)}, guide, python; {len(copies)} files like their sources")


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--check" in sys.argv)
