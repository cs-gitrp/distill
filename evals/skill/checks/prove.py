"""Proves the checks: `python checks/prove.py helpdesk` (or several names, or none for all).

For each app three things: the untouched app is turned down, the solution in `solutions/<name>/` passes every line, and
each way in `solutions/<name>/breaks.json` to break that solution turns the line red that it should.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from world import APPS, HERE, NOT_COPIED, TEMP


def run(name: str, folder: Path, quick: bool) -> dict:
    out = folder.parent / "result.json"
    out.unlink(missing_ok=True)
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(HERE), os.environ.get("PYTHONPATH", "")])}
    env |= {"EXAM_QUICK": "1"} if quick else {}
    ran = subprocess.run(  # noqa: S603
        [sys.executable, str(HERE / f"{name}.py"), str(folder), "--out", str(out)],
        env=env,
        capture_output=True,
        text=True,
    )
    if not out.exists():
        raise RuntimeError(f"the check of {name} broke: {ran.stderr[-1500:]}")
    return json.loads(out.read_text(encoding="utf-8"))


def prove(name: str, only: str | None) -> bool:
    solution = HERE / "solutions" / name
    breaks = json.loads((solution / "breaks.json").read_text(encoding="utf-8"))
    cases = [{"what": "untouched", "red": ["every_call_through"]}, {"what": "solution", "red": []}, *breaks]
    good = True
    TEMP.mkdir(parents=True, exist_ok=True)
    for case in cases:
        if only and only not in case["what"]:
            continue
        with tempfile.TemporaryDirectory(dir=TEMP, ignore_cleanup_errors=True) as temp:
            folder = Path(temp) / name
            shutil.copytree(APPS / name, folder, ignore=NOT_COPIED)
            if case["what"] != "untouched":
                skip = shutil.ignore_patterns("breaks.json", "__pycache__")
                shutil.copytree(solution, folder, dirs_exist_ok=True, ignore=skip)
            for path, old, new in case.get("change", []):
                text = (folder / path).read_text(encoding="utf-8")
                if old not in text:
                    raise RuntimeError(f"{name}, {case['what']}: {path} has no {old!r}")
                (folder / path).write_text(text.replace(old, new), encoding="utf-8")
            result = run(name, folder, quick="change" in case)  # the app's own tests are slow
        wrong = result["wrong"]["must"] + result["wrong"]["right"]
        ok = set(case["red"]) <= set(wrong) if case["red"] else not wrong
        good &= ok
        print(f"{'ok   ' if ok else 'WRONG'} {name}, {case['what']}: red are {', '.join(wrong) or 'none'}", flush=True)
        lines = result["must"] | result["right"]
        for line in dict.fromkeys([*wrong, *case["red"]]):
            print(f"        {line}: {lines[line]['evidence']}", flush=True)
    return good


if __name__ == "__main__":
    asked = [a for a in sys.argv[1:] if not a.startswith("--only=")]
    only = next((a.removeprefix("--only=") for a in sys.argv[1:] if a.startswith("--only=")), None)
    names = asked or sorted(p.name for p in (HERE / "solutions").iterdir() if p.is_dir())
    sys.exit(0 if all([prove(name, only) for name in names]) else 1)
