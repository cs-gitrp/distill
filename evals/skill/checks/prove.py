"""Proves the checks: `python checks/prove.py helpdesk` (or several names, or none for all).

For each app: the untouched app is turned down, the solution in `solutions/<name>/` passes every line, and so does
the one in `also_right/<name>/`, which does it another way. Each way in `solutions/<name>/breaks.json` to break the
first one turns the line red that it should. And the lines of the check are those in `lines.json`.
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
    cases = [
        {"what": "untouched", "red": ["every_call_through"]},
        {"what": "solution", "red": []},
        {"what": "another solution", "red": []},
        *breaks,
    ]
    agreed = json.loads((HERE.parent / "lines.json").read_text(encoding="utf-8"))["apps"][name]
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
                right = HERE / "also_right" / name if case["what"] == "another solution" else solution
                shutil.copytree(right, folder, dirs_exist_ok=True, ignore=skip)
            for path, old, new in case.get("change", []):
                text = (folder / path).read_text(encoding="utf-8")
                if old not in text:
                    raise RuntimeError(f"{name}, {case['what']}: {path} has no {old!r}")
                (folder / path).write_text(text.replace(old, new), encoding="utf-8")
            result = run(name, folder, quick="change" in case)  # the app's own tests are slow
        lines = result["must"] | result["right"]
        if agreed != {"lines": list(lines), "privacy": [n for n, line in lines.items() if line["privacy"]]}:
            raise RuntimeError(f"{name}: these are not the lines in lines.json")
        wrong = result["wrong"]["must"] + result["wrong"]["right"]
        ok = set(case["red"]) <= set(wrong) if case["red"] else not wrong
        good &= ok
        print(f"{'ok   ' if ok else 'WRONG'} {name}, {case['what']}: red are {', '.join(wrong) or 'none'}", flush=True)
        for line in dict.fromkeys([*wrong, *case["red"]]):
            print(f"        {line}: {lines[line]['evidence']}", flush=True)
    return good


if __name__ == "__main__":
    asked = [a for a in sys.argv[1:] if not a.startswith("--only=")]
    only = next((a.removeprefix("--only=") for a in sys.argv[1:] if a.startswith("--only=")), None)
    names = asked or sorted(p.name for p in (HERE / "solutions").iterdir() if p.is_dir())
    sys.exit(0 if all([prove(name, only) for name in names]) else 1)
