"""The world has to be the one the suite means to test. On 29 Dec 2026 it had no second app: up.sh named a provider each
time, and make_world.py took that to mean "one app". So the real script runs here, with stand-ins for the programs that
would make a cluster."""

import json
import os
import subprocess
import sys
from pathlib import Path

from distill_gateway.config import from_env

HERE = Path(__file__).parent
STAND_IN = """#!/bin/sh
[ "$(basename "$0")" = uv ] || exit 0
while [ "$1" != python ]; do shift; done
shift
exec "$PY" "$@"
"""


def let_in(tmp_path, *more):
    """Who the server would let in with each key of the world that up.sh makes."""
    for name in ("sudo", "kind", "helm", "kubectl", "uv"):
        (tmp_path / name).write_text(STAND_IN, newline="\n")
        (tmp_path / name).chmod(0o755)
    env = os.environ | {"PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", "PY": sys.executable}
    world = tmp_path / "world"
    subprocess.run(["bash", "up.sh", "distill:text", str(world), *more], check=True, env=env, cwd=HERE)
    keys = json.loads((world / "keys.json").read_text())
    rows = [
        {k: r[k] for k in ("tenant", "name", "upstream", "keep")}
        | {"key_env": r["key"]["key"], "upstream_key_env": r["upstreamKey"]["key"]}
        for r in json.loads((world / "values.json").read_text())["apps"]
    ]
    settings = from_env(keys | {"DISTILL_APPS": json.dumps(rows), "DISTILL_CODE_KEY": keys["code"]})
    return {name: settings.app_for(f"Bearer {keys[name]}") for name in ("web", "other")}


def test_the_suite_gets_both_apps(tmp_path):
    assert all(let_in(tmp_path).values())


def test_the_load_test_has_one_app_because_it_says_so(tmp_path):
    found = let_in(tmp_path, "--provider", str(HERE.parent / "load/provider.py"), "--apps", "web", "--keep", "off")
    assert found["web"].keep == "off" and found["other"] is None
