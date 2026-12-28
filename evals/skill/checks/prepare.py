"""Lays an app out for a candidate: `python checks/prepare.py orders <new folder>`. A Node app gets its packages too,
the TypeScript SDK among them. The Python ones come from the environment, with `backend/sdk-py/src` on PYTHONPATH."""

import shutil
import sys
from pathlib import Path

from world import APPS, NOT_COPIED, link_packages

name, to = sys.argv[1], Path(sys.argv[2])
shutil.copytree(APPS / name, to, ignore=NOT_COPIED)
if (to / "package.json").exists():
    link_packages(to)
print(to)
