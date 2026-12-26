"""What the scrubber's own process does in the tests. It has to import this by name, so it is no part of a test file."""

import os
import re
import time

from distill_control.ingest import Stitchers
from distill_learning.scrub import Scrubber


def recorder(key, people="(?!)", each_s=0.0):
    """The real one, with a name finder that only knows `people` and is as busy with each text as a model would be."""

    def names(text):
        end = time.perf_counter() + each_s
        while time.perf_counter() < end:
            pass
        return [m.span() for m in re.finditer(people, text)]

    return {"scrub": Scrubber(names, key), "run_for": Stitchers(key).run_for}


def jobs():
    """Runs in the helper."""
    count = iter(range(100))

    def scrub(run, request, reply):
        match request:
            case b"die":
                os._exit(1)
            case b"hang":
                time.sleep(60)
            case b"fail":
                raise ValueError("Asha Kulkarni")
            case b"compute":
                end = time.perf_counter() + 1
                while time.perf_counter() < end:
                    pass
        return run, next(count)

    return {"scrub": scrub, "run_for": lambda e: f"run of {e}"}


def nothing():
    raise ModuleNotFoundError("No module named 'gliner'")
