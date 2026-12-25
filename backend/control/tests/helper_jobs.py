"""What the scrubber's own process does in the tests. It has to import this by name, so it is no part of a test file."""

import os
import time

from distill_learning.scrub import Scrubber
from distill_learning.stitch import Stitcher


def recorder(key):
    """The real one, with a name finder that finds nothing."""
    return {"scrub": Scrubber(lambda text: [], key), "run_for": Stitcher(key).run_for}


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
