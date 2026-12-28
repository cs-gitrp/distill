"""How the SDK says that something went wrong: to the logger "distill_sdk", and never by raising."""

import contextlib
import logging

log = logging.getLogger("distill_sdk")


def warn(what: str) -> None:
    with contextlib.suppress(Exception):  # a handler of the app's own may raise, and no warning is worth a request
        log.warning("distill: %s", what)
