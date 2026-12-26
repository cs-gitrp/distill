"""distill-mcp: a chat client starts it and talks over stdin and stdout.
distill-mcp http: it listens on http://127.0.0.1:8765/mcp, and every request brings its own keys.

DISTILL_URL           the Distill server
DISTILL_READING_KEY   stdio only: the reading key of the app, for the board and the runs
DISTILL_APP_KEY       stdio only: the app's own key, for its small models and to roll back
DISTILL_MCP_HOSTS     http only: the names it is reached by from outside, with commas between them
"""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import sys
from collections.abc import Mapping, Sequence

import uvicorn

from distill_mcp.api import Distill, address
from distill_mcp.server import Keys, build, http_app, keys_in


def main(asked: Sequence[str] | None = None, env: Mapping[str, str] = os.environ) -> None:
    parser = argparse.ArgumentParser("distill-mcp", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("way", nargs="?", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="http: the address to listen on")
    parser.add_argument("--port", type=int, default=8765, help="http: the port to listen on")
    args = parser.parse_args(asked)
    try:
        distill = Distill(address(env.get("DISTILL_URL", "")))
        keys = keys_from(env) if args.way == "stdio" else None
        hosts = hosts_from(env) if args.way == "http" else []
    except ValueError as e:
        sys.exit(f"distill-mcp: {e}")
    with contextlib.suppress(KeyboardInterrupt):
        if keys:
            build(distill, keys).run("stdio")
        else:
            print(f"distill-mcp: starting at http://{args.host}:{args.port}/mcp", file=sys.stderr)
            uvicorn.run(http_app(distill, hosts), host=args.host, port=args.port, log_level="warning")


def hosts_from(env: Mapping[str, str]) -> list[str]:
    hosts = [h.strip() for h in env.get("DISTILL_MCP_HOSTS", "").split(",") if h.strip()]
    if not all(re.fullmatch(r"[\w.-]+(:\d+)?", h) for h in hosts):  # it would be waited for, and never come
        raise ValueError("DISTILL_MCP_HOSTS wants names such as mcp.example.com, without https:// and without a path")
    return hosts


def keys_from(env: Mapping[str, str]) -> Keys:
    given = {name: env.get(name, "").strip() for name in ("DISTILL_READING_KEY", "DISTILL_APP_KEY")}
    keys = Keys(*given.values())
    if not keys:
        raise ValueError("set DISTILL_READING_KEY, DISTILL_APP_KEY, or both")
    sound = keys_in({"authorization": f"Bearer {keys.reading}", "x-distill-app-key": keys.app})
    for name, key, kept in zip(given, given.values(), (sound.reading, sound.app), strict=True):
        if key != kept:
            raise ValueError(f"{name} holds characters no key has")
    return keys


if __name__ == "__main__":
    main()
