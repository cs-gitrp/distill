"""A Distill server on this machine, to try an app on. Run it with the Python of Distill's own `backend` folder:

    uv run --no-sync python local_server.py https://api.openai.com/v1 OPENAI_API_KEY

The first is the provider's address, the second the NAME of the variable with its key. It prints the settings for the
app, and DISTILL_READING_KEY, which is for `check.py --runs` and never for the app.
It keeps counts, no text, in a folder that is gone when it stops. Only this machine can reach it.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import tempfile
from pathlib import Path

import uvicorn
from distill_control.server import from_environment
from fastapi import FastAPI


def made(provider: str, provider_key: str, folder: Path, port: int) -> tuple[FastAPI, dict[str, str]]:
    """The server, and what an app and check.py need to know of it."""
    keys = {name: secrets.token_urlsafe(24) for name in ("APP_KEY", "READING_KEY", "DISTILL_CODE_KEY")}
    who = {"tenant": "local", "name": "app", "key_env": "APP_KEY", "keep": "content"}
    env = keys | {
        "PROVIDER_KEY": provider_key,
        "DISTILL_APPS": json.dumps([who | {"upstream": provider, "upstream_key_env": "PROVIDER_KEY"}]),
        "DISTILL_READERS": json.dumps([{"tenant": "local", "app": "app", "key_env": "READING_KEY"}]),
        "DISTILL_DB": str(folder / "distill.duckdb"),
    }
    here = {"DISTILL_URL": f"http://127.0.0.1:{port}", "DISTILL_API_KEY": keys["APP_KEY"]}
    return from_environment(env), here | {"DISTILL_READING_KEY": keys["READING_KEY"]}


def main() -> None:
    asked = argparse.ArgumentParser(description="Starts Distill on this machine, for a try.")
    asked.add_argument("provider", help="its address, such as https://api.openai.com/v1")
    asked.add_argument("key_name", help="the environment variable that holds the provider's key")
    asked.add_argument("--port", type=int, default=8700)
    said = asked.parse_args()
    if not (key := os.environ.get(said.key_name, "").strip()):
        asked.error(f"the environment variable {said.key_name} is not set")
    with tempfile.TemporaryDirectory(prefix="distill-", ignore_cleanup_errors=True) as folder:
        api, settings = made(said.provider, key, Path(folder), said.port)
        print(*(f"{name}={value}" for name, value in settings.items()), sep="\n", flush=True)
        uvicorn.run(api, host="127.0.0.1", port=said.port, access_log=False, log_level="warning")


if __name__ == "__main__":
    main()
