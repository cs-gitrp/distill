"""Who may use the gateway, and where their requests go."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from distill_core.events import Keep

UPSTREAMS = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "openrouter": "https://openrouter.ai/api/v1",
}


@dataclass(frozen=True, slots=True)
class App:
    tenant: str
    name: str
    base_url: str
    upstream_key: str = field(repr=False)  # the customer's own key: memory only, never logged
    keep: Keep = Keep.METADATA
    # True for apps whose users were promised that deletions reach the training data: text is kept only when the
    # request says so and names the user, conversation and sources it came from.
    explicit_content: bool = True


@dataclass(frozen=True, slots=True)
class Settings:
    apps: Mapping[str, App]  # sha256 of the Distill key -> app
    code_key: bytes = field(repr=False)
    connect_timeout_s: float = 5.0
    read_timeout_s: float = 120.0
    max_body_bytes: int = 20_000_000
    # of a request, and of its reply. A longer text keeps its counts only: scrubbing it takes too long, and no small
    # model learns from it. 2,000 of them waiting stay under 400 MB.
    max_captured_bytes: int = 100_000
    buffer_events: int = 2_000

    def app_for(self, authorization: str | None) -> App | None:
        scheme, _, key = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not key:
            return None
        digest = key_digest(key.strip())
        found = None
        for known, app in self.apps.items():
            if hmac.compare_digest(known, digest):
                found = app
        return found


def key_digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def from_env(env: Mapping[str, str]) -> Settings:
    """`DISTILL_APPS` is a JSON list; keys and upstream keys are named by variable, never written in it."""
    apps: dict[str, App] = {}
    for row in json.loads(env.get("DISTILL_APPS", "[]")):
        apps[key_digest(need(env, row["key_env"]))] = _app(row, env)
    return Settings(apps=apps, code_key=need(env, "DISTILL_CODE_KEY").encode())


def _app(row: Mapping[str, Any], env: Mapping[str, str]) -> App:
    upstream = row["upstream"]
    return App(
        tenant=row["tenant"],
        name=row["name"],
        base_url=UPSTREAMS.get(upstream, upstream).rstrip("/"),
        upstream_key=need(env, row["upstream_key_env"]),
        keep=Keep(row.get("keep", "metadata")),
        explicit_content=bool(row.get("explicit_content", True)),
    )


def need(env: Mapping[str, str], name: str) -> str:
    value = env.get(name, "").strip()
    if not value:
        raise ValueError(f"{name} is not set")
    return value
