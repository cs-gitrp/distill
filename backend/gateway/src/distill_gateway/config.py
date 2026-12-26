"""Who may use the gateway, and where their requests go."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from distill_core.events import Keep

UPSTREAMS = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "openrouter": "https://openrouter.ai/api/v1",
}


DAY_MINUTES = 24 * 60
# The rules for questions in other words were changed after they were scored, and the set they were scored on is used
# up. No setup may use them until they pass a set nobody has seen (ADR-0012; tools/tests/test_score_cache.py).
REWORDED_MAY_BE_USED = False


@dataclass(frozen=True, slots=True)
class Reuse:
    """How the answers of one task may be given a second time (distill_gateway.cache)."""

    seconds: float = 3600.0
    shared: bool = False  # the answers are the same for everybody, so one person may get what another was told
    reworded: bool = False  # the last message may be worded differently (distill_gateway.wording)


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
    reuse: Mapping[str, Reuse] = field(default_factory=dict)  # by task. One that isn't named is never cached

    @property
    def host(self) -> str | None:
        """Where its own model is. A name and nothing else: an address can hold a password."""
        return urlsplit(self.base_url).hostname


@dataclass(frozen=True, slots=True)
class Settings:
    apps: Mapping[str, App]  # sha256 of the Distill key -> app
    code_key: bytes = field(repr=False)
    connect_timeout_s: float = 5.0
    read_timeout_s: float = 120.0
    max_body_bytes: int = 20_000_000
    # of a request, and of its reply. A longer text keeps its counts only: scrubbing it takes too long, and no small
    # model learns from it
    max_captured_bytes: int = 100_000
    # of a streamed reply. Its wrapping takes 200 bytes and more for each word or two, so this is an answer of some
    # thousand words. Put together it may be no longer than any other text: the scrubber looks at that
    max_captured_stream_bytes: int = 2_000_000
    buffer_events: int = 2_000
    # what capture may hold in memory: records that wait to be written, and replies that are still coming in
    max_capture_memory: int = 400_000_000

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
    """`DISTILL_APPS` is a JSON list; keys and upstream keys are named by variable, never written in it.

    An app may name tasks whose answers can be given again, each with its own terms; `{}` stands for these:
    `"cache": {"faq": {"minutes": 60, "shared": false, "reworded": false}}`.
    """
    apps: dict[str, App] = {}
    for row in json.loads(env.get("DISTILL_APPS", "[]")):
        apps[key_digest(need(env, row["key_env"]))] = _app(row, env)
    return Settings(apps=apps, code_key=need(env, "DISTILL_CODE_KEY").encode())


def _app(row: Mapping[str, Any], env: Mapping[str, str]) -> App:
    upstream, keep = row["upstream"], Keep(row.get("keep", "metadata"))
    reuse = {task: _reuse(task, terms) for task, terms in row.get("cache", {}).items()}
    if reuse and keep is Keep.OFF:
        raise ValueError(f"{row['name']}: it says that nothing may be kept, so there is nothing to give again")
    return App(
        tenant=row["tenant"],
        name=row["name"],
        base_url=UPSTREAMS.get(upstream, upstream).rstrip("/"),
        upstream_key=need(env, row["upstream_key_env"]),
        keep=keep,
        explicit_content=bool(row.get("explicit_content", True)),
        reuse=reuse,
    )


def _reuse(task: str, terms: Any) -> Reuse:
    """A typing mistake here could show one person's answer to another, so nothing unclear is let through."""
    known = {"minutes": 60, "shared": False, "reworded": False}
    if not task or not isinstance(terms, dict) or terms.keys() - known.keys():
        raise ValueError(f"cache for {task!r}: only {', '.join(known)} can be set, for a task with a name")
    minutes, shared, reworded = (known | terms).values()
    if not isinstance(shared, bool) or not isinstance(reworded, bool):
        raise ValueError(f"cache for {task!r}: shared and reworded are true or false")
    if reworded and not REWORDED_MAY_BE_USED:
        raise ValueError(f"cache for {task!r}: reworded is closed until its rules pass a second set of questions")
    if isinstance(minutes, bool) or not isinstance(minutes, int | float) or not 0 < minutes <= DAY_MINUTES:
        raise ValueError(f"cache for {task!r}: minutes go up to {DAY_MINUTES}, a day")
    return Reuse(minutes * 60.0, shared, reworded)


def need(env: Mapping[str, str], name: str) -> str:
    value = env.get(name, "").strip()
    if not value:
        raise ValueError(f"{name} is not set")
    return value
