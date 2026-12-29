"""What the gateway hands to capture after a request is over."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, get_args

# what a task can touch that nobody can put right afterwards: somebody's health, their money, something that is gone for
# good, who gets in where
Kind = Literal["health", "money", "loss", "access"]
KINDS: tuple[Kind, ...] = get_args(Kind)


class Keep(StrEnum):
    """How much of a request may be stored."""

    OFF = "off"  # nothing at all
    METADATA = "metadata"  # counts, timings and codes, never text
    CONTENT = "content"  # text too, after scrubbing


# What a deletion names besides users, conversations, documents and runs: all that an app has sent since a moment. Its
# code is the app
EVERYTHING = "everything"


@dataclass(frozen=True, slots=True)
class Links:
    """Codes a deletion can find a record by."""

    user: str | None = None
    conversation: str | None = None
    sources: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CaptureEvent:
    request_id: str
    tenant: str
    app: str
    at: float  # unix time the request arrived
    endpoint: str
    model: str | None
    route: str
    status: int
    streamed: bool
    completed: bool  # False when the client left or the upstream broke off
    total_ms: float | None  # None for an imported call that didn't say
    upstream_ms: float | None  # until the upstream's headers arrived; None when nobody was asked (route `cache`)
    overhead_ms: float  # Distill's own work before the request was sent on
    first_byte_ms: float | None
    keep: Keep
    run_id: str | None = None
    task: str | None = None
    links: Links = field(default_factory=Links)
    request_body: bytes | None = None  # raw, in memory only; present only when keep is CONTENT
    response_body: bytes | None = None
    usage_tail: bytes = b""  # end of the reply, where token counts are; parsed for numbers only
    shadow_of: str | None = None  # a student's try at that request, or a second look at its answer; nobody saw it
    host: str | None = None  # where the app's own model is, whoever answered; None when the app only told us later
    first_word_ms: float | None = None  # when a streamed reply began to say something, after any thinking

    def __post_init__(self) -> None:
        # JSON can hold half a character ("\ud800"), which no store can write down
        for name in ("model", "task", "run_id"):
            if (text := getattr(self, name)) and not text.isascii():
                object.__setattr__(self, name, text.encode("utf-8", "replace").decode())
