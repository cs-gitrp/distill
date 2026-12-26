"""May a model be trained on what this one answered? (L10)

`config/teachers.json` holds what the terms say, with the date they were read. Where a model ran counts as much as which
one it is: the same open weights at a provider fall under that provider's terms too. A recorded call knows the name the
app asked for and the address it was sent to. Whoever builds a training set says the rest once for the whole recording
(`Teachers`), and an address we know overrules what they say.

- **Nothing is allowed by default.** A model that isn't in the table is refused, like one whose terms say no.
- **A customer can sign for a `no` or an `ask`** (`Signed`): a file for one teacher, with the legal basis. It never
  stands in for reading the terms, so for a teacher that isn't in the table it does nothing.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, fields
from datetime import date
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

POLICIES = ("yes", "no", "ask")
GOOGLE = ("gemini-api-free", "gemini-api-paid", "google-cloud")
ADDRESSES: dict[str, tuple[str, ...]] = {  # the providers behind an address. Those under it count too
    "api.anthropic.com": ("anthropic",),
    "api.deepseek.com": ("deepseek",),
    "api.groq.com": ("groq",),
    "api.mistral.ai": ("mistral",),
    "googleapis.com": GOOGLE,
    "openai.azure.com": ("openai",),
    "api.openai.com": ("openai",),
    "openrouter.ai": ("openrouter",),
}
PACKED = re.compile(r"-gguf$|([-.](i?q\d\w*|mxfp4|b?f(16|32)))?\.gguf$")  # the same weights, packed for llama.cpp


class Refused(ValueError):
    """No training set may be made from these answers."""


@dataclass(frozen=True, slots=True)
class Terms:
    """One row of the table."""

    provider: str  # where the model ran; "self-hosted" when we ran it
    models: tuple[str, ...]
    licence: str
    policy: str
    says: str
    quote: str
    source: str
    seen: str

    def cover(self, provider: str, model: str) -> bool:
        return provider == self.provider and any(fnmatchcase(plain(model), m) for m in self.models)


@dataclass(frozen=True, slots=True)
class Signed:
    """A customer's word that it may use one teacher all the same. The name is typed, not a cryptographic signature."""

    tenant: str
    provider: str
    model: str  # in full: no pattern
    legal_basis: str
    signed_by: str
    signed_at: str  # a date

    @classmethod
    def load(cls, path: Path) -> Signed:
        body = json.loads(path.read_text(encoding="utf-8"))
        wanted = {f.name for f in fields(cls)}
        if not isinstance(body, dict) or not wanted <= {k for k, v in body.items() if isinstance(v, str) and v.strip()}:
            raise Refused(f"{path.name} is not complete. It has to say: {', '.join(f.name for f in fields(cls))}")
        if more := body.keys() - wanted:  # it could be a limit, and nobody would keep to it
            raise Refused(f"{path.name} says more than this program can read: {', '.join(sorted(more))}")
        try:
            date.fromisoformat(body["signed_at"])
        except ValueError:
            raise Refused(f"{path.name}: signed_at is not a date like 2026-12-26") from None
        return cls(**body)


@dataclass(frozen=True, slots=True)
class Teachers:
    """Who answered the calls of one recording."""

    terms: tuple[Terms, ...]
    tenant: str
    provider: str
    really: Mapping[str, str] = field(default_factory=dict)  # a name the app asks for -> the model behind it
    signed: tuple[Signed, ...] = ()

    def check(self, rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Takes the `model` and `host` of every call; a row that stands for several calls has lists of them. Returns
        each teacher with the terms it is used under, or raises `Refused`."""
        calls: Counter[str] = Counter()
        hosts: Counter[str] = Counter()
        rows = list(rows)
        for r in rows:
            named = {m or "a model without a name" for m in each(r.get("model"))}
            calls.update({self.really.get(m, m) for m in named})
            hosts.update({h for h in each(r.get("host")) if h})
        used = []
        refused = [
            f"{n} of {len(rows)} calls went to {host}, and that isn't {self.provider}. Take one app at a time"
            for host, n in sorted(hosts.items())
            if self.provider not in providers_at(host, self.provider)
        ]
        for model, n in sorted(calls.items()):
            try:
                used.append(self._allowed(model) | {"calls": n})
            except Refused as e:
                refused.append(f"{model} ({self.provider}) answered {n} of {len(rows)} calls, and {e}")
        if refused:
            raise Refused("no training set is made from this recording. " + " | ".join(refused))
        return used

    def _allowed(self, model: str) -> dict[str, Any]:
        found = [t for t in self.terms if t.cover(self.provider, model)]
        if len(found) != 1:
            times = "twice" if found else "not"
            raise Refused(f"it is {times} in the table of teachers. Read its terms and give it one row")
        (t,) = found
        used = {k: v for k, v in asdict(t).items() if k != "models"} | {"model": model}
        if t.policy == "yes":
            return used
        for s in self.signed:
            if (s.tenant, s.provider, plain(s.model)) == (self.tenant, self.provider, plain(model)):
                return used | {"signed": asdict(s)}
        raise Refused(
            f"our policy for it is `{t.policy}`: {t.says} ({t.source}, read {t.seen}). "
            f"{self.tenant} has not signed for it ({len(self.signed)} signed files given)"
        )


def load(path: Path) -> tuple[Terms, ...]:
    rows = json.loads(path.read_text(encoding="utf-8"))["teachers"]
    table = tuple(Terms(**row | {"models": tuple(row["models"])}) for row in rows)
    if odd := {t.policy for t in table} - set(POLICIES):
        raise ValueError(f"{path.name}: no such policy: {', '.join(sorted(odd))}")
    return table


def providers_at(host: str, said: str) -> tuple[str, ...]:
    """Who can be behind this address: nobody but its owner when we know it, else whoever is said to be."""
    known = [who for address, who in ADDRESSES.items() if f".{host}".endswith(f".{address}")]
    return known[0] if known else (said,)


def each(value: Any) -> Iterable[Any]:
    return value if isinstance(value, list | tuple) else (value,)


def plain(model: str) -> str:
    """The model's own name: `Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf` and `qwen/qwen3-0.6b` are one."""
    return PACKED.sub("", model.rpartition("/")[2].casefold())
