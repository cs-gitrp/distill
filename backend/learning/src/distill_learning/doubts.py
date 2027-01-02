"""What the scrubber isn't sure of (ADR-0035)."""

from __future__ import annotations

from dataclasses import dataclass

TAG = {"name": "PERSON", "address": "ADDRESS", "birth_date": "BIRTH_DATE", "number": "NUMBER"}


@dataclass(frozen=True, slots=True, order=True)
class Doubt:
    start: int
    end: int
    kind: str  # name, address, birth_date, number or language
    hidden: bool  # hidden, and maybe nobody's. Otherwise it can be read, and is maybe somebody's


Doubts = dict[tuple[str, str | None], list[Doubt]]  # by text and the field it stands in, as what was found
