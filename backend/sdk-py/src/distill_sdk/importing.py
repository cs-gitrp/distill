"""Sends the calls an app has already made to Distill, a few at a time.

The file has one finished call on each line. It is sent oldest first, whatever its order, because the calls of one run
find each other by what came before. Every line has an id and the server takes none in twice, so after any trouble the
answer is to run the same command again.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

LINES = 50  # what the server answers in one go, even when removing the personal details takes it a while
BYTES = 4_000_000
AGAIN = {408, 425, 429, 500, 502, 503, 504}
PATIENCE_S = 600.0  # of waiting without a step forward
LONGEST_PAUSE_S = 30.0
ANSWER_S = 240.0  # one long call can keep the server busy for minutes
UTF16 = (b"\xff\xfe", b"\xfe\xff")


class Stopped(Exception):
    """Why it didn't get to the end, in words for the person who ran it."""


class TooLarge(Exception):
    """Something on the way takes less at a time."""


@dataclass(slots=True)
class Tally:
    lines: int = 0
    already_here: int = 0
    without_text: int = 0
    refused: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))  # why -> which lines

    @property
    def kept(self) -> int:
        return self.lines - self.already_here - sum(map(len, self.refused.values()))

    def __str__(self) -> str:
        out = [f"{self.lines:,} lines", f"  {self.kept:,} taken in now"]
        if self.without_text:
            out.append(f"    {self.without_text:,} of them as counts only, without their text")
        if self.already_here:
            out.append(f"  {self.already_here:,} were there already")
        for why, lines in sorted(self.refused.items(), key=lambda x: -len(x[1])):
            some = ", ".join(map(str, sorted(lines)[:5])) + (", ..." if len(lines) > 5 else "")
            out.append(f"  {len(lines):,} not taken: {why} (line {some})")
        return "\n".join(out)


@dataclass(frozen=True, slots=True)
class Place:
    at: float
    line: int
    start: int
    size: int


def send_file(
    path: Path,
    base_url: str,
    api_key: str,
    said: Callable[[str], None],
    http: httpx.Client | None = None,
    pause: Callable[[float], None] = time.sleep,
) -> Tally:
    """Raises `Stopped` when it can't go on. What was sent until then is safe."""
    if not (api_key.isascii() and api_key.isprintable()):  # httpx would raise, and quote it
        raise Stopped("The app's key has a sign that no key has, such as a curly quote or a line break. Copy it again.")
    try:
        url = httpx.URL(f"{base_url.rstrip('/').removesuffix('/v1')}/v1/ingest/jsonl")
    except (httpx.InvalidURL, UnicodeError) as e:
        raise Stopped("That is no address. One looks like https://distill.example.com") from e
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/x-ndjson"}
    tally = Tally()
    places = sorted(_fit(_places(path), tally), key=lambda p: (p.at, p.line))
    total = tally.lines + len(places)
    with http or httpx.Client(timeout=httpx.Timeout(ANSWER_S, connect=10.0)) as client, path.open("rb") as f:
        known = False  # whether this server ever answered
        for whole in _batches(places):
            parts = [whole]
            while parts:
                batch = parts.pop(0)
                body = b"\n".join(_read(f, p) for p in batch)

                def post(body: bytes = body) -> httpx.Response:
                    return client.post(url, content=body, headers=headers)

                try:
                    _count(tally, batch, *_until_done(post, pause, said, known))
                except TooLarge:
                    if half := len(batch) // 2:
                        parts[:0] = [batch[:half], batch[half:]]
                    else:
                        _refuse(tally, batch[0], "longer than a server on the way takes")
                known = True
                said(f"{tally.lines:,} of {total:,} lines")
    return tally


def _places(path: Path) -> Iterator[Place]:
    """Where each line is and when its call was made, so that a file of any size fits in memory."""
    start = 0
    with path.open("rb") as f:
        for n, line in enumerate(f, 1):
            if n == 1 and line.startswith(UTF16):
                raise Stopped("This file is UTF-16, which is what > writes in Windows PowerShell. Save it as UTF-8.")
            if line.strip():
                yield Place(_when(line), n, start, len(line))
            start += len(line)


def _when(line: bytes) -> float:
    """0 for a line that can't be read: the server will say what is wrong with it. NaN comes out as it is, and must not
    get among the others: nothing is before or after it, so they would no longer be in order."""
    try:
        at = json.loads(line.decode("utf-8-sig"))["at"]
        return float(at) if isinstance(at, int | float) else datetime.fromisoformat(at).timestamp()
    except (ValueError, TypeError, KeyError, RecursionError, OverflowError, OSError):
        return 0.0


def _refuse(tally: Tally, p: Place, why: str) -> None:
    tally.lines += 1
    tally.refused[f"{why}, so it was not sent"].append(p.line)


def _fit(places: Iterable[Place], tally: Tally) -> Iterator[Place]:
    for p in places:
        if p.size > BYTES:
            _refuse(tally, p, f"longer than {BYTES:,} bytes")
        elif not math.isfinite(p.at):
            _refuse(tally, p, "`at` is not a time")
        else:
            yield p


def _batches(places: list[Place]) -> Iterator[list[Place]]:
    batch: list[Place] = []
    for p in places:
        if batch and (len(batch) == LINES or sum(b.size for b in batch) + p.size > BYTES):
            yield batch
            batch = []
        batch.append(p)
    if batch:
        yield batch


def _read(f: Any, p: Place) -> bytes:
    f.seek(p.start)
    line: bytes = f.read(p.size)
    return line.strip()


def _until_done(
    post: Callable[[], httpx.Response], pause: Callable[[float], None], said: Callable[[str], None], known: bool
) -> tuple[dict[str, Any], ...]:
    """Every answer to one batch, the last of which says that all of it was dealt with. `known` is whether this server
    has answered before: an address where nobody is at home is not worth waiting for."""
    answers: list[dict[str, Any]] = []
    left: float = float("inf")
    waited, wait, why = 0.0, 1.0, ""
    while True:
        try:
            r = post()
        except (httpx.RequestError, UnicodeError) as e:  # the second: a name that no server can have
            what = "its answer can't be read" if isinstance(e, httpx.DecodingError) else "the server can't be reached"
            why = f"{what} ({type(e).__name__})"
            if not known:
                raise Stopped(f"It stopped at the first lines, {why}") from e
        else:
            known, answer = True, _object(r)
            if r.status_code == 200 and "kept" in answer:
                return (*answers, answer)
            if r.status_code == 413:
                raise TooLarge
            why = f"it answered {r.status_code}: {_message(answer)}"
            if r.status_code not in AGAIN:
                raise Stopped(f"Distill did not take the lines, {why}")
            if "not_yet" in answer:
                answers.append(answer)
                if answer["not_yet"] < left:  # it is getting there
                    left, waited, wait = answer["not_yet"], 0.0, 1.0
                    continue
        if waited >= PATIENCE_S:
            raise Stopped(f"It has not moved for a long time, {why}")
        said(f"waiting {wait:.0f} s, {why}")
        pause(wait)
        waited, wait = waited + wait, min(wait * 2, LONGEST_PAUSE_S)


def _object(r: httpx.Response) -> dict[str, Any]:
    try:
        answer = r.json()
    except ValueError:
        return {}
    return answer if isinstance(answer, dict) else {}


def _message(answer: dict[str, Any]) -> str:
    error = answer.get("error")
    return (
        str(error.get("message"))
        if isinstance(error, dict)
        else "nothing that Distill would say. Is the address right?"
    )


def _count(tally: Tally, batch: list[Place], *answers: dict[str, Any]) -> None:
    """The first answer knows which lines were there before, the last one which were refused."""
    tally.lines += len(batch)
    tally.already_here += answers[0]["already_here"]
    tally.without_text += sum(a["without_text"] for a in answers)
    for r in answers[-1]["refused"]:
        tally.refused[r["why"]].append(batch[r["line"] - 1].line)
