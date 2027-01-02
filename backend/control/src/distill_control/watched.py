"""Whether a small model's answers are still as like the original's as they were before it went live (ADR-0011).

While a model is in shadow every request is answered twice, and both answers are compared. That costs nothing extra and
gives thousands of pairs on real requests, where an exam has a few hundred. They say how often an answer is as little
alike the original's as the strangest tenth of them. Once the model answers people, its second looks are counted the
same way, in blocks, over the newest 500 to 10,000. So one wrong answer in twenty shows, which no mean over 200 looks
can see.

What was wrong in shadow already would count as usual, so the pairs are held against the exam before a start. Only
numbers are kept here, no text.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import threading
from bisect import bisect_right
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from distill_core.alike import Usual

log = logging.getLogger(__name__)
LEAST, MOST = 1_000, 20_000  # copies that say what is usual: fewer leave it to the exam, of more the newest count
BLOCK = 50  # second looks that are judged together
WINDOWS = (10, 40, 100, 200)  # of the newest blocks, judged side by side
SLACK = 0.005  # so much oftener than before may strange answers come for good
KEPT_EVERY = {True: 1_000, False: 500}  # copies, or second looks, until the counts are written down again
Counts = Mapping[str, Sequence[Sequence[float]]]


@dataclass(frozen=True, slots=True)
class Strange:
    """The answers that were least alike: about a tenth, as near as the values allow."""

    edge: float  # an answer up to here is one of them
    share: float
    of: int

    @classmethod
    def among(cls, usual: Usual) -> Strange:
        n = len(usual.values)
        ends = [(v, bisect_right(usual.values, v)) for v in sorted(set(usual.values))]
        edge, k = min([(-1.0, 0), *ends[:-1]], key=lambda e: abs(e[1] / n - 0.1))
        return cls(edge, k / n, n)

    def chance(self, k: int, n: int) -> float:
        """That k of n answers or more are strange when nothing has changed. The copies were a sample too, so together
        they weigh as much as this many answers against a share that is known."""
        weigh = 1 / (1 / n + 1 / self.of)
        return at_least(math.floor(k / n * weigh), round(weigh), self.share + SLACK)


class Watched:
    def __init__(self, exam: Mapping[str, Usual]) -> None:
        self.exam = exam
        self.usual = exam  # what live answers are held against
        self._older: dict[str, Counter[float]] = {name: Counter() for name in exam}
        self._newer: dict[str, Counter[float]] = {name: Counter() for name in exam}
        self._strange: dict[str, Strange] = {}  # nothing while only the exam says what is usual
        self._blocks: deque[dict[str, int]] = deque(maxlen=max(WINDOWS))
        self._open = dict.fromkeys(exam, 0)
        self._n = 0  # looks in the open block

    @property
    def copies(self) -> int:
        return min((c.total() for c in self._pairs().values()), default=0)

    def copy(self, alike: Mapping[str, float]) -> None:
        """One request that both have answered in shadow."""
        for name, counts in self._newer.items():
            counts[alike[name]] += 1
        if min(c.total() for c in self._newer.values()) >= MOST // 2:
            self._older, self._newer = self._newer, {name: Counter() for name in self.exam}

    def against_the_exam(self, most: float) -> str | None:
        """Why the exam doesn't speak for the requests seen in shadow, if it doesn't."""
        if self.copies < LEAST:
            return None
        for name, counts in self._pairs().items():
            n = counts.total()
            mean = sum(self.exam[name].place(v) * k for v, k in counts.items()) / n
            if self.exam[name].lower(mean, n) > most:
                return (
                    f"on {n:,} real requests its answers were less like the original's in “{name}” than in its exam "
                    f"(they stand at {100 * mean:.0f} of 100, and 50 is usual): it needs an exam from newer requests"
                )
        return None

    def begin(self) -> None:
        """The model goes live: from here on the copies say what is usual, if there are enough."""
        if self.copies >= LEAST:
            self._hold({name: Usual(tuple(sorted(c.elements()))) for name, c in self._pairs().items()})

    def end(self) -> None:
        self._blocks.clear()
        self._open, self._n = dict.fromkeys(self.exam, 0), 0

    def look(self, alike: Mapping[str, float], chance: float) -> str | None:
        """Take in one second look. Why the model has to go, if it has to: `chance` is how unlikely that must be."""
        if not self._strange:
            return None
        for name, strange in self._strange.items():
            self._open[name] += alike[name] <= strange.edge
        self._n += 1
        if self._n < BLOCK:
            return None
        self._blocks.append(self._open)
        self._open, self._n = dict.fromkeys(self._strange, 0), 0
        for name, strange in self._strange.items():
            newest = [b[name] for b in reversed(self._blocks)]
            for window in WINDOWS:
                k, n = sum(newest[:window]), BLOCK * min(window, len(newest))
                if strange.chance(k, n) < chance:
                    return (
                        f"answers as unlike the original's in “{name}” as its strangest before it went live: "
                        f"{k} of the last {n:,}, and {strange.share:.1%} is usual"
                    )
        return None

    def dump(self) -> dict[str, Any]:
        """To go on from after a restart. A block that isn't full is left out."""
        if self._strange:
            usual = {name: u.counted() for name, u in self.usual.items()}
            return {"usual": usual, "blocks": list(self._blocks)}
        return {"copies": [{k: _counted(c) for k, c in part.items()} for part in (self._older, self._newer)]}

    def load(self, kept: Mapping[str, Any], live: bool) -> None:
        """Raises ValueError, KeyError or TypeError for anything that `dump` doesn't write, and then takes nothing."""
        if "usual" in kept:
            usual = {name: Usual.load(kept["usual"][name]) for name in self.exam}
            blocks = [{name: int(b[name]) for name in self.exam} for b in kept["blocks"]]
            if not all(0 <= k <= BLOCK for b in blocks for k in b.values()):
                raise ValueError("more strange answers than answers")
            self._hold(usual)
            self._blocks.extend(blocks)
        else:
            older, newer = ({name: _counter(part[name]) for name in self.exam} for part in kept["copies"])
            self._older, self._newer = older, newer
            if live:  # it had just been started
                self.begin()

    def _pairs(self) -> dict[str, Counter[float]]:
        return {name: self._older[name] + self._newer[name] for name in self.exam}

    def _hold(self, usual: Mapping[str, Usual]) -> None:
        self.usual = usual
        self._strange = {name: Strange.among(u) for name, u in usual.items()}


def _counted(c: Counter[float]) -> list[list[float]]:
    return [[v, n] for v, n in sorted(c.items())]


def _counter(counted: Sequence[Sequence[float]]) -> Counter[float]:
    return Counter(Usual.load(counted).values) if counted else Counter()


class Notes:
    """The counts of every rollout in one small file, written anew each time. Without a path they live as long as the
    server. Losing them costs only time: the exam says what is usual until there are others."""

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._kept: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()  # the list
        self._writing = threading.Lock()  # the file
        if path and path.exists():
            try:
                kept = json.loads(path.read_text(encoding="utf-8"))
                self._kept = {str(k): dict(v) for k, v in kept.items()}
            except (OSError, ValueError, TypeError, AttributeError) as e:
                log.error("the counts of the second looks can't be read (%s), so they begin anew", type(e).__name__)

    def of(self, name: str, whose: Mapping[str, Any]) -> dict[str, Any] | None:
        """`whose` says which model and which card: the counts of another one say nothing."""
        kept = self._kept.get(name)
        return kept if kept and all(kept.get(k) == v for k, v in whose.items()) else None

    def keep(self, name: str, kept: Mapping[str, Any], wait: bool = False) -> None:
        """Nobody waits for the disk, unless they say so: then an OSError is raised when it can't be written."""
        with self._lock:
            self._kept[name] = dict(kept)
        if not self._path:
            return
        if wait:
            self._write(self._path)
        elif not self._writing.locked():  # whoever is writing may miss this one, and the next one brings it
            threading.Thread(target=self._try, args=(self._path,), name="notes", daemon=True).start()

    def _try(self, path: Path) -> None:
        try:
            self._write(path)
        except OSError as e:
            log.error("the counts of the second looks could not be written (%s)", type(e).__name__)

    def _write(self, path: Path) -> None:
        with self._writing:
            with self._lock:
                text = json.dumps(self._kept).encode()
            new = path.with_name(path.name + ".new")
            try:
                with new.open("wb", buffering=0) as f:
                    if f.write(text) != len(text):
                        raise OSError("only a part could be written")
                    os.fsync(f.fileno())
                os.replace(new, path)
            except OSError:
                with contextlib.suppress(OSError):
                    new.unlink(missing_ok=True)
                raise


Keep = Callable[[dict[str, Any], bool], None]


def at_least(k: int, n: int, p: float) -> float:
    """Chance of k or more failures in n requests when each fails with chance p."""
    if k <= 0:
        return 1.0
    log_p, log_q = math.log(p), math.log1p(-p)
    below = sum(
        math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q)
        for i in range(k)
    )
    return max(0.0, 1.0 - below)
