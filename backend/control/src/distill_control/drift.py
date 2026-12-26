"""Looks a few times a day whether a slice's calls still look like the ones its model learnt from, and acts on it (K1,
K2). What counts as drift is in `distill_evals.drift`.

- `hard`, something the model has never seen: the slice goes back to the original model at once, by the same rollback as
  any other breach.
- `soft`, the calls look different: a request for a new ladder run is written to the experiment ledger, once for each
  check and model, and again after 4 weeks in which nobody did anything about it. Whoever plans the next run finds it
  there. Nothing is trained or let in by it. After a `hard` one it is written too, as the slice needs a new model then.
- Nobody can tell for a week: people hear of it once. A watch that sees nothing must not look like one that finds
  nothing.

It runs beside the server, never in a request's way: reading takes the store for moments only, and all reading of text
and all counting happen in a helper process that is gone afterwards.

What leaves this module (ledger, alerts, logs) holds counts and the app's own names, never what somebody wrote.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from distill_core import clock
from distill_core.store import DAY, TraceStore
from distill_evals.drift import WINDOWS, Finding, Report, look
from distill_evals.drift_calls import Call, Cut, read, told
from distill_evals.drift_learnt import Learnt
from distill_evals.ledger import Entry, Refused, append
from distill_evals.ledger import read as entries_of

from distill_control.apart import Apart, Jobs
from distill_control.rollout import LIVE, Stage
from distill_control.routing import Routes
from distill_control.slices import Slice

log = logging.getLogger(__name__)
FIRST_LOOK_S = 600.0
LOOK_EVERY_S = 6 * 3600.0
BLIND_S = 7 * DAY
ASK_AGAIN_S = 28 * DAY
COUNTING_S = 900.0  # 10,000 long texts take a minute, on a free server maybe some more
BATCH = 100  # texts read at a time, so that nobody waits for the store
Tell = Callable[[str, str], object]  # the slice, and what to say of it


class Drift:
    def __init__(
        self,
        slices: Sequence[Slice],
        routes: Routes,
        store: TraceStore,
        ledger: Path | None = None,
        tell: Tell | None = None,
        helper: Callable[[], Apart] | None = None,
    ) -> None:
        self._slices = [s for s in slices if s.learnt]
        self._routes, self._store, self._ledger, self._tell = routes, store, ledger, tell
        self._helper = helper or (lambda: Apart(jobs, limit_s=COUNTING_S))
        self._asked: dict[tuple[str, str, str], float] = {}  # when a run was asked for: slice, model, check
        self._owed: list[dict[str, Any]] = []  # requests that aren't in the ledger yet
        self._blind: dict[str, float] = {}  # since when nobody can tell
        self._said_blind: set[str] = set()
        self.last: dict[str, Report] = {}

    def round(self, now: Callable[[], float] = clock.now) -> None:
        self._write()
        for s in self._slices:
            if (stage := self._stage(s)) is Stage.ROLLED_BACK:
                self.last.pop(s.name, None)
                continue
            try:
                at = now()
                report = self.measure(s, at)
                if report:
                    self.last[s.name] = report
                    self._act(s, report, at)
                self._sees(s, report, stage, at)
            except Exception as e:  # the message could quote a text; the other slices are looked at all the same
                log.error("%s: could not look for drift (%s)", s.name, type(e).__name__)
                self._sees(s, None, stage, now())

    def _stage(self, s: Slice) -> Stage:
        return next(Stage(r["stage"]) for r in self._routes.look(s.tenant, s.app) if r["task"] == s.task)

    def measure(self, s: Slice, at: float) -> Report | None:
        assert s.learnt is not None  # noqa: S101 - only such slices are kept
        since, until = s.learnt
        cut = Cut(s.opening, s.ending, s.student.model)
        spans = {"learnt": (since, until), "recent": (max(until, at - max(WINDOWS) * DAY), at)}
        helper = self._helper()
        try:
            sent, parts, readable = {}, {}, {}
            for side, span in spans.items():
                rows, calls, with_text = self._store.asked(s.tenant, s.app, s.task, *span)
                sent[side] = sum(self._send(helper, side, cut, s, rows[i : i + BATCH]) for i in _steps(len(rows)))
                parts[side] = len(rows) / with_text if with_text else 1.0
                readable[side] = with_text / calls if calls else None
            before, now = readable["learnt"], readable["recent"]
            # when most calls lost their text, the ones that still have one don't speak for the others
            kept_text = before != 0.0 and (now is None or now > (before or 0.0) / 2)
            outcomes = {k: self._store.outcomes_between(s.tenant, s.app, s.task, *v) for k, v in spans.items()}
            whole = since >= at - self._store.kept_for_days * DAY
            found: Report | None = helper.do("compare", sent, parts, outcomes, until, at, whole, kept_text)
            return found
        finally:
            helper.close()

    def _send(self, helper: Apart, side: str, cut: Cut, s: Slice, rows: Sequence[Mapping[str, Any]]) -> int:
        texts = self._store.requests_of(s.tenant, [r["id"] for r in rows])
        batch = [{**r, "request": texts[r["id"]]} for r in rows if r["id"] in texts]  # some may be deleted by now
        helper.do("take", side, cut, batch)
        return len(batch)

    # acting

    def _act(self, s: Slice, report: Report, at: float) -> None:
        back = report.verdict == "hard" and self._routes.roll_back(s.key, at, f"its calls have changed. {report.says}")
        if report.verdict not in ("soft", "hard"):
            return
        asked = self._in_the_ledger(s)
        asked |= {c: t for (name, model, c), t in self._asked.items() if (name, model) == (s.name, s.student.model)}
        new = [f for f in report.drifted if at - asked.get(f.check, -math.inf) >= ASK_AGAIN_S]
        if not new:
            return
        self._asked |= {(s.name, s.student.model, f.check): at for f in new}
        log.warning("%s: %s drift (%s)", s.name, report.verdict, ", ".join(f.check for f in new))
        self._owed.append(_wanted(s, report, new))
        self._write()
        if self._tell and not back:  # a rollback tells people itself
            self._tell(s.name, f"{s.name}: its calls have changed. {report.says} It is time for a new ladder run.")

    def _in_the_ledger(self, s: Slice) -> dict[str, float]:
        """Checks a new run was asked for, maybe before this server started, and when. The last time counts."""
        mine = [e.body for e in self._entries() if _about(e.body, s)]
        return {c: float(b.get("looked_at") or 0) for b in mine for c in b.get("checks") or ()}

    def _entries(self) -> list[Entry]:
        try:
            return entries_of(self._ledger) if self._ledger else []
        except (Refused, OSError, UnicodeDecodeError) as e:
            log.error("the ledger can't be read (%s)", type(e).__name__)
            return []

    def _write(self) -> None:
        """What couldn't be written is tried again at the next look."""
        while self._ledger and self._owed:
            try:
                append(self._ledger, "decision", self._owed[0])
            except (Refused, OSError, UnicodeDecodeError) as e:
                log.error("a request for a ladder run could not be written to the ledger (%s)", type(e).__name__)
                return
            self._owed.pop(0)

    def _sees(self, s: Slice, report: Report | None, stage: Stage, at: float) -> None:
        if (report and report.verdict != "can't tell") or stage not in LIVE:
            self._blind.pop(s.name, None)
            return
        since = self._blind.setdefault(s.name, at)
        if at - since < BLIND_S or s.name in self._said_blind:
            return
        self._said_blind.add(s.name)
        why = " ".join(dict.fromkeys(f.says for f in report.findings if _blind(f))) if report else "Looking failed."
        text = f"{s.name}: for a week nobody could tell whether its calls have changed. {why}"
        log.error("%s", text)
        if self._tell:
            self._tell(s.name, f"{text} The small model goes on answering.")

    def keep_going(self, every_s: float | None = None) -> threading.Thread:
        def loop() -> None:
            pause = threading.Event()
            pause.wait(FIRST_LOOK_S if every_s is None else every_s)  # a server that keeps restarting has other worries
            while True:
                try:
                    self.round()
                except Exception as e:  # the next look comes anyway
                    log.error("drift: a round failed (%s)", type(e).__name__)
                pause.wait(LOOK_EVERY_S if every_s is None else every_s)

        thread = threading.Thread(target=loop, name="drift", daemon=True)
        thread.start()
        return thread


def _steps(n: int) -> range:
    return range(0, n, BATCH)


def _blind(f: Finding) -> bool:
    return f.answer == "can't tell" and f.check != "outcomes"


def _about(body: Mapping[str, Any], s: Slice) -> bool:
    mine = ("drift", f"{s.tenant}/{s.task}", s.app, s.student.model)
    return (body.get("trigger"), body.get("slice"), body.get("app"), body.get("model")) == mine


def _wanted(s: Slice, report: Report, new: Sequence[Finding]) -> dict[str, Any]:
    keep = ("check", "before", "now", "by", "chance", "calls", "people", "days", "never_seen")
    return {
        "decision": f"A new ladder run is wanted for {s.tenant}/{s.task}",
        "why": " ".join(f.says for f in new),
        "trigger": "drift",
        "verdict": report.verdict,
        "slice": f"{s.tenant}/{s.task}",
        "app": s.app,
        "model": s.student.model,
        "card": s.card,
        "checks": [f.check for f in new],
        "learnt_from": list(s.learnt or ()),
        "looked_at": report.at,
        "found": [{k: v for k, v in asdict(f).items() if k in keep} for f in new],
    }


def jobs() -> Jobs:
    """What the helper process does, for one slice."""
    calls: dict[str, list[Call]] = {"learnt": [], "recent": []}
    taken = {"learnt": 0, "recent": 0}

    def take(side: str, cut: Cut, rows: Sequence[Mapping[str, Any]]) -> None:
        calls[side] += [c for r in rows if (c := read(r, cut))]
        taken[side] += len(rows)

    def compare(
        sent: Mapping[str, int],
        parts: Mapping[str, float],
        outcomes: Mapping[str, Sequence[Mapping[str, Any]]],
        until: float,
        at: float,
        whole: bool,
        kept_text: bool,
    ) -> Report:
        if taken != sent:  # a helper that died on the way began again with nothing
            raise RuntimeError("a part of the calls is missing")
        learnt = Learnt(calls["learnt"], until, told(outcomes["learnt"]), whole, parts["learnt"])
        return look(learnt, calls["recent"], at, told(outcomes["recent"]), None, kept_text, parts["recent"])

    return {"take": take, "compare": compare}
