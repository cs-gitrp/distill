"""The loop. The planner proposes; everything that decides anything is here or in the task's own code."""

from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from meridian_harness.actions import (
    CRUMB,
    ID,
    MOST_RESULT,
    Action,
    Cost,
    Done,
    Entry,
    Failed,
    Outcome,
    Pending,
    Spec,
    allow,
    countable,
    digest,
    sound,
)
from meridian_harness.journal import Hold, Journal
from meridian_harness.state import State, Step, Stop, _asks, after, dump, fold, view

log = logging.getLogger(__name__)
ASK_WORLD = 6  # times to ask whether a step happened, over about half an hour, before a person has to
ASK_WORK = 30  # times to ask how work is going that nobody can see, over about a day, before a person has to
QUICK_S = 60.0  # the task's own code (`done`, `check`, `most`, rules) only looks at what it is given
WATCH_S = 10.0
LOOK_S = 1.0  # never sooner, or a job that says "look again in 0 seconds" fills the disk
THINK_S = 600.0
FINISH, GIVE_UP = "finish", "give_up"  # what a planner may say besides the task's own actions


@dataclass(frozen=True, slots=True)
class Proposal:
    """What a planner answered: `{"action": name, "args": {...}}`, or anything else a model might say."""

    said: object
    cost: Cost | None = None


Planner = Callable[[dict[str, Any]], Proposal]


class Changed(RuntimeError):
    """The task was changed after this run began. It ends under the rules it began with, or not at all."""


class Harness:
    def __init__(
        self,
        spec: Spec,
        journal: Journal,
        planner: Planner,
        planner_most: Cost,  # the most one answer of the planner can cost; {} says that it is free
        watch: Callable[[str, Entry], None] | None = None,
    ) -> None:
        self.spec, self.journal, self._planner = spec, journal, planner
        self._watch = watch
        self._begun: dict[str, tuple[threading.Thread, list[Any]]] = {}  # tries this process started, by key
        most = countable(planner_most)
        if most is None:
            raise ValueError("nobody could count with what the planner costs at most")
        self._most = most
        if loose := set(self._most) - set(spec.budgets):
            raise ValueError(f"the planner costs {', '.join(sorted(loose))}, which has no limit")

    # ── from outside: a person, or the program a person uses. Never the planner. ──

    def begin(self, run: str, inputs: BaseModel) -> bool:
        """False when this run exists already; it is not started twice. Its name goes into the names of its jobs."""
        if not re.fullmatch(ID, run):
            raise ValueError(f"a run can't be called {run!r}: letters, digits and .:/@_- only")
        body: dict[str, Any] = {"spec": self.spec.fingerprint, "name": self.spec.name, "version": self.spec.version}
        given = dump(self.spec.inputs.model_validate(inputs.model_dump()))
        if self.spec.only is not None and given != dict(self.spec.only):
            raise ValueError(f"{self.spec.name} was put together for other inputs than these")
        body |= {"quotes": allow(self.spec.inputs, self.spec.name), "id": uuid.uuid4().hex[:12]}
        return self.journal.create(run, body | {"inputs": given})

    def answer(self, run: str, what: str, yes: bool, by: str) -> None:
        """A person's answer to the step with this hash. Whoever calls this has made sure it is that person. A no after
        a yes still counts as long as nothing has begun."""
        if not isinstance(yes, bool) or not by.strip():
            raise ValueError("an answer is True or False, and somebody's")
        self.journal.tell(run, {"kind": "answer", "what": what, "yes": yes, "by": by})

    def cancel(self, run: str, by: str) -> None:
        if not by.strip():
            raise ValueError("somebody has to cancel it")
        self.journal.tell(run, {"kind": "cancel", "by": by})

    def look(self, run: str) -> State:
        return fold(run, self.journal.read(run))

    # ── the loop ──

    def go(self, run: str) -> State:
        """As far as it gets: until it stops, or has to wait for a person or for work elsewhere. Call it again any
        time, from any process; what is done stays done."""
        with self.journal.hold(run) as hold:
            turn = _Turn(self, hold)
            while turn.further():
                pass
            return turn.state


class _Turn:
    """One process, holding the run."""

    def __init__(self, harness: Harness, hold: Hold) -> None:
        self._h, self._hold, self._spec = harness, hold, harness.spec
        self.state = harness.look(hold.run)
        self._changed = self.state.spec != self._spec.fingerprint
        self._broke = ""  # what went wrong with the last call, for the journal

    def _write(self, kind: str, **body: Any) -> None:
        if kind != "unclear" and (step := self.state.open):  # what became of its last try is settled
            self._h._begun.pop(self._key(step), None)
        self._seen(self._hold.add(kind, body))

    def _seen(self, entry: Entry) -> None:
        self.state = after(self.state, entry)
        if self._h._watch:
            began = threading.Event()
            self._call("a watcher", self._h._watch, self._hold.run, entry, timeout_s=WATCH_S, late=began.set)
            if began.is_set():
                log.error("harness: a watcher hangs, so it is told nothing more")
                self._h._watch = None

    def _now(self) -> float:
        return max(self._hold.time(), self.state.now)

    def further(self) -> bool:
        """One entry on. False when there is nothing to do now."""
        if self.state.stopped:
            return False
        for entry in self._hold.take():
            self._seen(entry)
        step = self.state.open
        if self._changed:
            if not self.state.cancel:
                raise Changed(f"{self._hold.run} began under another version of {self._spec.name}")
            return self._stop(Stop.CANCELLED, f"by {self.state.cancel}, under older rules")
        if self.state.cancel and not (step and step.status == "started"):  # what was started is first looked for
            return self._stop(Stop.CANCELLED, f"by {self.state.cancel}")
        if step is None:
            return self._between()
        if step.status != "started" and (over := self._over()):
            return self._stop(Stop.OUT_OF_BUDGET, over)
        match step.status:
            case "proposed":
                self._decide(step)
            case "asked":
                if self._now() < step.until:
                    return False
                return self._stop(Stop.EXPIRED, f"nobody answered about {step.action}")
            case "allowed":
                self._start(step)
            case "started" | "waiting" | "pending" if self._now() < step.look_at:
                return False
            case "started":  # this process didn't start it, or gave up waiting: did it happen?
                return self._find(step)
            case "waiting":
                self._start(step)
            case "pending":
                action, args = self._action(step)
                if action.look is None:
                    return self._stop(Stop.UNSURE, f"{step.action} says it is under way and can't be asked how it goes")
                got = self._call(action.name, action.look, args, step.handle, timeout_s=action.timeout_s, made=sound)
                self._ended(step, got[0] if got else None)
        return True

    # ── between two steps ──

    def _between(self) -> bool:
        s, spec = self.state, self._spec
        said = self._call("done", spec.done, s, timeout_s=QUICK_S, made=_reasons)
        if not said:
            return self._stop(Stop.BROKEN, "whether the goal is met could not be checked")
        missing: list[str] = said[0]
        if not missing:
            return self._stop(Stop.SUCCESS, "")
        if over := self._over(steps=1):
            return self._stop(Stop.OUT_OF_BUDGET, over)
        if why := self._stuck():
            return self._stop(Stop.NO_PROGRESS, why)
        if s.broken + s.thinking >= 3:  # an answer that never came took the process with it
            return self._stop(Stop.PLANNER_FAILED, "three times in a row")
        if tight := [k for k, v in self._h._most.items() if s.used().get(k, 0.0) + v > spec.budgets[k] + CRUMB]:
            return self._stop(Stop.OUT_OF_BUDGET, f"{tight[0]}: not enough left to think")
        self._write("thinking", most=self._h._most)
        # a copy: the run can't be changed through it
        shown = json.loads(json.dumps(view(spec, self.state, self._now(), missing)))
        got = self._call("the planner", self._h._planner, shown, timeout_s=THINK_S)
        if got and isinstance(got[0], Proposal):
            self._heard(got[0], missing)
        else:
            self._write("planner_failed")
        return True

    def _heard(self, answer: Proposal, missing: list[str]) -> None:
        said = answer.said
        cost = countable(answer.cost)
        try:
            json.dumps(said, ensure_ascii=False).encode()
        except (ValueError, TypeError, RecursionError):  # half a character, a loop, or no JSON at all
            said = None
        name = said.get("action") if isinstance(said, dict) else None
        short = name[:60] if isinstance(name, str) else ""

        def unusable(why: str) -> None:
            self._write("unusable", action=short, why=why, cost=cost, said=repr(said)[:2000])

        if answer.cost is not None and cost is None:
            return unusable("nobody can count with what it says it cost")
        if not isinstance(said, dict) or not isinstance(name, str) or not set(said) <= {"action", "args", "why"}:
            return unusable("not in the form asked for: an action, its args and nothing else")
        if name == GIVE_UP and self._spec.may_give_up:
            unusable("the planner gave up")
            self._stop(Stop.GAVE_UP, "")
            return None
        if name == FINISH:
            return unusable(f"not finished: {'; '.join(missing)}"[:500])
        action = self._spec.by_name.get(name)
        if action is None:
            return unusable("no such action")
        try:
            args = dump(action.args.model_validate(said.get("args", {})))
        except ValidationError as e:
            wrong = [f"{'.'.join(map(str, x['loc'])) or 'args'}: {x['type']}" for x in e.errors()[:5]]
            return unusable("; ".join(wrong)[:500])
        self._write("proposed", action=name, args=args, cost=cost, why=str(said.get("why", ""))[:500])
        return None

    def _over(self, steps: int = 0) -> str:
        used = self.state.used(self._now())
        full = [
            k
            for k, limit in self._spec.budgets.items()
            if used.get(k, 0.0) + (steps if k == "steps" else 0) > limit + CRUMB
        ]
        return f"{full[0]}: {used[full[0]]:g} of {self._spec.budgets[full[0]]:g}" if full else ""

    def _stuck(self) -> str:
        steps = self.state.steps
        if steps:
            ends = [digest([s.what, s.status, s.result, s.why]) for s in steps]
            if ends.count(ends[-1]) >= 3:
                return f"{steps[-1].action or 'the same'} three times, with the same end"
        lately = steps[-self._spec.stuck_after :]
        if len(lately) == self._spec.stuck_after and all(s.status != "done" for s in lately):
            return f"{len(lately)} steps in a row led nowhere"
        return ""

    # ── one step ──

    def _action(self, step: Step) -> tuple[Action, Any]:
        action = self._spec.by_name[step.action]
        return action, action.args.model_validate_json(json.dumps(step.args))

    def _decide(self, step: Step) -> None:
        if why := self._refused(*self._action(step))[1]:
            self._write("denied", why=why)
        elif _asks(self._spec, self.state, step.action):
            what = digest([self.state.run, self.state.spec, step.n, step.action, step.args])
            self._write("asked", what=what, until=self._now() + self._spec.patience_s)
        else:
            self._write("allowed")

    def _refused(self, action: Action, args: Any) -> tuple[dict[str, float], str]:
        """The most it can cost, and why it can't be done now. Asked before every try: a person took a week, or the try
        before cost something."""
        most, why = self._room(action, args)
        for rule in self._spec.rules:
            if why:
                break
            said = self._call("a rule", rule, self.state, action.name, args, timeout_s=QUICK_S)
            why = str(said[0] or "") if said else "a rule could not be checked"  # it has not said yes
        return most, why[:500]

    def _room(self, action: Action, args: Any) -> tuple[dict[str, float], str]:
        """The most it can cost, and why there is no room for it. What was checked is what gets reserved."""
        used = self.state.used(self._now())
        got = self._call(f"the cost of {action.name}", action.most, args, timeout_s=QUICK_S, made=countable)
        if not got or got[0] is None:
            return {}, "what it can cost could not be worked out"
        most: dict[str, float] = got[0]
        for k, v in most.items():
            if k not in self._spec.budgets:
                return most, f"it costs {k}, which has no limit"
            if used.get(k, 0.0) + v > self._spec.budgets[k] + CRUMB:
                return most, f"up to {v:g} {k}, and {max(0.0, self._spec.budgets[k] - used.get(k, 0.0)):g} are left"
        return most, ""

    def _start(self, step: Step) -> None:
        action, args = self._action(step)
        most, why = self._refused(action, args)
        if why:
            self._write("denied", why=why)
            return
        self._write("started", most=most)
        got = self._call(
            action.name, action.run, args, self._key(step), timeout_s=action.timeout_s, made=sound, key=self._key(step)
        )
        self._ended(step, got[0] if got else None)

    def _key(self, step: Step) -> str:
        """The name of one attempt. It stays the same until that attempt is known to have failed, so a system that
        knows the key can refuse to do it twice. After the colon stands what no other run has, also not one of the same
        name: what that one did is not this one's."""
        mine = f":{self.state.id}" if self.state.id else ""
        return f"{self.state.run}-{step.n}-{step.attempt}{mine}"

    def _call(
        self,
        name: str,
        do: Callable[..., Any],
        *args: Any,
        timeout_s: float,
        made: Callable[[Any], Any] = lambda out: out,  # what it has to be; raises for anything else
        key: str = "",  # a try that is known by this key: it may go on after we stopped waiting
        late: Callable[[], object] = lambda: None,
    ) -> list[Any]:
        """What it returned, in a list. Empty when it broke or took too long: then nobody knows what it did."""
        got: list[Any] = []
        broke = [f"it took longer than {timeout_s:g} seconds"]

        def work() -> None:
            try:
                got.append(made(do(*args)))
            except Exception as e:
                broke[0] = type(e).__name__
                log.warning("harness: %s broke (%s)", name, broke[0])

        thread = threading.Thread(target=work, name=f"harness-{name}", daemon=True)
        if key:
            self._h._begun[key] = (thread, got)
        thread.start()
        thread.join(timeout_s)
        if thread.is_alive():
            log.warning("harness: %s takes longer than %g seconds", name, timeout_s)
            late()
        self._broke = "" if got else broke[0]
        return got[:]

    def _find(self, step: Step) -> bool:
        """What became of a try nobody heard the end of. "It never happened" is only believed when it can't be on its
        way any more: not while its thread is alive here, and not before its time is over when it began elsewhere or
        broke off here, because a request can arrive after the line it came by is gone."""
        action, args = self._action(step)
        thread, got = self._h._begun.get(self._key(step), (None, []))
        if got:  # it took longer than we waited, and then it answered
            self._ended(step, got[0])
            return True
        if action.find is None:  # it is repeatable, or it could not have been registered
            self._failed(step, "it never said how it ended", again=True, cost=None, unknown=True)
            return True
        found = self._call(
            action.name, action.find, args, self._key(step), timeout_s=action.timeout_s,
            made=lambda out: None if out is None else sound(out),
        )  # fmt: skip
        if found and found[0] is not None:
            self._ended(step, found[0])
            return True
        now, over = self._now(), step.since + action.timeout_s
        alive = thread is not None and thread.is_alive()
        if found and not alive and now < over:
            self._write("unclear", look_at=min(now + 60, over), count=0)
        elif found and not alive:
            nothing = dict.fromkeys(self.state.held, 0.0)
            self._failed(step, "it never happened", again=True, cost=nothing, unknown=True, wait=False)
        elif step.asked_world + 1 < ASK_WORLD:  # the line may just be down, or it is still busy
            self._write("unclear", look_at=now + 60 * 2.0**step.asked_world, count=1)
        else:
            return self._stop(Stop.UNSURE, f"{step.action} was started, and whether it happened can't be found out")
        return True

    def _failed(
        self,
        step: Step,
        why: str,
        again: bool,
        cost: Cost | None,
        detail: str = "",
        unknown: bool = False,  # the same attempt again, under the same key
        wait: bool = True,
    ) -> None:
        tries = self.state.steps[-1].tries
        at = (
            self._now() + (2.0**tries if wait else 0.0)
            if again and tries < self._spec.by_name[step.action].tries
            else None
        )
        self._write("failed", why=why, detail=detail[:2000], again_at=at, unknown=unknown, cost=cost)

    def _ended(self, step: Step, out: Outcome | None) -> None:
        action, args = self._action(step)
        match out:
            case Done(result, cost):

                def looked_at() -> tuple[dict[str, Any], list[str]]:
                    checked = action.result.model_validate(result.model_dump())
                    body = dump(checked)
                    if len(json.dumps(body)) > MOST_RESULT:
                        raise ValueError("too long")
                    return body, [w[:200] for w in _reasons(action.check(args, checked))]

                got = self._call(f"the check of {action.name}", looked_at, timeout_s=QUICK_S)
                if not got:  # not what it promised, or a check that broke: not a pass
                    self._failed(step, "its result can't be used", again=False, cost=cost)
                    return
                self._write("done", result=got[0][0], wrong=got[0][1], quotes=action.quotes, cost=cost)
            case Failed(kind, detail, again, cost):
                self._failed(step, kind if kind in action.failures else "failed", again, cost, detail)
            case Pending(handle, look_after_s):
                self._write("pending", handle=handle, look_at=self._now() + max(look_after_s, LOOK_S))
            case _ if step.status == "pending":  # asking didn't work; the work itself goes on
                deaf, why = step.deaf + 1, f"nobody could say how it goes ({self._broke})"
                later = self._now() + min(3600.0, 60 * 2.0 ** (deaf - 1))
                self._write("pending", handle=step.handle, look_at=later, why=why, deaf=deaf)
                if deaf >= ASK_WORK:
                    self._stop(Stop.UNSURE, f"{step.action} was under way, and for a day {why}")
            case _:
                pass  # it stays `started`, and the next turn finds out what became of it

    # ── the end ──

    def _stop(self, reason: Stop, note: str) -> bool:
        step = self.state.open
        if step and step.status in ("started", "pending") and not self._called_off(step):
            note = f"{note}; {step.action} may still be under way ({step.handle or self._key(step)})".strip("; ")
        limits = self._spec.budgets
        if over := [
            f"{v:g} {k} of {limits.get(k, 0.0):g}" for k, v in self.state.spent.items() if v > limits.get(k, 0.0)
        ]:
            note = f"{note}; it cost more than its actions said it could: {', '.join(over)}".strip("; ")
        self._write("stopped", reason=reason.value, note=note)
        return False

    def _called_off(self, step: Step) -> bool:
        """Whether the work elsewhere was told to stop. After a change of the task that is tried all the same."""
        action = self._spec.by_name.get(step.action)
        if step.status != "pending" or action is None or action.cancel is None:
            return False
        try:
            _, args = self._action(step)
        except ValidationError:
            return False
        return bool(self._call(action.name, action.cancel, args, step.handle, timeout_s=action.timeout_s))


def _reasons(said: Any) -> list[str]:
    if not isinstance(said, list | tuple) or not all(isinstance(x, str) for x in said):
        raise TypeError("reasons are a list of sentences")
    return list(said)
