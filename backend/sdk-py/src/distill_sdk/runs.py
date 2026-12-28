"""A run, and which run a call belongs to."""

from __future__ import annotations

import contextlib
import sys
import uuid
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Container,
    Generator,
    Iterable,
    Iterator,
    Mapping,
)
from contextvars import ContextVar, Token
from dataclasses import dataclass, is_dataclass
from numbers import Integral, Real
from types import FrameType, TracebackType
from typing import TYPE_CHECKING, Any, Self, overload
from urllib.parse import quote

from distill_sdk._log import warn

if TYPE_CHECKING:
    from distill_sdk.client import Distill

MOST_IDS = 4_000  # letters: servers on the way refuse a request whose headers are much longer
PRIVATE = "private_"  # how the id of a private run begins, so that later nobody sends how it went


@dataclass(slots=True, eq=False)
class Inside:
    """One `with` of a run, as the code in it knows it."""

    run: Run
    before: Inside | None
    private: bool  # also when only a run around this one is
    over: bool = False


_current: ContextVar[Inside | None] = ContextVar("distill_run", default=None)


def around() -> Inside | None:
    """What this code is in. A `with` that is over can still stand here when it was left from another context."""
    inside = _current.get()
    while inside and inside.over:
        inside = inside.before
    return inside


class Run:
    """Made by `Distill.run`. `id` is random and says nothing about anybody. Keep it to say later how the run went."""

    def __init__(
        self,
        distill: Distill,
        task: str,
        user: object,
        conversation: object,
        sources: object,
        private: bool,
    ) -> None:
        outer = around()
        self.private: bool = _true(private) or (outer is not None and outer.private)
        self.id = (PRIVATE if self.private else "") + uuid.uuid4().hex
        self.of = distill
        self._open: list[tuple[FrameType, Inside, Token[Inside | None]]] = []  # every `with` that isn't left yet
        said = {"X-Distill-Run": self.id}
        try:
            said["X-Distill-Task"] = _shown(str(task))
        except Exception:
            warn(f"the task of a run can't be read ({type(task).__name__}), so it has none")
        try:
            said |= _whose(user, conversation, sources)
        except Exception as e:
            why = e if isinstance(e, NoIds) else f"they can't be read ({type(e).__name__})"
            warn(f"the ids of a run are not sent, so the server keeps no text of it: {why}")
        if self.private:
            said["X-Distill-Capture"] = "off"
        self._headers = {} if distill.off else said  # then a call with these goes to the provider

    @property
    def headers(self) -> dict[str, str]:
        """For a client that isn't attached: `extra_headers=run.headers`, or `default_headers` for a client that lives
        as long as the run."""
        return dict(self._headers)

    def outcome(
        self,
        *,
        success: bool | None = None,
        score: float | None = None,
        thumbs: str | None = None,
        event: str | None = None,
    ) -> None:
        """How it went: `score` from 0 to 1, `thumbs` "up" or "down", `event` a short code such as "ticket_reopened"
        (at most 40 English letters, digits and _, and no digit first). What doesn't fit is left out with a warning. The
        last word on each counts, and it may come long after the run. Of a private run nothing is sent."""
        self.of.outcome(self.id, success=success, score=score, thumbs=thumbs, event=event)

    @overload
    def wrap[T](self, steps: AsyncIterable[T]) -> AsyncGenerator[T]: ...
    @overload
    def wrap[T](self, steps: Iterable[T]) -> Generator[T, Any, Any]: ...
    def wrap(self, steps: Any) -> Any:
        """The same generator, sync or async, with every step of it in this run, whoever goes through it and wherever:
        `return StreamingResponse(run.wrap(pieces()))`."""
        with contextlib.suppress(Exception):  # some objects can't even be asked what they are
            if isinstance(steps, AsyncIterable):
                return _async_steps(_Carried(self), steps)
            if isinstance(steps, Iterable):
                return _steps(_Carried(self), steps)
        warn(f"`run.wrap` takes a generator, and what it was given stays as it is ({type(steps).__name__})")
        return steps

    def __enter__(self) -> Self:
        outer = around()
        inside = Inside(self, outer, self.private or (outer is not None and outer.private))
        self._open.append((sys._getframe(1), inside, _current.set(inside)))
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        here, top, still_open = sys._getframe(1), _current.get(), tuple(self._open)
        # Several threads may be in this run. The `with` that is left is the one this very code went into
        mine = [o for o in still_open if o[0] is here] or [o for o in still_open if o[1] is top] or still_open
        if not mine:
            return
        self._open.remove(mine[-1])
        _, inside, token = mine[-1]
        try:
            _current.reset(token)
        except ValueError:  # in another context than it began in, as when a generator is thrown away half-way
            inside.over = True
            return
        above = top if top is not inside else None
        while above and above.before is not inside:
            above = above.before
        if above:  # a generator from in here stands still in a run of its own, and will go on in that
            above.before = inside.before
        _current.set(inside.before if top is inside else top)


class _Carried:
    """A run as a generator knows it: put in place for each step and taken away after it. A run that the generator went
    into itself stays for its next step."""

    def __init__(self, run: Run) -> None:
        self._inside = Inside(run, None, run.private)

    def __enter__(self) -> None:
        outer = around()
        self._inside.private |= outer is not None and outer.private
        self._token = _current.set(self._inside)

    def __exit__(self, *_: object) -> None:
        self._inside = around() or self._inside
        with contextlib.suppress(ValueError):  # the step was thrown away, and this is somebody else's context
            _current.reset(self._token)


class _Steps:
    """What `yield from` goes through: it finds here what the iterator has itself, such as `send` or `close`."""

    def __init__(self, inside: _Carried, steps: Iterator[Any]) -> None:
        self._inside, self._steps = inside, steps

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> Any:
        with self._inside:
            return next(self._steps)

    def __getattr__(self, name: str) -> Callable[..., Any]:
        its_own = getattr(self._steps, name)

        def step(*said: Any) -> Any:
            with self._inside:
                return its_own(*said)

        return step


def _steps(inside: _Carried, steps: Iterable[Any]) -> Generator[Any, Any, Any]:
    with inside:
        each = steps if isinstance(steps, Iterator) else iter(steps)
    return (yield from _Steps(inside, each))


async def _async_steps(inside: _Carried, steps: AsyncIterable[Any]) -> AsyncGenerator[Any, Any]:
    with inside:
        each: Any = steps if isinstance(steps, AsyncIterator) else aiter(steps)
    step: Callable[..., Awaitable[Any]] = each.__anext__
    said: tuple[Any, ...] = ()
    try:
        while True:
            with inside:
                try:
                    given = await step(*said)
                except StopAsyncIteration:
                    return
            try:
                heard = yield given
            except GeneratorExit:
                raise
            except BaseException as e:
                if not hasattr(each, "athrow"):
                    raise
                step, said = each.athrow, (e,)
            else:
                step, said = (each.__anext__, ()) if heard is None else (each.asend, (heard,))
    finally:
        if hasattr(each, "aclose"):
            with inside:
                await each.aclose()


class NoIds(ValueError):
    """What is wrong with the ids of a run, without any of their letters."""


def _whose(user: object, conversation: object, sources: object) -> dict[str, str]:
    """The headers that let a deletion find the text again. Without all three of them no text is offered."""
    documents, all_named = _sources(sources)
    whose = {"User": id_of("user", user), "Conversation": id_of("conversation", conversation), "Sources": documents}
    if sum(map(len, whose.values())) > MOST_IDS:
        raise NoIds("they are too long")
    said = {f"X-Distill-{name}": value for name, value in whose.items() if value}
    return said | ({"X-Distill-Capture": "content"} if all_named and all(whose.values()) else {})


def id_of(name: str, raw: object) -> str:
    """An id as a header carries it. A forgotten `.id` or `await` is none: it would write a whole record in there, or
    file everybody's calls under one name, and no deletion would find them."""
    if raw is None:
        return ""
    fits = isinstance(raw, str | Integral) or (
        type(raw).__str__ is not object.__str__
        and not isinstance(raw, Real | BaseException | Iterable | Container)
        and not is_dataclass(raw)
    )
    if fits and not isinstance(raw, bool):
        with contextlib.suppress(Exception):  # it can't be written, such as a record whose database session is closed
            return quote(str(raw).strip(), safe="", errors="replace")
    raise NoIds(f"`{name}` is no id ({type(raw).__name__})")


def _sources(raw: Any) -> tuple[str, bool]:
    """As a header carries them, and whether a deletion could find the text by every one of them. "none" is the word for
    no documents, so one that is called that can't be named."""
    if raw is None:
        return "", False
    one = isinstance(raw, str | bytes | bytearray | Mapping) or not isinstance(raw, Iterable)
    ids = [id_of("sources", s) for s in ([raw] if one else raw)]  # one id on its own, not its letters
    return (",".join(filter(None, ids)), not {"", "none"} & set(ids)) if ids else ("none", True)


def _shown(name: str) -> str:
    """A name for people to read. A header has room for plain English letters only, and no spaces at its ends."""
    return "".join(c if " " <= c <= "~" else quote(c, errors="replace") for c in name.strip()[:100]).strip()


def _true(private: object) -> bool:
    try:
        return bool(private)
    except Exception:  # some objects have no yes or no. Not knowing keeps less
        return True
