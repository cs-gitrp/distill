"""Where a run begins and ends, whoever goes through its generators, and what may name it."""

import asyncio
import contextvars
import dataclasses
import gc
import threading
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import httpx
import httpx2
import pytest
from distill_sdk import Distill, Run
from distill_sdk.runs import around
from openai import OpenAI
from starlette.applications import Starlette
from starlette.responses import StreamingResponse
from starlette.routing import Route

DISTILL = Distill("https://distill.example.com", "dk")
WHOLE = {"user": "asha", "conversation": "c", "sources": []}


@pytest.fixture
def heard():
    """The run of each call, and what it says about keeping it."""
    return []


@pytest.fixture
def call(heard):
    def answer(request):
        heard.append((request.headers.get("x-distill-run"), request.headers.get("x-distill-capture")))
        return httpx.Response(200)

    http = DISTILL.attach(httpx.Client(transport=httpx.MockTransport(answer)))
    return lambda: http.post(f"{DISTILL.base_url}/chat/completions")


def elsewhere(work, *args):
    """In a thread and a context of its own, as web servers go through a generator."""
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(contextvars.Context().run, work, *args).result()


def step(steps):
    return next(steps, None)


# a generator that somebody else goes through


@pytest.mark.parametrize("wrapped", [True, False])
def test_every_step_of_a_wrapped_generator_is_in_the_run_wherever_it_is_taken(call, heard, wrapped):
    def pieces():
        for n in range(3):
            call()
            yield n

    with DISTILL.run("chat", **WHOLE, private=True) as run:
        steps = run.wrap(pieces()) if wrapped else pieces()
    assert [elsewhere(step, steps) for _ in range(4)] == [0, 1, 2, None]
    assert heard == [(run.id, "off") if wrapped else (None, None)] * 3  # the second: what the docstring warns of


def test_the_same_for_an_async_one_and_a_task_for_each_step(call, heard):
    async def pieces():
        for n in range(3):
            await asyncio.sleep(0)
            call()
            yield n

    async def go():
        with DISTILL.run("chat", private=True) as run:
            steps = run.wrap(pieces())
        out = []
        for _ in range(3):
            out.append(await asyncio.create_task(anext(steps), context=contextvars.Context()))
            call()  # whoever goes through it is in no run
        return run, out

    run, out = asyncio.run(go())
    assert out == [0, 1, 2] and heard == [(run.id, "off"), (None, None)] * 3


def test_a_streamed_web_response(call, heard):
    def pieces():
        call()
        yield "a"
        call()
        yield "b"

    async def pieces_async():
        for piece in pieces():
            yield piece

    def answer(request):
        with DISTILL.run("chat", private=True) as run:
            body = pieces() if request.url.path == "/sync" else pieces_async()
            return StreamingResponse(run.wrap(body), headers={"run": run.id})

    async def ask(path):
        app = Starlette(routes=[Route("/sync", answer), Route("/async", answer)])
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://web") as web:
            return await web.get(path)

    for path in ("/sync", "/async"):
        heard.clear()
        r = asyncio.run(ask(path))
        assert r.text == "ab" and heard == [(r.headers["run"], "off")] * 2


@pytest.mark.parametrize("how", ["close", "thrown away", "thrown away elsewhere"])
def test_a_wrapped_generator_that_is_left_early_is_closed_in_its_run(call, heard, how):
    def pieces():
        try:
            yield 1
            yield 2
        finally:
            call()  # such as a last model call that sums it up

    run = DISTILL.run("chat", private=True)
    steps = [run.wrap(pieces())]
    assert next(steps[0]) == 1
    if how == "close":
        steps[0].close()
    elif how == "thrown away":
        steps.clear()
    else:
        elsewhere(steps.clear)
    gc.collect()
    assert heard == [(run.id, "off")] and around() is None


def test_an_async_one_that_is_left_early_too(call, heard):
    async def pieces():
        try:
            yield 1
            yield 2
        finally:
            await asyncio.sleep(0)
            call()
            ended.set()

    async def go():
        async for _ in run.wrap(pieces()):
            break
        await ended.wait()  # the loop closes it in a task of its own
        closed = run.wrap(pieces())
        await anext(closed)
        await closed.aclose()

    run, ended = DISTILL.run("chat", private=True), asyncio.Event()
    asyncio.run(go())
    assert heard == [(run.id, "off")] * 2


def test_wrapping_changes_nothing_else():
    def pieces():
        heard = yield 1
        try:
            yield heard
        except KeyError as e:
            yield e
        return "end"

    steps, error = DISTILL.run("t").wrap(pieces()), KeyError("x")
    assert (next(steps), steps.send("hi"), steps.throw(error)) == (1, "hi", error)
    with pytest.raises(StopIteration) as end:
        next(steps)
    assert end.value.value == "end"

    async def pieces_async():
        heard = yield 1
        try:
            yield heard
        except KeyError as e:
            yield e

    async def go():
        steps = DISTILL.run("t").wrap(pieces_async())
        assert (await anext(steps), await steps.asend("hi"), await steps.athrow(error)) == (1, "hi", error)
        assert [x async for x in steps] == []

    asyncio.run(go())


def test_what_goes_wrong_in_a_wrapped_generator_is_the_apps_own_to_hear():
    def broken():
        yield 1
        raise ZeroDivisionError

    async def broken_async():
        yield 1
        raise ZeroDivisionError

    async def go():
        async for _ in DISTILL.run("t").wrap(broken_async()):
            pass

    with pytest.raises(ZeroDivisionError):
        list(DISTILL.run("t").wrap(broken()))
    with pytest.raises(ZeroDivisionError):
        asyncio.run(go())
    steps = DISTILL.run("t").wrap(iter([1, 2]))  # one that nothing can be thrown into
    next(steps)
    with pytest.raises(KeyError):
        steps.throw(KeyError())
    assert around() is None


def test_an_async_step_that_is_cancelled(call, heard):
    async def slow():
        try:
            yield 1
            await asyncio.sleep(60)
        finally:
            call()

    async def go():
        steps = run.wrap(slow())
        await anext(steps)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(anext(steps), 0.01)
        assert around() is None
        return [x async for x in steps]

    run = DISTILL.run("t")
    assert asyncio.run(go()) == [] and heard == [(run.id, None)]


def test_a_run_that_a_wrapped_generator_goes_into_stays_for_its_next_step(call, heard):
    inner = DISTILL.run("inner", private=True)

    def pieces():
        with inner:
            for n in range(2):
                call()
                yield n
        call()
        yield 2

    outer = DISTILL.run("outer")
    steps = outer.wrap(pieces())
    for take in (step, lambda s: elsewhere(step, s), step):
        take(steps)
        call()  # between two steps the one who takes them is in no run
    assert heard[::2] == [(inner.id, "off"), (inner.id, "off"), (outer.id, None)]
    assert heard[1::2] == [(None, None)] * 3


def test_steps_taken_inside_a_private_run_are_private(call, heard):
    def pieces():
        while True:
            call()
            yield

    run = DISTILL.run("t", **WHOLE)
    steps = run.wrap(pieces())
    with DISTILL.run("private", private=True):
        next(steps)
    assert heard == [(run.id, "off")]


def test_the_stream_of_an_openai_client_can_be_wrapped():
    class Said(httpx2.SyncByteStream):
        def __iter__(self):
            where.append(around() and around().run)
            yield b'data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"m","choices":[]}\n\n'
            yield b"data: [DONE]\n\n"

    where = []
    transport = httpx2.MockTransport(
        lambda r: httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=Said())
    )
    openai = OpenAI(base_url="http://x/v1", api_key="k", http_client=httpx2.Client(transport=transport))
    run = DISTILL.run("t")
    assert len(list(run.wrap(openai.chat.completions.create(model="m", messages=[], stream=True)))) == 1
    assert where == [run]


@pytest.mark.parametrize("given", [None, 7, lambda: iter([])])
def test_what_is_no_generator_stays_as_it_is(warned, given):
    assert DISTILL.run("t").wrap(given) is given
    assert len(warned()) == 1 and type(given).__name__ in warned()[0]


# a run ends when its `with` ends


def test_threads_that_leave_one_run_in_any_order_are_out_of_it(call, heard):
    run, both, order = DISTILL.run("t", **WHOLE), threading.Barrier(2), threading.Event()

    def part(first):
        with run:
            both.wait()
            call()
            if not first:
                order.wait()  # goes in first or second, and leaves second
        if first:
            order.set()
        both.wait()
        call()

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(part, [True, False]))
    assert Counter(heard) == {(run.id, "content"): 2, (None, None): 2} and not run._open


def test_many_threads_go_in_and_out_of_one_run_all_the_time(call, heard):
    run, wrong = DISTILL.run("t"), []

    def work(_):
        for _ in range(200):
            with run, run:
                if around().run is not run:
                    wrong.append("lost")
            if around() is not None:
                wrong.append("stayed")

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(work, range(16)))
    assert not wrong and not run._open


@pytest.mark.parametrize("private", [True, False])
def test_a_generator_that_nobody_finishes_does_not_leave_its_run_behind(call, heard, private):
    async def stream():
        with DISTILL.run("chat", **WHOLE, private=private):
            for n in range(3):
                call()
                yield n

    async def worker():
        async for _ in stream():
            break  # the person closed the page
        await asyncio.sleep(0.01)  # the loop closes it, in another context
        call()
        with DISTILL.run("next", **WHOLE) as run:
            call()
        return run

    run = asyncio.run(worker())
    assert not run.private and heard[1:] == [(None, None), (run.id, "content")]


def test_a_worker_does_not_remember_all_the_runs_it_was_left_in():
    def stream():
        with DISTILL.run("t"):
            yield

    for _ in range(50):
        steps = stream()
        next(steps)
        elsewhere(steps.close)
    with DISTILL.run("t"):
        assert around().before is None


def test_a_task_that_outlives_its_run_still_belongs_to_it(call, heard):
    async def go():
        async def later():
            await over.wait()
            call()

        over = asyncio.Event()
        with DISTILL.run("t", private=True) as run:
            task = asyncio.create_task(later())
            await asyncio.sleep(0)
        call()
        over.set()
        await task
        return run

    run = asyncio.run(go())
    assert heard == [(None, None), (run.id, "off")]


def test_a_private_generator_goes_on_private_when_the_run_it_began_in_is_over(call, heard):
    def stream():
        with inner:
            while True:
                call()
                yield

    inner = DISTILL.run("inner", private=True)
    with DISTILL.run("outer"):
        steps = stream()
        next(steps)
    next(steps)
    assert heard == [(inner.id, "off")] * 2
    steps.close()
    assert around() is None


def test_a_generator_that_is_closed_elsewhere_takes_nobody_else_out_of_the_run(call, heard):
    run = DISTILL.run("t", private=True)

    def stream():
        with run:
            yield

    steps = stream()
    elsewhere(next, steps)
    with run:
        steps.close()  # in the context of this `with`, which goes on
        call()
    call()
    assert heard == [(run.id, "off"), (None, None)] and not run._open


def test_a_run_made_outside_a_private_one_is_private_in_it(call, heard):
    run = DISTILL.run("t", **WHOLE)
    with DISTILL.run("private", private=True), run:
        call()
    assert heard == [(run.id, "off")]


def test_two_objects_for_the_same_app_are_the_same_distill(seen):
    def said(on, by):
        http = by.attach(httpx.Client(transport=httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(200))))
        with on.run("t") as run:
            http.post(f"{by.base_url}/chat/completions")
        return seen[-1].headers.get("x-distill-run") == run.id

    assert said(DISTILL, Distill("https://DISTILL.example.com:443/v1/", "dk"))
    assert not said(DISTILL, Distill("https://distill.example.com", "another app's key"))
    assert not said(DISTILL, Distill("https://other.example.com", "dk"))


# ids


class Named:
    def __str__(self):
        return "asha"


class Record:
    id = 7


@dataclasses.dataclass
class Row:
    email: str

    def __str__(self):
        return self.email


class Gone:
    def __str__(self):
        raise RuntimeError("asha@x.org: the session is closed")


class Bag(dict):
    def __str__(self):
        return "asha@x.org"


U = uuid.UUID(int=7)


@pytest.mark.parametrize(
    ("given", "written"),
    [("a b", "a%20b"), (7, "7"), (0, "0"), (U, str(U)), (Named(), "asha"), (None, None), ("", None)],
)
def test_an_id_is_written_as_it_is(warned, given, written):
    for name in ("user", "conversation", "sources"):
        headers = DISTILL.run("t", **{name: given}).headers
        expected = "" if name == "sources" and given == "" else written
        assert headers.get(f"X-Distill-{name.capitalize()}") == (expected or None)
    assert not warned()


async def forgotten():
    pass


@pytest.mark.parametrize(
    "given",
    [Record(), Record, Row("asha@x.org"), Gone(), Bag(), ValueError("asha@x.org"), b"asha@x.org", True, 7.0,
     float("nan"), {"id": "asha@x.org"}, forgotten, DISTILL],
    ids=lambda x: type(x).__name__,
)  # fmt: skip
@pytest.mark.parametrize("name", ["user", "conversation", "sources", "one of the sources"])
def test_what_is_no_id_leaves_the_run_without_ids(warned, given, name):
    whole = {"user": "u", "conversation": "c", "sources": ["d"]}
    whole |= {"sources": ["d", given]} if name == "one of the sources" else {name: given}
    run = DISTILL.run("support", **whole)
    assert run.headers == {"X-Distill-Run": run.id, "X-Distill-Task": "support", "X-Distill-Capture": "metadata"}
    (said,) = warned()
    assert type(given).__name__ in said and f"`{name.split()[-1]}`" in said and "asha" not in said


def test_a_forgotten_await(warned):
    waiting = forgotten()
    assert "X-Distill-User" not in DISTILL.run("t", user=waiting).headers and "coroutine" in warned()[0]
    waiting.close()


def test_the_id_of_a_private_run_says_so():
    with DISTILL.run("t", private=True) as run:
        inner = DISTILL.run("inner")
    assert run.id.startswith("private_") and inner.id.startswith("private_")
    assert not DISTILL.run("t").id.startswith("private_")


class Raises:
    def __getattribute__(self, name):
        raise RuntimeError(name)

    def __bool__(self):
        raise RuntimeError

    def __iter__(self):
        raise RuntimeError

    __str__ = __repr__ = __bool__


def test_nothing_that_an_app_hands_over_raises(warned):
    odd = Raises()
    run = DISTILL.run(odd, user=odd, conversation=odd, sources=odd, private=odd)
    assert run.private and set(run.headers) == {"X-Distill-Run", "X-Distill-Capture"}
    run = DISTILL.run("t")
    run.outcome(success=odd, score=odd, thumbs=odd, event=odd)
    DISTILL.outcome(odd, success=True)
    for wait in (DISTILL.flush, DISTILL.close):
        for time in (odd, None, "soon", float("nan"), float("inf"), -1):
            wait(time)
    assert run.wrap(odd) is not None and isinstance(run, Run)
    run.__exit__(None, None, None)  # without having been in it
