"""Documents that are found during a run: every call whose text is kept can be found by each of them."""

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from distill_sdk import Distill, Fallback, runs

DISTILL = Distill("https://distill.example.com", "dk")
WHO = {"user": "asha", "conversation": "c"}
SAID = {"model": "big", "messages": [{"role": "user", "content": "hi"}]}


def said(run):
    """The documents that a call names now, and what it wants to be kept."""
    return run.headers.get("X-Distill-Sources"), run.headers.get("X-Distill-Capture")


@pytest.fixture
def call(seen):
    def answer(request):
        seen.append(tuple(request.headers.get(f"x-distill-{name}") for name in ("run", "sources", "capture")))
        return httpx.Response(200)

    http = DISTILL.attach(httpx.Client(transport=httpx.MockTransport(answer)))
    return lambda: http.post(f"{DISTILL.base_url}/chat/completions")


def test_a_deletion_finds_every_text_that_was_kept_and_the_calls_before_have_none(gateway):
    distill = Distill(gateway.url, "dk")
    http = distill.attach(httpx.Client(headers={"Authorization": "Bearer dk"}))

    def ask():
        assert http.post(f"{distill.base_url}/chat/completions", json=SAID).status_code == 200

    with distill.run("support", **WHO) as run:
        ask()
        run.add_sources(["prices.pdf"])
        ask()
        run.add_sources(["Räume, 2.pdf", "prices.pdf"])
        ask()
    assert gateway.calls(run.id, 3) == [(0, False), (1, True), (2, True)]
    # the whole run goes with any of its documents: the calls before may have read it already
    assert distill.forget(source="Räume, 2.pdf") == 3
    assert gateway.calls(run.id, 0) == []
    assert distill.forget(source="prices.pdf") == 0


def test_calls_name_what_the_run_knew_when_they_were_made(call, seen):
    with DISTILL.run("t", **WHO) as run:
        call()
        run.add_sources(d for d in ("a", "b"))
        call()
        run.add_sources("c")  # one id, and not its letters
        run.add_sources(["b", 7])
        call()
    named = [(None, None), ("a,b", "content"), ("a,b,c,7", "content")]
    assert seen == [(run.id, *what) for what in named]


def test_an_empty_list_says_that_none_was_used_until_now():
    run = DISTILL.run("t", **WHO)
    run.add_sources([])
    assert said(run) == ("none", "content")
    run.add_sources(["a"])
    run.add_sources([])  # another search, which found nothing
    assert said(run) == ("a", "content")
    run = DISTILL.run("t", **WHO, sources=[])
    run.add_sources(["a"])
    assert said(run) == ("a", "content")


def test_a_document_found_several_times_is_named_once():
    run = DISTILL.run("t", **WHO, sources=["d"] * 3_000)  # one for each of its pages
    run.add_sources(["d"] * 3_000)
    assert said(run) == ("d", "content")


@pytest.mark.parametrize("odd", [None, "", " ", "none", ["b", None], ["b", ""], ["none", "b"]])
def test_after_a_document_that_nobody_can_name_no_text_is_kept(odd):
    run = DISTILL.run("t", **WHO, sources=["a"])
    run.add_sources(odd)
    run.add_sources(["c"])  # doesn't make it any better
    named, keep = said(run)
    assert keep == "metadata" and {"a", "c"} <= set(named.split(","))
    assert run.headers["X-Distill-User"] == "asha"


async def forgotten():
    pass


def broken():
    yield "b"
    raise RuntimeError("asha: the session is closed")


@pytest.mark.parametrize(
    "odd",
    [object(), ["b", object()], broken, forgotten, {"id": "b"}, [f"document-{n}" for n in range(1000)]],
    ids=["object", "one of them", "breaks", "no list", "record", "too long"],
)
def test_after_what_is_no_id_the_run_goes_on_without_any(warned, odd):
    run = DISTILL.run("t", **WHO, sources=["a"])
    run.add_sources(odd() if odd is broken else odd)
    run.add_sources(["c"])
    run.add_sources(object())
    assert run.headers == {"X-Distill-Run": run.id, "X-Distill-Task": "t", "X-Distill-Capture": "metadata"}
    (why,) = warned()
    assert "from here on the server keeps no text" in why and "asha" not in why


def test_what_is_wrong_with_the_user_is_not_mended_by_documents(warned):
    run = DISTILL.run("t", user=object(), conversation="c")
    run.add_sources(["a"])
    assert set(run.headers) == {"X-Distill-Run", "X-Distill-Task", "X-Distill-Capture"} and len(warned()) == 1
    run = DISTILL.run("t", conversation="c")
    run.add_sources(["a"])
    assert said(run) == ("a", None)


def test_a_private_run_stays_private_and_one_that_is_off_says_nothing():
    run = DISTILL.run("t", **WHO, private=True)
    for sources in (["a"], [], None, object()):
        run.add_sources(sources)
        assert run.headers["X-Distill-Capture"] == "off"
    run = Distill(None, None, fallback=Fallback("https://api.example.com/v1", "sk")).run("t", **WHO)
    for sources in (["a"], object()):
        run.add_sources(sources)
        assert run.headers == {}


def test_a_run_inside_names_its_own(call, seen):
    with DISTILL.run("outer", **WHO, sources=["a"]) as outer:
        with DISTILL.run("inner", **WHO) as inner:
            call()
            inner.add_sources(["b"])
            outer.add_sources(["c"])
            call()
        call()
    assert seen == [(inner.id, None, None), (inner.id, "b", "content"), (outer.id, "a,c", "content")]


def test_a_streamed_answer_names_what_it_finds_on_its_way(call, seen):
    def pieces(run):
        for n in range(3):
            call()
            yield n
            run.add_sources([n])

    async def pieces_async(run):
        for piece in pieces(run):
            yield piece

    async def go(run):
        return [n async for n in run.wrap(pieces_async(run))]

    for way in (lambda run: list(run.wrap(pieces(run))), lambda run: asyncio.run(go(run))):
        assert way(DISTILL.run("t", **WHO)) == [0, 1, 2]
        assert [sources for _, sources, _ in seen[-3:]] == [None, "0", "0,1"]


def test_threads_that_add_at_the_same_time_lose_nothing(monkeypatch):
    def slowly(self, more):
        time.sleep(0.0001)  # the others get their turn just here
        return reading(self, more)

    reading = runs.Whose.reading
    monkeypatch.setattr(runs.Whose, "reading", slowly)
    run = DISTILL.run("t", **WHO)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda n: run.add_sources([n]), range(50)))
    assert {int(d) for d in said(run)[0].split(",")} == set(range(50)) and said(run)[1] == "content"


def test_a_list_that_waits_for_threads_which_add_some_themselves():
    def find(n):
        run.add_sources([n])
        return f"d{n}"

    run = DISTILL.run("t", **WHO)
    with ThreadPoolExecutor(2) as pool:
        waits = threading.Thread(target=lambda: run.add_sources(pool.map(find, range(4))), daemon=True)
        waits.start()
        waits.join(5)
        assert not waits.is_alive()
    assert {*said(run)[0].split(",")} == {"0", "1", "2", "3", "d0", "d1", "d2", "d3"}
