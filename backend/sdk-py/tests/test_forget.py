"""A deletion is the one thing that is never lost in silence."""

import asyncio
import time

import httpx
import pytest
from distill_sdk import Distill, Fallback, NotForgotten, fallback
from distill_sdk import forget as forgetting

DONE = (200, {}, b'{"removed": 3}')


@pytest.fixture(autouse=True)
def soon(monkeypatch):
    assert forgetting.PAUSES_S == (0.5, 2.0)
    monkeypatch.setattr(forgetting, "PAUSES_S", (0.01, 0.02))
    monkeypatch.setattr(fallback, "_away", {})


def test_it_says_how_many_records_are_gone(serve):
    server = serve(lambda *_: DONE)
    distill = Distill(f"{server.url}/v1", "dk_secret")
    assert distill.forget(user=7) == distill.forget(conversation=" chat 1 ") == distill.forget(source="ré/1") == 3
    assert [httpx.Response(200, content=body).json() for _, _, body in server.asked] == [
        {"kind": "user", "id": "7"},
        {"kind": "conversation", "id": "chat%201"},
        {"kind": "source", "id": "r%C3%A9%2F1"},
    ]
    assert distill.forget(run="a b/%20") == 3  # as it is: a run is filed by the letters of its header
    assert httpx.Response(200, content=server.asked[-1][2]).json() == {"kind": "run", "id": "a b/%20"}
    assert {path for path, _, _ in server.asked} == {"/v1/forget"}
    assert server.asked[0][1]["Authorization"] == "Bearer dk_secret"


def test_the_id_is_spelled_as_the_run_spelled_it(serve):
    server = serve(lambda *_: DONE)
    distill = Distill(server.url, "dk")
    for odd in (7, "a b", " ünï,%20/", "none", "half \ud83d", "x" * 300):
        distill.forget(user=odd)
        said = distill.run("t", user=odd, conversation="c", sources=[]).headers["X-Distill-User"]
        assert httpx.Response(200, content=server.asked[-1][2]).json()["id"] == said


@pytest.mark.parametrize(
    "about",
    [
        {},
        {"user": None},
        {"user": 1, "conversation": 2},
        {"user": "  "},
        {"user": object()},
        {"source": ["a", "b"]},
        {"user": True},
    ],
)
def test_what_names_nobody_is_a_mistake_in_the_app(server, about):
    with pytest.raises(TypeError):
        Distill(server.url, "dk").forget(**about)
    assert not server.asked


def test_after_trouble_it_asks_again(serve):
    server = serve(lambda _, n: [None, (503, {}, b"busy"), DONE][n - 1])
    assert Distill(server.url, "dk").forget(user="a") == 3
    assert len(server.asked) == 3


@pytest.mark.parametrize(
    ("answer", "times", "why"),
    [
        (None, 3, "RemoteProtocolError"),
        ((503, {}, b"no store"), 3, "503: no store"),
        ((429, {}, b""), 3, "429"),
        ((401, {}, b"Unknown Distill key."), 1, "401: Unknown Distill key."),
        ((200, {}, b"<html>Sign in"), 1, "in Distill's place"),
        ((200, {}, b"[]"), 1, "in Distill's place"),
        ((302, {"Location": "https://evil.org/v1/forget"}, b""), 1, "302"),
        ((302, {"Location": "https://["}, b""), 1, "302"),
    ],
)
def test_it_raises_when_nobody_said_that_it_happened(serve, answer, times, why):
    server = serve(lambda *_: answer)
    distill = Distill(server.url, "dk_secret", fallback=Fallback("https://api.example.com/v1", "sk"))
    with pytest.raises(NotForgotten, match=why) as e:
        distill.forget(user="asha")
    assert len(server.asked) == times
    assert "asha" not in str(e.value) and "dk_secret" not in str(e.value)


def test_an_http_address_that_is_https_by_now(monkeypatch):
    seen = []

    def answer(request):
        seen.append(str(request.url))
        if request.url.scheme == "http":
            return httpx.Response(301, headers={"Location": "https://distill.example.com/v1/forget"})
        return httpx.Response(200, json={"removed": 1})

    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **k: real(**k, transport=httpx.MockTransport(answer)))
    assert Distill("http://distill.example.com", "dk").forget(user="a") == 1
    assert seen == ["http://distill.example.com/v1/forget", "https://distill.example.com/v1/forget"]


# how long it takes when nobody answers


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
def test_nobody_on_this_machine_is_noticed_soon(host):
    """Windows alone takes 2 s to see that a port is closed, for each try and each of the two addresses."""
    began = time.monotonic()
    with pytest.raises(NotForgotten, match="Connect"):
        Distill(f"http://{host}:9", "dk").forget(user="a")
    assert time.monotonic() - began < 3


@pytest.mark.parametrize(
    ("address", "timeout_s", "connect_s"),
    [
        ("https://d.example.com", 30, 10),
        ("https://d.example.com", 4, 4),
        ("http://localhost:8700", 30, 0.3),
        ("http://127.0.0.1:8700", 30, 0.3),
        ("http://[::1]:8700", 30, 0.3),
    ],
)
def test_a_connection_is_waited_for_less_than_an_answer(monkeypatch, address, timeout_s, connect_s):
    limits = []

    def answer(request):
        limits.append(request.extensions["timeout"])
        raise httpx.ConnectTimeout("")

    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **k: real(**k, transport=httpx.MockTransport(answer)))
    with pytest.raises(NotForgotten, match="ConnectTimeout"):
        Distill(address, "dk").forget(user="a", timeout_s=timeout_s)
    assert len(limits) == 3
    for one in limits:
        assert one["connect"] == pytest.approx(connect_s, abs=0.2) and one["read"] == pytest.approx(timeout_s, abs=0.2)


def test_the_time_limit_is_for_all_tries_together(serve):
    server = serve(lambda *_: time.sleep(0.5))
    with pytest.raises(NotForgotten, match="ReadTimeout"):
        Distill(server.url, "dk").forget(user="a", timeout_s=0.1)
    assert len(server.asked) == 1


def test_when_a_call_found_distill_away_it_is_asked_once(serve):
    provider, server = serve(), serve(lambda path, n: None if n < 3 else DONE)
    distill = Distill(server.url, "dk", fallback=Fallback(f"{provider.url}/v1", "sk"))
    distill.attach(httpx.Client()).post(f"{distill.base_url}/chat/completions", json={})
    with pytest.raises(NotForgotten):
        distill.forget(user="a")
    assert [path for path, *_ in server.asked] == ["/v1/chat/completions", "/v1/forget"]
    assert distill.forget(user="a") == 3  # it is back, and the calls don't know that yet
    assert len(provider.asked) == 1  # the call, and never whom to forget


def test_an_answer_that_can_not_be_read_is_none(serve):
    server = serve(lambda *_: (200, {"Content-Encoding": "gzip"}, b'{"removed": 1}'))
    with pytest.raises(NotForgotten, match="DecodingError"):
        Distill(server.url, "dk").forget(user="a")


# in async code


def test_the_others_go_on_while_a_deletion_waits(serve):
    server = serve(lambda *_: time.sleep(0.3) or DONE)
    distill, ticks = Distill(server.url, "dk"), []

    async def tick():
        while True:
            await asyncio.sleep(0.01)
            ticks.append(1)

    async def go():
        other = asyncio.create_task(tick())
        removed = await asyncio.gather(*(distill.aforget(**{kind: 1}) for kind in ("user", "conversation", "source")))
        other.cancel()
        return removed

    assert asyncio.run(go()) == [3, 3, 3] and len(ticks) > 5
    assert {httpx.Response(200, content=body).json()["kind"] for *_, body in server.asked} == {
        "user", "conversation", "source",
    }  # fmt: skip


def test_async_too_it_raises_when_nobody_said_that_it_happened(serve):
    server = serve(lambda *_: (401, {}, b"Unknown Distill key."))
    distill = Distill(server.url, "dk")
    with pytest.raises(NotForgotten, match="401"):
        asyncio.run(distill.aforget(user="a"))
    with pytest.raises(TypeError):
        asyncio.run(distill.aforget())
    slow = Distill(serve(lambda *_: time.sleep(0.5)).url, "dk")
    with pytest.raises(NotForgotten, match="ReadTimeout"):
        asyncio.run(slow.aforget(user="a", timeout_s=0.05))
