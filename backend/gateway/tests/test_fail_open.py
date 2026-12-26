"""Bar C1.fail_open: nothing of Distill's own may fail a request."""

import asyncio
import gzip
import time

import httpx
import openai
import pytest
from conftest import KEY, MemorySink, serve
from distill_core.events import Keep
from distill_gateway.app import create_app
from distill_gateway.config import App, Settings, key_digest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BEARER = f"Bearer {KEY}".encode()
HEADERS = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}


class BrokenSink:
    def write(self, events):
        raise OSError("the store is down")


class StuckSink:
    def write(self, events):
        time.sleep(1.5)


def broken_router(ask):
    raise RuntimeError("the router is down")


@pytest.fixture
def ask(recorded, upstream):
    def ask(url, n, headers=HEADERS):
        out = []
        with httpx.Client(timeout=30) as http:
            for r in recorded[:n]:
                upstream.state.playing = r
                out.append(http.post(f"{url}/v1/chat/completions", content=r["request"].encode(), headers=headers))
        return out

    return ask


@pytest.mark.parametrize("sink", [BrokenSink(), StuckSink()], ids=["store down", "store stuck"])
def test_requests_succeed_while_the_store_is_down(sink, recorded, ask, make_gateway):
    with serve(make_gateway(sink)) as url:
        started = time.perf_counter()
        replies = ask(url, 40)
        took = time.perf_counter() - started
        health = httpx.get(f"{url}/v1/health").json()
    assert [r.content for r in replies] == [r["reply"]["body"].encode() for r in recorded[:40]]
    if isinstance(sink, BrokenSink):
        assert health["capture"]["failed"] > 0
    else:
        assert took < 40 * 1.5 / 4  # a stuck store does not slow requests down


def test_requests_succeed_while_the_router_is_down(recorded, ask, make_gateway):
    with serve(make_gateway(MemorySink(), router=broken_router)) as url:
        replies = ask(url, 10)
    assert [r.content for r in replies] == [r["reply"]["body"].encode() for r in recorded[:10]]
    assert {r.headers["x-distill-route"] for r in replies} == {"original"}


def test_a_full_buffer_drops_capture_not_requests(recorded, ask, make_gateway):
    with serve(make_gateway(StuckSink(), buffer_events=3)) as url:
        replies = ask(url, 20)
        stats = httpx.get(f"{url}/v1/health").json()["capture"]
    assert all(r.status_code == x["reply"]["status"] for r, x in zip(replies, recorded, strict=False))
    assert stats["dropped"] > 0


def test_an_unreachable_provider_is_an_openai_style_error(ask, make_gateway):
    with serve(make_gateway(base_url="http://127.0.0.1:9/v1")) as url:
        reply = ask(url, 1)[0]
    assert reply.status_code in (502, 504)
    assert reply.json()["error"]["type"] in ("upstream_unreachable", "upstream_timeout")


def test_a_wrong_key_and_a_huge_body_are_refused(ask, make_gateway, upstream):
    seen = len(upstream.state.seen)
    with serve(make_gateway(max_body_bytes=1_000)) as url:
        assert ask(url, 1, {"Authorization": "Bearer nope"})[0].status_code == 401
        assert httpx.post(f"{url}/v1/chat/completions", content=b"x" * 2_000, headers=HEADERS).status_code == 413
    assert len(upstream.state.seen) == seen


def test_a_client_that_leaves_early_is_recorded_as_incomplete(make_gateway):
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse

    slow = FastAPI()

    @slow.post("/v1/chat/completions")
    def reply():
        def words():
            for _ in range(200):
                yield b"data: x\n\n"
                time.sleep(0.02)

        return StreamingResponse(words(), media_type="text/event-stream")

    sink = MemorySink()
    with serve(slow) as up, serve(make_gateway(sink, base_url=f"{up}/v1", keep=Keep.METADATA)) as url:
        with httpx.stream("POST", f"{url}/v1/chat/completions", content=b"{}", headers=HEADERS) as r:
            next(r.iter_raw())
        deadline = time.time() + 5
        while not sink.events and time.time() < deadline:
            time.sleep(0.05)
    assert [e.completed for e in sink.events] == [False]


def test_odd_letters_in_a_header_cost_nobody_the_answer(make_gateway):
    """What the caller says about the body goes on as it came. A header of the reply that can't be sent on is left out,
    and one that says how to read the reply is not."""
    heard = {}

    def provider(request):
        heard.update(request.headers.raw)
        about = [(b"content-type", b"application/json"), (b"openai-organization", "\u0906\u0936\u093e".encode())]
        about += [(b"x-request-id", b"r1"), (b"content-encoding", b"gzip"), (b"server", b"x")]
        return httpx.Response(200, headers=about, stream=httpx.ByteStream(gzip.compress(b'{"ok": true}')))

    http = httpx.AsyncClient(transport=httpx.MockTransport(provider))
    settings = Settings({key_digest(KEY): App("t", "a", "http://up/v1", "k")}, b"k" * 32)
    odd = 'application/json; x="R\u00e4ume"'.encode()
    with TestClient(create_app(settings, client=http)) as c:
        r = c.post("/v1/chat/completions", content=b"{}", headers=[(b"content-type", odd), (b"authorization", BEARER)])
    assert (r.status_code, r.json(), r.headers["x-request-id"]) == (200, {"ok": True}, "r1")
    assert heard[b"content-type"] == odd and "server" not in r.headers and "openai-organization" not in r.headers


def test_a_model_may_think_as_long_as_the_openai_library_waits():
    assert Settings({}, b"").read_timeout_s >= openai.DEFAULT_TIMEOUT.read


def test_one_app_whose_provider_hangs_stops_nobody_else():
    api, free = FastAPI(), asyncio.Event()

    @api.post("/{who}/chat/completions")
    async def answer(who: str):
        if who == "hangs":
            await free.wait()
        return {"who": who}

    most = 20
    with serve(api) as up:
        apps = {key_digest(k): App("t", k, f"{up}/{k}", "u") for k in ("hangs", "works")}
        settings = Settings(apps, b"k" * 32, connect_timeout_s=0.5, max_open_per_app=most)
        with serve(create_app(settings)) as url:

            async def crowd():
                async with httpx.AsyncClient(limits=httpx.Limits(max_connections=None), timeout=30) as http:

                    def call(who):
                        return http.post(
                            f"{url}/v1/chat/completions", json={}, headers={"Authorization": f"Bearer {who}"}
                        )

                    stuck = [asyncio.create_task(call("hangs")) for _ in range(most)]
                    await asyncio.sleep(1)
                    began = time.perf_counter()
                    works = await call("works")
                    took = time.perf_counter() - began
                    one_more = await call("hangs")
                    for t in stuck:
                        t.cancel()
                    await asyncio.gather(*stuck, return_exceptions=True)
                    return works, took, one_more

            works, took, one_more = asyncio.run(crowd())
            free.set()
    assert works.json() == {"who": "works"} and took < 0.5
    # it hears so soon, in words that make a client library try again
    assert one_more.status_code == 503 and one_more.json()["error"]["code"] == "too_many_open"
