"""Bar C1.fail_open: nothing of Distill's own may fail a request."""

import time

import httpx
import pytest
from conftest import KEY, MemorySink, serve
from distill_core.events import Keep

HEADERS = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}


class BrokenSink:
    def write(self, events):
        raise OSError("the store is down")


class StuckSink:
    def write(self, events):
        time.sleep(1.5)


def broken_router(app, body):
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
