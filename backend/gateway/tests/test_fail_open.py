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
from fastapi.responses import StreamingResponse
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


CHUNK = '{{"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{{"index":0,"delta":{{"content":"{}"}}}}]}}'
PIECE = f"data: {CHUNK}\n\n"
LAST = 'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'


def talker(words, piece="word ", stays_s=0.0):
    """A provider that streams so many pieces, and stays on the line for a while after the end."""
    api = FastAPI()

    @api.post("/v1/chat/completions")
    async def reply():
        async def pieces():
            for _ in range(words):
                yield PIECE.format(piece)
            yield LAST
            await asyncio.sleep(stays_s)

        return StreamingResponse(pieces(), media_type="text/event-stream")

    return api


def heard(sink, n=1):
    deadline = time.time() + 5
    while len(sink.events) < n and time.time() < deadline:
        time.sleep(0.02)
    return sink.events


@pytest.mark.parametrize(("words", "kept"), [(3_000, Keep.CONTENT), (20_000, Keep.METADATA)])
def test_a_long_streamed_answer_is_kept_whole(make_gateway, words, kept):
    """The first recording of an agent lost the text of every answer over 500 tokens: 26 Dec 2026."""
    sink = MemorySink()
    with serve(talker(words)) as up, serve(api := make_gateway(sink, base_url=f"{up}/v1", explicit=False)) as url:
        got = httpx.post(f"{url}/v1/chat/completions", content=b"{}", headers=HEADERS, timeout=30).content
    (seen,) = heard(sink)
    assert len(got) > 300_000 and seen.completed and seen.keep is kept
    assert seen.response_body == (got if kept is Keep.CONTENT else None)
    assert api.state.capture._coming == 0


def test_a_caller_who_leaves_at_the_end_mark_has_heard_it_all(make_gateway):
    """The OpenAI library does so, and what it had read was taken for cut off."""
    sink = MemorySink()
    with (
        serve(talker(5, stays_s=1.0)) as up,
        serve(api := make_gateway(sink, base_url=f"{up}/v1", explicit=False)) as url,
        openai.OpenAI(base_url=f"{url}/v1", api_key=KEY) as client,
    ):
        for _ in range(3):
            asked = client.chat.completions.create(model="m", messages=[], stream=True)
            assert "".join(c.choices[0].delta.content or "" for c in asked) == "word " * 5
        with client.chat.completions.create(model="m", messages=[], stream=True) as asked:
            next(iter(asked))
        heard(sink, 4)
        assert api.state.capture._coming == 0
    assert [e.completed for e in sink.events][:3] == [True] * 3 and sink.events[0].response_body.endswith(b"[DONE]\n\n")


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
