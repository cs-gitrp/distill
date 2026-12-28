"""Distill down is not the app down, and neither side hears the other's key."""

import asyncio
import json
import threading
import time

import httpx
import httpx2
import pytest
from distill_core.events import Keep
from distill_gateway.app import create_app
from distill_gateway.config import App, Settings, key_digest
from distill_sdk import Distill, Fallback, fallback
from openai import AsyncOpenAI, OpenAI

SAID = {"model": "big", "messages": [{"role": "user", "content": "hi"}]}
REPLY = json.dumps({"id": "x", "object": "chat.completion", "created": 1, "model": "big", "choices": []}).encode()
JSON = {"Content-Type": "application/json"}
HERE = (200, JSON | {"X-Distill-Route": "original"}, REPLY)
CUT = (200, {"Content-Length": 99, "Connection": "close"}, b"{")


@pytest.fixture(autouse=True)
def nobody_is_away_yet(monkeypatch):
    monkeypatch.setattr(fallback, "_away", {})


@pytest.fixture
def clock(monkeypatch):
    now = [1_000.0]
    monkeypatch.setattr(fallback, "now", lambda: now[0])
    return now


@pytest.fixture
def provider(serve):
    return serve(lambda *_: (200, JSON | {"X-Who": "provider"}, REPLY))


@pytest.fixture(params=["sync", "async"])
def ask(request, lib, provider):
    """One request of an attached client, as `httpx` and `httpx2` make it, sync and async."""

    def one(distill, path="/chat/completions", client=None, stream=False, **how):
        how = {"json": SAID, "headers": {"Authorization": "Bearer dk"}} | how
        client = {"timeout": 2} | (client or {})
        url = f"{distill.base_url}{path}"
        if request.param == "sync":
            with distill.attach(lib.Client(**client)) as http:
                r = http.send(http.build_request("POST", url, **how), stream=stream)
                if stream:
                    r.said = r.read()
                return r

        async def go():
            async with distill.attach(lib.AsyncClient(**client)) as http:
                r = await http.send(http.build_request("POST", url, **how), stream=stream)
                if stream:
                    r.said = await r.aread()
                return r

        return asyncio.run(go())

    return one


@pytest.fixture
def connect(provider):
    return lambda url, **k: Distill(url, "dk", fallback=Fallback(f"{provider.url}/openai/v1/", "sk_provider"), **k)


def test_without_the_option_a_call_fails_when_distill_can_not_be_reached(ask, lib, serve):
    with pytest.raises(lib.TransportError):
        ask(Distill(serve(lambda *_: None).url, "dk"))
    assert ask(Distill(serve(lambda *_: (503, {}, b"")).url, "dk")).status_code == 503


@pytest.mark.parametrize("trouble", [None, 502, 503, 504])
@pytest.mark.parametrize("stream", [False, True])
def test_a_call_goes_to_the_provider_when_no_answer_came(ask, serve, connect, provider, warned, trouble, stream):
    distill = connect(serve(lambda *_: trouble and (trouble, {}, b"<html>")).url)
    with distill.run("t", user="asha", conversation="c", sources=[]) as run:
        r = ask(distill, stream=stream, headers={"Authorization": "Bearer dk", "Cookie": "a=b", "X-Own": "1"})
        ask(distill, headers={"api-key": "dk"} | run.headers)  # and one that goes there without asking Distill first
    assert r.status_code == 200 and r.headers["x-who"] == "provider" and r.json()["id"] == "x"
    for (path, headers, body), own in zip(provider.asked, ("1", None), strict=True):
        headers = {k.lower(): v for k, v in headers.items()}
        assert path == "/openai/v1/chat/completions" and json.loads(body) == SAID
        assert headers["authorization"] == "Bearer sk_provider" and headers.get("x-own") == own
        assert headers["host"] == provider.url.removeprefix("http://") and "cookie" not in headers
        assert "x-distill" not in str(headers) and "dk" not in headers.values()
    assert len(warned()) == 1 and "straight to the model provider" in warned()[0]


def test_nobody_listens(ask, lib, connect, provider):
    """On Windows it takes a while to be refused, so this is the app's own limit for a connection."""
    distill = connect("http://127.0.0.1:9")
    assert ask(distill, client={"timeout": lib.Timeout(2, connect=0.3)}).status_code == 200 and len(provider.asked) == 1


def test_distill_is_asked_again_after_half_a_minute_by_one_call(serve, ask, connect, provider, clock, warned):
    is_back = threading.Event()
    distills = serve(lambda *_: HERE if is_back.is_set() else None)
    distill = connect(distills.url)
    for after, asked in ((0, 1), (29.9, 1), (0.2, 2), (29.9, 2), (0.2, 3)):
        clock[0] += after
        for _ in range(2):
            assert ask(distill).headers["x-who"] == "provider"
        assert len(distills.asked) == asked
    is_back.set()
    assert ask(distill).headers["x-who"] == "provider" and len(warned()) == 1
    clock[0] += 31
    for _ in range(3):
        assert "x-who" not in ask(distill).headers
    assert len(warned()) == 2 and "again" in warned()[1]
    assert not any("sk_provider" in str(headers) for _, headers, _ in distills.asked)


def test_while_one_call_finds_out_the_others_do_not_wait_for_it(serve, connect, provider, clock, warned):
    opened = threading.Event()

    def answers(path, n):
        opened.wait(5)
        return None if n <= 1 else HERE

    distills = serve(answers)
    http = connect(distills.url).attach(httpx.Client())
    ours = f"{distills.url}/v1/chat/completions"
    opened.set()
    http.post(ours, json=SAID)
    opened.clear()
    clock[0] += 31
    finds_out = threading.Thread(target=http.post, args=[ours], kwargs={"json": SAID})
    finds_out.start()
    distills.until(2)
    others = [threading.Thread(target=http.post, args=[ours], kwargs={"json": SAID}) for _ in range(8)]
    for t in others:
        t.start()
    for t in others:
        t.join()
    assert len(distills.asked) == 2 and len(provider.asked) == 9 and len(warned()) == 1
    opened.set()
    finds_out.join()
    http.post(ours, json=SAID)
    assert len(distills.asked) == 3 and len(warned()) == 2


def test_many_calls_that_fail_together_are_one_warning(serve, connect, provider, warned):
    all_there = threading.Barrier(8)
    distills = serve(lambda *_: all_there.wait(5) and None)
    http = connect(distills.url).attach(httpx.Client())
    calls = [
        threading.Thread(target=http.post, args=[f"{distills.url}/v1/responses"], kwargs={"json": SAID})
        for _ in range(8)
    ]
    for t in calls:
        t.start()
    for t in calls:
        t.join()
    assert len(provider.asked) == 8 and len(warned()) == 1


@pytest.mark.parametrize(
    "answer",
    [(500, {}, b"x"), (429, {}, b"x"), (502, {"X-Distill-Error": "upstream_unreachable"}, b"x"),
     (503, {"X-Distill-Route": "original"}, b"x"), HERE],
)  # fmt: skip
def test_what_distill_answers_is_the_answer(ask, serve, connect, provider, warned, answer):
    r = ask(connect(serve(lambda *_: answer).url))
    assert (r.status_code, r.content) == (answer[0], answer[2]) and not provider.asked and not warned()


def test_distills_own_errors_have_its_mark():
    """What the fallback goes by, from the gateway itself: with a provider that is away, and with one that says 503."""

    def away(request):
        if request.url.host == "a":
            raise httpx.ConnectError("")
        return httpx.Response(503, stream=httpx.ByteStream(b"busy"))

    async def go():
        apps = {key_digest(k): App("t", k, f"http://{k}/v1", "upstream", Keep.METADATA) for k in ("a", "b")}
        api = create_app(Settings(apps, b"0" * 32), client=httpx.AsyncClient(transport=httpx.MockTransport(away)))
        async with (
            api.router.lifespan_context(api),
            httpx.AsyncClient(transport=httpx.ASGITransport(api), base_url="http://d") as http,
        ):
            return [
                await http.post("/v1/chat/completions", json=SAID, headers={"Authorization": f"Bearer {k}"})
                for k in ("a", "b")
            ]

    for r in asyncio.run(go()):
        assert r.status_code in (502, 503) and any(name.startswith("x-distill-") for name in r.headers)


@pytest.mark.parametrize("path", ["/runs/r/outcome", "/forget", "/ingest/jsonl", "/runs", "/board"])
def test_what_is_for_distill_itself_never_goes_to_the_provider(ask, lib, serve, connect, provider, path):
    distill = connect(serve(lambda *_: None).url)
    ask(distill)
    with pytest.raises(lib.TransportError):
        ask(distill, path, json={"kind": "user", "id": "asha"})
    assert len(provider.asked) == 1


def test_an_app_that_does_not_wait_any_longer_gets_its_own_timeout(ask, lib, serve, connect, provider, warned):
    distill = connect(serve(lambda *_: time.sleep(0.5)).url)
    with pytest.raises(lib.ReadTimeout):
        ask(distill, client={"timeout": lib.Timeout(2, read=0.05)})
    assert not provider.asked and not warned()


@pytest.mark.parametrize("stream", [False, True])
def test_never_after_the_answer_began(ask, lib, serve, connect, provider, warned, stream):
    distill = connect(serve(lambda *_: CUT).url)
    with pytest.raises(lib.RemoteProtocolError):
        ask(distill, stream=stream)
    assert not provider.asked and not warned()


def test_a_body_that_can_not_be_sent_twice(serve, connect, provider, clock):
    """Distill may have had half of it. While nobody asks Distill, the provider is the only one who gets it."""
    distills = serve(lambda *_: None)
    distill = connect(distills.url)
    http = distill.attach(httpx.Client())
    ours = f"{distill.base_url}/chat/completions"
    size = {"Content-Length": "2"}
    with pytest.raises(httpx.TransportError):
        http.post(ours, content=iter([b"{}"]), headers=size)
    assert not provider.asked
    for _ in range(2):
        assert http.post(ours, content=iter([b"{", b"}"]), headers=size).headers["x-who"] == "provider"
        clock[0] += 31  # it would be lost if it were the one that finds out
    assert provider.asked[1][2] == b"{}" and len(distills.asked) == 1


def test_an_app_that_makes_a_distill_for_each_request_waits_once(serve, connect, provider, warned):
    distills = serve(lambda *_: None)
    for _ in range(3):
        with connect(distills.url).attach(httpx.Client()) as http:
            assert http.post(f"{distills.url}/v1/chat/completions", json=SAID).headers["x-who"] == "provider"
    assert len(distills.asked) == 1 and len(warned()) == 1


def test_distills_key_does_not_reach_the_provider_by_any_way(ask, serve, connect, provider):
    distill = connect(serve(lambda *_: None).url)

    class Hook:
        """One that fits both kinds of client."""

        def __call__(self, request):
            request.headers["Authorization"] = "Bearer dk"
            return self

        def __await__(self):
            return iter(())

    for client in ({"auth": ("dk", "x")}, {"headers": {"X-Api-Key": "dk"}}, {"event_hooks": {"request": [Hook()]}}):
        assert ask(distill, client=client).status_code == 200
    said = [headers.get("Authorization") for _, headers, _ in provider.asked]
    assert said == ["Bearer sk_provider"] * 2 + [None]  # the hook wrote over it, and was not let through
    assert not any("dk" in headers.values() for _, headers, _ in provider.asked)


def test_also_when_the_app_changes_the_hooks_later(serve, connect, provider):
    distill = connect(serve(lambda *_: None).url)
    http = distill.attach(httpx.Client())
    http.event_hooks = {}
    http.post(
        f"{distill.base_url}/responses", json=SAID, headers={"X-Key": "dk"} | distill.run("t", user="asha").headers
    )
    assert "x-distill" not in str(provider.asked).lower() and "dk" not in provider.asked[0][1].values()


def test_a_call_that_is_cancelled_is_over(serve, connect, provider, warned):
    async def go():
        async with distill.attach(httpx.AsyncClient()) as http:
            call = asyncio.create_task(http.post(f"{distill.base_url}/chat/completions", json=SAID))
            await asyncio.to_thread(distills.until, 1)
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
            opened.set()
            return await http.post(f"{distill.base_url}/chat/completions", json=SAID)

    opened = threading.Event()
    distills = serve(lambda *_: opened.wait(5) and HERE)
    distill = connect(distills.url)
    assert "x-who" not in asyncio.run(go()).headers and not provider.asked and not warned()


def test_the_official_client_does_not_notice(serve, connect, provider):
    distill = connect(serve(lambda *_: None).url)
    openai = OpenAI(base_url=distill.base_url, api_key="dk", http_client=distill.attach(httpx2.Client()))
    assert openai.chat.completions.create(**SAID).id == "x"
    chunk = b'data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"m","choices":[]}\n\n'
    sse = {"Content-Type": "text/event-stream"}
    provider.answers = lambda *_: (200, sse, chunk * 3 + b"data: [DONE]\n\n")
    assert len(list(openai.chat.completions.create(**SAID, stream=True))) == 3

    async def go():
        http = distill.attach(httpx2.AsyncClient())
        async with AsyncOpenAI(base_url=distill.base_url, api_key="dk", http_client=http) as aio:
            return [c.id async for c in await aio.chat.completions.create(**SAID, stream=True)]

    assert asyncio.run(go()) == ["1"] * 3


def test_a_list_of_models_and_its_question(serve, connect, provider):
    distill = connect(serve(lambda *_: None).url)
    assert distill.attach(httpx.Client()).get(f"{distill.base_url}/models?limit=3&a=%20").status_code == 200
    assert provider.asked[0][0] == "/openai/v1/models?limit=3&a=%20"


def test_the_fallback_is_somewhere_else_and_its_key_is_not_shown():
    assert "sk_provider" not in repr(Fallback("https://api.openai.com/v1", "sk_provider"))
    for url, key in (
        ("https://d.example.com/v1", "sk_provider"),
        ("http://d.example.com/v1/", "sk_provider"),
        ("http://d.example.com:443/v1", "sk_provider"),
        ("sk_provider", "https://api.openai.com/v1"),  # the two the wrong way round
        ("https://api.openai.com/v1", ""),
        ("https://api.openai.com/v1", "sk_provider\n"),
    ):
        with pytest.raises(ValueError, match="not Distill's") as e:
            Distill("https://d.example.com", "dk", fallback=Fallback(url, key))
        assert "sk_provider" not in str(e.value)


def test_the_provider_may_be_a_server_on_the_same_machine():
    Distill("http://localhost:8080", "dk", fallback=Fallback("http://localhost:11434/v1", "ollama"))
