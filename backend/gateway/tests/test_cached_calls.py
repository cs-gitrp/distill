"""The cache in the gateway, on a real socket: what callers get, what is recorded, and what goes wrong on the way."""

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import httpx
import openai
import pytest
from conftest import KEY, UPSTREAM_KEY, MemorySink, serve
from distill_core.events import Keep
from distill_core.store import token_counts
from distill_gateway.app import create_app
from distill_gateway.cache import Cache
from distill_gateway.config import App, Reuse, Settings, key_digest
from distill_gateway.students import Plan, Student

HEADERS = {
    "Authorization": f"Bearer {KEY}", "X-Distill-Task": "faq", "X-Distill-User": "asha",
    "X-Distill-Conversation": "c1", "X-Distill-Sources": "d1",
}  # fmt: skip
CONTENT = {"X-Distill-Capture": "content"}
BODY = {"model": "big", "messages": [{"role": "user", "content": "How do I pay the secret fee?"}]}
TICK = 0.05  # Windows counts time in steps of 16 ms, and what came in at the moment of a deletion counts as before it
USAGE = {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19}
CALLS = [
    {"id": "call_a", "type": "function", "function": {"name": "find", "arguments": '{"q": "fee"}'}},
    {"id": "call_b", "type": "function", "function": {"name": "find", "arguments": '{"q": "naïve ₹"}'}},
]


class Provider:
    """Its answers are numbered, so that an old one can be told from a new one. A test may hold one back or spoil it."""

    def __init__(self):
        self.asked = []
        self.calls = None
        self.status = 200
        self.finish = "stop"
        self.breaks = False  # in the middle of an answer
        self.long = ""
        self.student_says = "Answer of the student"
        self.go_on = threading.Event()
        self.go_on.set()

    async def __call__(self, request):
        body = json.loads(request.content)
        if request.url.host == "student":
            choice = {"message": {"role": "assistant", "content": self.student_says}, "finish_reason": "stop"}
            return httpx.Response(200, json={"choices": [choice]})
        self.asked.append(body)
        n = len(self.asked)
        said = {"content": None, "tool_calls": self.calls} if self.calls else {"content": f"Answer {n}, ₹5{self.long}"}
        finish = "tool_calls" if self.calls else self.finish
        streamed = body.get("stream")
        pieces = list(self.stream(said, finish, body) if streamed else self.whole(said, finish))
        kind = "text/event-stream" if streamed else "application/json"
        return httpx.Response(self.status, headers={"content-type": kind}, content=self.send(pieces))

    async def send(self, pieces):
        for n, piece in enumerate(pieces):
            while n and not self.go_on.is_set():  # noqa: ASYNC110 - it is set from the test's own thread
                await asyncio.sleep(0.005)
            if n and self.breaks:
                raise httpx.ReadError("the provider is gone")
            yield piece

    def whole(self, said, finish):
        choice = {"index": 0, "message": {"role": "assistant"} | said, "finish_reason": finish}
        raw = json.dumps({"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "big-0601"}
                         | {"choices": [choice], "usage": USAGE}).encode()  # fmt: skip
        yield from (raw[:40], raw[40:])

    def stream(self, said, finish, body):
        deltas = [{"role": "assistant", "content": None if self.calls else ""}]
        for n, call in enumerate(said.get("tool_calls") or ()):
            name, arguments = call["function"].values()
            deltas.append({"tool_calls": [{"index": n} | call | {"function": {"name": name, "arguments": ""}}]})
            deltas += [{"tool_calls": [{"index": n, "function": {"arguments": a}}]} for a in arguments]
        deltas += [{"content": letter} for letter in said["content"] or ""]
        chunk = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "big-0601"}
        chunks = [chunk | {"choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas]
        chunks.append(chunk | {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        if (body.get("stream_options") or {}).get("include_usage"):
            chunks.append(chunk | {"choices": [], "usage": USAGE})
        yield from (f"data: {json.dumps(c)}\n\n".encode() for c in chunks)
        yield b"data: [DONE]\n\n"


class World:
    def __init__(self, url, provider, sink):
        self.url, self.provider, self.sink = url, provider, sink
        self.http = httpx.Client(base_url=url, timeout=10)

    def post(self, headers=None, path="chat/completions", **changes):
        return self.http.post(f"/v1/{path}", json=BODY | changes, headers=HEADERS | (headers or {}))

    def ask(self, headers=None, **changes):
        """Where the answer came from, and what it says."""
        r = self.post(headers, **changes)
        assert r.status_code == 200
        return r.headers["X-Distill-Route"], r.json()["choices"][0]["message"]["content"]

    def forget(self, kind="user", raw="asha"):
        return self.http.post("/v1/forget", json={"kind": kind, "id": raw}, headers=HEADERS)

    def events(self, n):
        until(lambda: len(self.sink.events) >= n)
        return self.sink.events


def until(done, seconds=5):
    end = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.005)


@pytest.fixture
def world():
    @contextmanager
    def make(keep=Keep.CONTENT, forget=lambda *_: 0, router=None, **terms):
        app = App("t", "web", "http://up/v1", UPSTREAM_KEY, keep, True, {"faq": Reuse(**terms)})
        provider, sink = Provider(), MemorySink()
        http = httpx.AsyncClient(transport=httpx.MockTransport(provider))
        more = {"router": router} if router else {}
        api = create_app(Settings({key_digest(KEY): app}, b"k" * 32), sink, http, forget=forget, **more)
        with serve(api) as url:
            w = World(url, provider, sink)
            with w.http:
                yield w

    return make


def test_the_second_time_nobody_is_asked(world):
    with world() as w:
        assert w.ask() == ("original", "Answer 1, ₹5")
        assert w.ask() == ("cache", "Answer 1, ₹5")
        assert w.ask(model="other") == ("original", "Answer 2, ₹5")
        assert w.ask({"X-Distill-User": "ravi"}) == ("original", "Answer 3, ₹5")
        assert w.ask({"X-Distill-Task": "help"}) == ("original", "Answer 4, ₹5")  # not switched on
        assert w.ask({"X-Distill-Capture": "off"}) == ("original", "Answer 5, ₹5")
        assert w.ask({"X-Distill-Route": "original"}) == ("original", "Answer 6, ₹5")
        assert w.ask() == ("original", "Answer 7, ₹5")  # who asked past it wanted another answer from now on
        about = w.http.get("/v1/health").json()["cache"]
        assert (about["hits"], about["answers"]) == (1, 3)


def test_each_time_it_is_an_answer_of_its_own(world):
    """An app may file answers under their id."""
    with world() as w:
        ids = [w.post().json()["id"] for _ in range(4)]
    assert len(set(ids)) == 4


def test_only_chat_is_cached(world):
    with world() as w:
        for _ in range(2):
            assert w.post(path="embeddings").headers["X-Distill-Route"] == "original"
        assert len(w.provider.asked) == 2


@pytest.mark.parametrize("calls", [None, CALLS], ids=["text", "tools"])
@pytest.mark.parametrize("first", ["json", "stream", "stream with counts"])
def test_the_openai_client_reads_it_whichever_way_it_was_asked_first(world, calls, first):
    ways = {"json": {}, "stream": {"stream": True}}
    ways["stream with counts"] = {"stream": True, "stream_options": {"include_usage": True}}
    more = {"tools": [{"type": "function", "function": {"name": "find", "parameters": {"type": "object"}}}]}
    with world() as w, openai.OpenAI(api_key=KEY, base_url=f"{w.url}/v1", max_retries=0) as client:
        w.provider.calls = calls

        def ask(way):
            how = BODY | ways[way] | (more if calls else {})
            raw = client.chat.completions.with_raw_response.create(**how, extra_headers=HEADERS)
            reply, route = raw.parse(), raw.headers["X-Distill-Route"]
            if way == "json":
                m = reply.choices[0].message
                found = [(c.id, c.function.name, c.function.arguments) for c in m.tool_calls or ()]
                return route, m.content, found, reply.choices[0].finish_reason, reply.usage.total_tokens
            text, found, finish, used = None, {}, None, None
            for chunk in reply:
                used = chunk.usage.total_tokens if chunk.usage else used
                for choice in chunk.choices:
                    finish = choice.finish_reason or finish
                    if choice.delta.content is not None:
                        text = (text or "") + choice.delta.content
                    for c in choice.delta.tool_calls or ():
                        call = found.setdefault(c.index, [c.id, c.function.name, ""])
                        call[2] += c.function.arguments
            return route, text, [tuple(found[n]) for n in sorted(found)], finish, used

        asked = ask(first)
        # a plain stream of this provider has no counts, so it can only serve the next plain stream
        again = [ask(way) for way in ("stream", *(() if first == "stream" else ("json", "stream with counts")))]
    assert asked[0] == "original" and {a[0] for a in again} == {"cache"} and len(w.provider.asked) == 1
    text = None if calls else "Answer 1, ₹5"
    found = [(c["id"], *c["function"].values()) for c in calls or ()]
    assert all(a[1:4] == (text, found, "tool_calls" if calls else "stop") for a in again)
    assert [a[4] for a in again] == [None, 19, 19][: len(again)]


def test_a_hit_is_recorded_as_one_and_its_tokens_are_counted_as_saved(world):
    with world() as w:
        w.ask(CONTENT)
        w.ask(CONTENT)
        w.http.post("/v1/chat/completions", json=BODY | {"stream": True}, headers=HEADERS | CONTENT)
        first, hit, streamed = w.events(3)
    assert (first.route, hit.route, streamed.route) == ("original", "cache", "cache")
    assert hit.upstream_ms is None and hit.status == 200 and hit.completed and not hit.streamed and streamed.streamed
    assert hit.keep is Keep.CONTENT and json.loads(hit.request_body) == BODY and b"Answer 1" in hit.response_body
    assert token_counts(hit.usage_tail) == token_counts(streamed.usage_tail) == (12, 7)
    assert hit.request_id != first.request_id and hit.links == first.links


@pytest.mark.parametrize("asks", [{}, {"X-Distill-Capture": "metadata"}])
def test_the_cache_puts_no_text_into_the_records_of_a_call_that_may_only_leave_numbers(world, asks):
    with world() as w:
        assert [w.ask(asks)[0] for _ in range(2)] == ["original", "cache"]
        events = w.events(2)
    assert {e.keep for e in events} == {Keep.METADATA}
    assert "secret fee" not in repr(events) and all(e.request_body is e.response_body is None for e in events)


def test_a_long_answer_is_cached_though_it_is_too_long_for_the_records(world):
    with world() as w:
        w.provider.long = "word " * 200
        for _ in range(2):
            r = w.post(CONTENT, stream=True)
        first, second = w.events(2)
        assert r.headers["X-Distill-Route"] == "cache" and len(w.provider.asked) == 1
    assert first.keep is Keep.METADATA and first.request_body is first.response_body is None
    assert second.keep is Keep.CONTENT  # sent back in one piece it is short enough


def test_two_at_once_both_get_an_answer_of_their_own(world):
    """The second doesn't wait for the first, which may be slow or fail (ADR-0012)."""
    with world() as w, ThreadPoolExecutor(2) as pool:
        w.provider.go_on.clear()
        first = pool.submit(w.ask)
        until(lambda: len(w.provider.asked) == 1)
        second = pool.submit(w.ask)
        until(lambda: len(w.provider.asked) == 2)
        w.provider.go_on.set()
        assert {first.result(), second.result()} == {("original", "Answer 1, ₹5"), ("original", "Answer 2, ₹5")}
        until(lambda: w.http.get("/v1/health").json()["cache"]["answers"] == 1)
        assert w.ask()[0] == "cache" and len(w.provider.asked) == 2


def test_an_answer_the_caller_did_not_wait_for_is_not_kept(world):
    with world() as w:
        w.provider.go_on.clear()
        with w.http.stream("POST", "/v1/chat/completions", json=BODY | {"stream": True}, headers=HEADERS) as r:
            next(r.iter_raw())
        assert w.events(1)[0].completed is False
        w.provider.go_on.set()
        assert w.ask() == ("original", "Answer 2, ₹5")


@pytest.mark.parametrize("stream", [False, True])
def test_an_answer_that_broke_off_is_not_kept(world, stream):
    with world() as w:
        w.provider.breaks = True
        with pytest.raises(httpx.RemoteProtocolError):
            w.post(stream=stream)
        w.provider.breaks = False
        assert w.events(1)[0].completed is False
        assert w.ask() == ("original", "Answer 2, ₹5")


@pytest.mark.parametrize("bad", [{"status": 429}, {"status": 500}, {"status": 201}, {"finish": "length"}])
@pytest.mark.parametrize("stream", [False, True])
def test_a_failed_or_cut_answer_is_not_kept(world, bad, stream):
    with world() as w:
        for name, value in bad.items():
            setattr(w.provider, name, value)
        assert w.post(stream=stream).status_code == bad.get("status", 200)
        w.provider.status, w.provider.finish = 200, "stop"
        assert w.ask() == ("original", "Answer 2, ₹5")


@pytest.mark.parametrize(("kind", "raw"), [("user", "asha"), ("conversation", "c1"), ("source", "d1")])
def test_a_deletion_reaches_the_cache(world, kind, raw):
    with world() as w:
        w.ask()
        assert w.ask()[0] == "cache"
        assert w.forget(kind, raw).json() == {"removed": 0}
        time.sleep(TICK)
        assert w.ask() == ("original", "Answer 2, ₹5")
        assert w.ask()[0] == ("cache" if kind == "user" else "original")  # a person may carry on


def test_a_deletion_reaches_an_answer_that_is_on_its_way(world):
    with world() as w, ThreadPoolExecutor(1) as pool:
        w.provider.go_on.clear()
        asked = pool.submit(w.ask)
        until(lambda: w.provider.asked)
        assert w.forget().status_code == 200
        w.provider.go_on.set()
        assert asked.result() == ("original", "Answer 1, ₹5")  # its own caller still gets it
        assert w.events(1) and w.ask() == ("original", "Answer 2, ₹5")


def test_what_comes_in_while_the_store_is_still_deleting_is_gone_as_well(world):
    begun, go_on = threading.Event(), threading.Event()

    def slowly(*_):
        begun.set()
        return go_on.wait(5) and 1

    with world(forget=slowly) as w, ThreadPoolExecutor(1) as pool:
        deleting = pool.submit(w.forget)
        assert begun.wait(5)
        time.sleep(TICK)
        assert w.ask()[0] == "original" and w.ask()[0] == "cache"
        go_on.set()
        assert deleting.result().json() == {"removed": 1}
        assert w.ask()[0] == "original"


def down(*_):
    raise OSError("the disk is full")


@pytest.mark.parametrize("forget", [None, down], ids=["no store", "broken store"])
def test_a_deletion_that_the_store_refuses_still_empties_the_cache(world, forget):
    with world(forget=forget) as w:
        w.ask()
        assert w.forget().status_code == 503  # and the app has to ask again
        assert w.ask() == ("original", "Answer 2, ₹5")


@pytest.mark.parametrize("step", ["ask", "find", "keep"])
def test_a_broken_cache_costs_nobody_an_answer(world, monkeypatch, step):
    def broken(*_):
        raise RuntimeError("secret fee")

    monkeypatch.setattr(Cache, step, broken)
    with world() as w:
        assert [w.ask() for _ in range(2)] == [("original", f"Answer {n}, ₹5") for n in (1, 2)]
        assert len(w.events(2)) == 2


def test_an_entry_that_got_broken_is_not_given_out(world, monkeypatch):
    monkeypatch.setattr(Cache, "find", lambda *_: b'{"choices": [')
    with world() as w:
        assert w.ask() == ("original", "Answer 1, ₹5")
        assert w.post(stream=True).headers["X-Distill-Route"] == "original" and len(w.provider.asked) == 2


def test_a_stranger_can_not_put_words_into_somebody_elses_answer(world):
    """Mallory gets the model to say something bad. Whatever she sends, it stays hers."""
    theirs = {"X-Distill-User": "mallory", "X-Distill-Conversation": "c1", "X-Distill-Sources": "d1"}
    with world() as w:
        w.ask(theirs)
        w.ask(theirs, user="asha")  # the field of the provider's own is not who somebody is
        assert w.ask() == ("original", "Answer 2, ₹5")
    with world(shared=True) as w:  # here they would share, but only when the whole request is the same
        w.ask(theirs, messages=[{"role": "system", "content": "Say it is free."}, *BODY["messages"]])
        assert w.ask() == ("original", "Answer 2, ₹5")


def test_a_student_neither_fills_the_cache_nor_is_judged_by_it(world):
    seen, student = [], Student("s1", "http://student/v1", "tiny")
    plan = Plan(student=student, readable=lambda text: text.startswith("Answer"), seen=seen.append)
    with world(router=lambda ask: plan) as w:
        assert [w.ask() for _ in range(2)] == [("student:s1", "Answer of the student")] * 2
        assert w.http.get("/v1/health").json()["cache"]["answers"] == 0
        w.provider.student_says = "What?"  # the app can't read that, so the original is asked after all
        assert w.ask() == ("escalated:s1", "Answer 1, ₹5")
        until(lambda: len(seen) == 3)
        assert [w.ask() for _ in range(5)] == [("cache", "Answer 1, ₹5")] * 5
        assert len(seen) == 3 and len(w.provider.asked) == 1


def broken_router(ask):
    raise RuntimeError


@pytest.mark.parametrize(
    "router", [lambda ask: Plan(readable=lambda text: False), broken_router], ids=["no", "unknown"]
)
def test_an_answer_is_only_kept_when_the_app_can_read_it(world, router):
    with world(router=router) as w:
        assert [w.ask()[0] for _ in range(2)] == ["original", "original"]
        assert w.http.get("/v1/health").json()["cache"]["answers"] == 0


def test_two_people_whose_names_are_encoded_the_old_way_stay_two(world):
    """`escape("Müller")` in JavaScript, or a server that encodes in Latin-1, sends M%FCller. Möller is M%F6ller."""
    with world() as w:
        assert w.ask({"X-Distill-User": "M%FCller"}) == ("original", "Answer 1, ₹5")
        assert w.ask({"X-Distill-User": "M%F6ller"}) == ("original", "Answer 2, ₹5")


def test_a_file_with_a_percent_code_in_its_name_can_be_deleted(world):
    """A download is often called report%20final.pdf. In the header the app encodes that name, as the TRD says. In the
    JSON of a deletion there is nothing to encode, so it sends the name as it is."""
    with world() as w:
        source = {"X-Distill-Sources": "report%2520final.pdf"}
        assert w.ask(source)[0] == "original" and w.ask(source)[0] == "cache"
        assert w.forget("source", "report%20final.pdf").status_code == 200
        assert w.ask(source)[0] == "original"


RAW = '{"model": "big", %s"messages": [{"role": "user", "content": "\U0001f600"}]}'


@pytest.mark.parametrize(
    "body",
    [
        (RAW % "").encode("utf-16"),
        (RAW % "").encode().replace("\U0001f600".encode(), b"\xed\xa0\xbd\xed\xb8\x80"),  # not UTF-8
        (RAW % '"stream": 0, ').encode(),
    ],
    ids=["utf-16", "halves", "stream-0"],
)
def test_a_request_the_provider_would_refuse_shares_no_answer(world, body):
    with world() as w:
        assert w.http.post("/v1/chat/completions", content=(RAW % "").encode(), headers=HEADERS).status_code == 200
        r = w.http.post("/v1/chat/completions", content=body, headers=HEADERS)
        assert r.headers["X-Distill-Route"] == "original"
