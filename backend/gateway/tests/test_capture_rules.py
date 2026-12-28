"""What may be kept. These rules carry DocuMind's privacy promises, so the default is always to keep less."""

import asyncio
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
from conftest import KEY, MemorySink, serve
from distill_core.codes import Coder
from distill_core.events import CaptureEvent, Keep
from distill_gateway.capture import Capture, keep_for, links_for
from distill_gateway.config import App, from_env
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

FULL = {
    "x-distill-capture": "content",
    "x-distill-user": "asha@example.com",
    "x-distill-conversation": "conv-1",
    "x-distill-sources": "doc-1, doc-2",
}


def waiting(size=0, name="r"):
    values = (name, "t", "a", 0.0, "chat/completions", "m", "original", 200, False, True, 1.0, 1.0, 1.0, 1.0)
    return CaptureEvent(*values, keep=Keep.CONTENT, response_body=b"x" * size)


async def until(done):
    for _ in range(5_000):
        if done():
            return
        await asyncio.sleep(0.001)
    raise AssertionError("timed out")


class InTwoSteps:
    """A store that takes the counts at once, and long for a text."""

    def __init__(self, slow=lambda: None):
        self.counts, self.texts, self.slow = [], [], slow

    def write(self, events):
        self.counts += [e.request_id for e in events]
        return [e for e in events if e.response_body]

    def add_text(self, event):
        self.slow()
        self.texts.append(event.request_id)


def app(keep=Keep.CONTENT, explicit=True):
    return App("documind", "web", "http://x", "k", keep, explicit)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, Keep.CONTENT),
        ({"x-distill-capture": None}, Keep.METADATA),  # the app did not say the text may be kept
        ({"x-distill-capture": "off"}, Keep.OFF),  # private mode
        ({"x-distill-capture": "yes please"}, Keep.OFF),  # unclear
        ({"x-distill-user": None}, Keep.METADATA),  # a deletion could not find it
        ({"x-distill-conversation": " "}, Keep.METADATA),
        ({"x-distill-sources": None}, Keep.METADATA),
        ({"x-distill-sources": " , "}, Keep.METADATA),  # says nothing either
        ({"x-distill-sources": "none,"}, Keep.METADATA),
        ({"x-distill-sources": "none,doc-1"}, Keep.METADATA),  # a document that is called "none", which nobody can name
        ({"x-distill-sources": "doc-1,,doc-2"}, Keep.METADATA),  # one without an id
        ({"x-distill-sources": "none"}, Keep.CONTENT),  # said out loud: no document was used
    ],
)
def test_text_is_kept_only_when_the_request_says_so_and_can_be_found_again(changes, expected):
    headers = {k: v for k, v in (FULL | changes).items() if v is not None}
    assert keep_for(app(), headers) is expected


def test_a_request_can_never_keep_more_than_the_app_allows():
    assert keep_for(app(Keep.METADATA), FULL) is Keep.METADATA
    assert keep_for(app(Keep.OFF), FULL) is Keep.OFF


def test_ids_become_codes_that_differ_by_kind_tenant_and_key():
    links = links_for(app(), FULL, Coder(b"a" * 32))
    assert len(links.sources) == 2
    assert "asha" not in repr(links) and "doc-1" not in repr(links)
    assert links == links_for(app(), FULL, Coder(b"a" * 32))
    assert links.user != links_for(app(), FULL, Coder(b"b" * 32)).user
    coder = Coder(b"a" * 32)
    assert len({coder.code("user", "t", "1"), coder.code("source", "t", "1"), coder.code("user", "u", "1")}) == 3
    with pytest.raises(ValueError, match="32 bytes"):
        Coder(b"short")


def test_an_event_the_store_can_not_take_costs_only_itself():
    class Picky:
        def __init__(self, bad, takes):
            self.kept, self.bad, self.takes, self.calls = [], bad, takes, 0

        def write(self, events):
            self.calls += 1
            if any(e.request_id in self.bad for e in events):
                time.sleep(self.takes)
                raise ValueError("this one")
            self.kept += events

    # the last store is down, and takes its time to say so
    for bad, kept, calls, takes in (({"3"}, 9, 11, 0), (set("012345678"), 1, 11, 0), (set("0123456789"), 0, 4, 0.4)):
        sink = Picky(bad, takes)
        capture = Capture(sink, 100)
        for name in "0123456789":
            capture.put(waiting(name=name))
        asyncio.run(capture._flush())
        assert (len(sink.kept), sink.calls) == (kept, calls)
        assert (capture.written, capture.failed) == (kept, 10 - kept)


def test_stopping_waits_for_the_batch_that_is_being_written():
    class Slow:
        kept, at_once = 0, 0

        def write(self, events):
            self.at_once += 1
            assert self.at_once == 1
            time.sleep(0.2)
            self.kept += len(events)
            self.at_once -= 1

    async def day(sink):
        capture = Capture(sink, 1000)
        await capture.start()
        capture.put(event := waiting())
        await asyncio.sleep(0.05)
        assert capture.stats()["waiting"] == 1  # it isn't safe yet
        for _ in range(150):
            capture.put(event)
        await capture.stop()
        return capture

    sink = Slow()
    capture = asyncio.run(day(sink))
    assert (sink.kept, capture.written, capture.failed) == (151, 151, 0)


def test_other_work_waits_for_what_has_just_happened_and_never_runs_beside_it():
    done, at_once = [], []

    def work(name):
        at_once.append(name)
        assert len(at_once) == 1
        time.sleep(0.05)
        done.append(at_once.pop())
        return name

    async def day():
        sink = InTwoSteps(lambda: work("live"))
        capture = Capture(sink, 1000)
        await capture.start()
        live = waiting(1)
        first = asyncio.create_task(capture.in_between(lambda: work("first"), 0.01))  # it has begun by then
        await asyncio.sleep(0)
        late = asyncio.create_task(capture.in_between(lambda: work("late"), 0.02))
        second = asyncio.create_task(capture.in_between(lambda: work("second"), 5))
        await asyncio.sleep(0.02)
        capture.put(live)
        capture.put(live)
        await asyncio.sleep(0.01)
        assert len(sink.counts) == 2 and not done  # that they happened is stored at once
        assert (await first, await second) == ("first", "second")
        with pytest.raises(TimeoutError):
            await late
        with pytest.raises(ZeroDivisionError):
            await capture.in_between(lambda: 1 / 0, 5)
        capture.put(live)
        last = asyncio.create_task(capture.in_between(lambda: work("last"), 5))
        await asyncio.sleep(0)
        await capture.stop()
        with pytest.raises(TimeoutError):
            await last

    asyncio.run(day())
    assert done == ["first", "live", "live", "second", "live"]


def test_other_work_can_run_out_of_time_at_any_moment_and_the_recorder_goes_on():
    async def day():
        sink = MemorySink()
        capture = Capture(sink, 1000)
        await capture.start()
        ran, gave_up = [], 0
        for n in range(400):
            capture.put(waiting())
            try:
                await capture.in_between(lambda n=n: ran.append(n), (n % 20) / 20_000)
            except TimeoutError:
                gave_up += 1
        assert await capture.in_between(lambda: "still here", 5) == "still here"
        await capture.stop()
        assert len(sink.events) == 400 and len(ran) + gave_up == 400

    asyncio.run(day())


def test_a_long_text_keeps_its_counts_only(recorded, upstream, make_gateway):
    upstream.state.playing = next(r for r in recorded if r["id"] == "openai/gpt-oss-20b:plain")
    sink = MemorySink()
    headers = {"Authorization": f"Bearer {KEY}", "X-Distill-Capture": "content", "X-Distill-User": "u"}
    headers |= {"X-Distill-Conversation": "c", "X-Distill-Sources": "none"}
    with TestClient(make_gateway(sink)) as c:
        for size in (1_000, 100_000):
            body = {"messages": [{"role": "user", "content": "x" * size}]}
            assert c.post("/v1/chat/completions", json=body, headers=headers).status_code == 200
    short, long = sink.events
    assert short.keep is Keep.CONTENT and short.request_body and short.response_body
    assert long.keep is Keep.METADATA and long.request_body is None and long.response_body is None and long.usage_tail


def test_raw_text_and_ids_reach_the_sink_only_for_content(recorded, upstream, make_gateway):
    sink = MemorySink()
    upstream.state.playing = recorded[0]
    body = recorded[0]["request"].encode()
    auth = {"Authorization": f"Bearer {KEY}"}
    with serve(make_gateway(sink)) as url:
        for extra in (FULL, {**FULL, "x-distill-capture": "metadata"}, {**FULL, "x-distill-capture": "off"}):
            httpx.post(f"{url}/v1/chat/completions", content=body, headers=auth | extra)
    kept, metadata = sink.events
    assert (kept.request_body, kept.response_body) == (body, recorded[0]["reply"]["body"].encode())
    assert (metadata.keep, metadata.request_body, metadata.response_body) == (Keep.METADATA, None, None)
    assert "asha" not in repr(kept.links)


@pytest.mark.parametrize(
    ("last", "said"),
    [(b'"content":"Yes"', True), (b'"tool_calls":[{"arguments":"{"}]', True), (b'"content":null', False)],
)
def test_the_first_word_is_neither_a_sign_of_life_nor_a_thought(make_gateway, last, said):
    api = FastAPI()
    before = b': ping\n\ndata: {"delta":{"role":"assistant","content":""}}\n\ndata: {"delta":{"reasoning":"Hm"}}\n\n'

    @api.post("/v1/chat/completions")
    async def reply():
        async def chunks():
            yield before
            await asyncio.sleep(0.2)
            yield b'data: {"delta":{' + last[:12]  # cut in the middle of the name
            await asyncio.sleep(0.05)
            yield last[12:] + b"}}\n\ndata: [DONE]\n\n"

        return StreamingResponse(chunks(), headers={"content-type": "text/event-stream"})

    sink = MemorySink()
    with serve(api) as provider, serve(make_gateway(sink, base_url=f"{provider}/v1", keep=Keep.METADATA)) as url:
        got = httpx.post(f"{url}/v1/chat/completions", json={}, headers={"Authorization": f"Bearer {KEY}"})
    assert got.content.startswith(before)
    (event,) = sink.events
    assert (event.first_word_ms is not None) is said
    if said:
        assert event.first_byte_ms + 100 < event.first_word_ms <= event.total_ms


def test_settings_name_keys_and_never_show_them():
    env = {
        "DISTILL_APPS": '[{"tenant":"documind","name":"web","key_env":"K","upstream":"groq","upstream_key_env":"G"}]',
        "K": "dk_1",
        "G": "gsk_secret",
        "DISTILL_CODE_KEY": "c" * 40,
    }
    settings = from_env(env)
    found = settings.app_for("Bearer dk_1")
    assert found and found.base_url == "https://api.groq.com/openai/v1" and found.keep is Keep.METADATA
    assert settings.app_for("Bearer dk_2") is None and settings.app_for(None) is None
    assert "gsk_secret" not in repr(settings) and "c" * 40 not in repr(settings)
    with pytest.raises(ValueError, match="G is not set"):
        from_env(env | {"G": ""})


def test_long_records_leave_the_oldest_behind_and_go_out_in_small_batches():
    batches = []

    def write(events):
        batches.append([(e.request_id, bool(e.response_body)) for e in events])

    capture = Capture(SimpleNamespace(write=write), 100, 30_000_000)
    for name in "abcdefg":
        capture.put(waiting(6_000_000, name=name))
    assert (capture.texts_dropped, capture._waiting) == (2, 30_000_000)
    assert capture.lift(15_000_000) and not capture.lift(1)  # replies that come in may take half of the room
    capture.put(waiting(6_000_000, name="h"))
    assert (capture.texts_dropped, capture._waiting) == (6, 12_000_000)
    capture.put_down(15_000_000)
    capture.put(waiting(6_000_000, name="i"))
    asyncio.run(capture.stop())
    assert batches == [[*((n, False) for n in "abcdef"), ("g", True), ("h", True)], [("i", True)]]
    assert (capture.dropped, capture._waiting, capture._coming) == (0, 0, 0)


def test_no_call_waits_for_the_text_of_another():
    async def day():
        go = threading.Event()
        sink = InTwoSteps(lambda: go.wait(10))
        capture = Capture(sink, 50)
        await capture.start()
        capture.put(waiting(5, "first"))
        await until(lambda: capture.stats()["texts_waiting"])
        for n in range(200):
            capture.put(waiting(n % 2, str(n)))
            await asyncio.sleep(0.001)
        await until(lambda: capture.written == 201)
        assert len(sink.counts) == 201 and capture.dropped == 0 and sink.texts == []
        # there is room for 50 texts beside the one in hand: the last ones, as the oldest go first
        assert (capture.texts_dropped, capture.stats()["texts_waiting"], capture._waiting) == (50, 51, 55)
        go.set()
        await capture.stop()
        assert sink.texts == ["first", *map(str, range(101, 200, 2))]
        assert (capture.stats()["texts_done"], capture._waiting) == (51, 0)

    asyncio.run(day())


def test_a_stop_writes_all_counts_and_only_the_texts_there_is_time_for(caplog):
    async def day():
        sink = InTwoSteps(lambda: time.sleep(0.1))
        capture = Capture(sink, 1000)
        await capture.start()
        for n in range(300):
            capture.put(waiting(1, str(n)))
        await capture.stop(texts_s=0.35)
        return sink

    sink = asyncio.run(day())
    assert len(sink.counts) == 300 and 2 <= len(sink.texts) <= 5
    assert "texts were not scrubbed before the end" in caplog.text


def test_a_text_the_store_can_not_take_costs_only_itself():
    def third():
        count.append(1)
        if len(count) == 3:
            raise OSError("Asha")

    async def day(sink):
        capture = Capture(sink, 100)
        for n in range(5):
            capture.put(waiting(1, str(n)))
        await capture.stop()
        assert (capture.written, capture.failed, capture.texts, capture.texts_dropped) == (5, 0, 4, 1)
        assert capture._waiting == 0

    count, sink = [], InTwoSteps(third)
    asyncio.run(day(sink))
    assert sink.texts == ["0", "1", "3", "4"]
