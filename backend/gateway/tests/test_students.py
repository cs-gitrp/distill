import asyncio
import json
import threading
import time

import httpx
import pytest
from distill_core.events import Keep
from distill_gateway import students
from distill_gateway.app import create_app
from distill_gateway.config import App, Settings, key_digest
from distill_gateway.students import Plan, Student
from fastapi.testclient import TestClient

STUDENT = Student("rewrite-1", "http://student/v1", "tiny", timeout_s=0.3)
HEADERS = {
    "Authorization": "Bearer dk", "X-Distill-Capture": "content", "X-Distill-User": "u", "X-Distill-Task": "rewrite",
    "X-Distill-Conversation": "c", "X-Distill-Sources": "d",
}  # fmt: skip


def said(text, finish="stop"):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": finish}]}


class Models:
    """The original and the student behind one fake network."""

    def __init__(self):
        self.student = lambda: httpx.Response(200, json=said('{"question": "what does the student say?"}'))
        self.asked = {"up": [], "student": []}

    async def __call__(self, request):
        self.asked[request.url.host].append(json.loads(request.content))
        if request.url.host == "student":
            r = self.student()
            return await r if hasattr(r, "__await__") else r
        body = json.dumps(said('{"question": "the original?"}')).encode()

        async def chunks():
            yield body

        return httpx.Response(200, headers={"content-type": "application/json"}, content=chunks())


class Sink:
    def __init__(self):
        self.events = []

    def write(self, events):
        self.events += events


@pytest.fixture
def world():
    models, sink, results = Models(), Sink(), []

    def is_json(text):
        return "question" in json.loads(text)

    def client(keep=Keep.CONTENT, **plan):
        settings = Settings({key_digest("dk"): App("t", "a", "http://up/v1", "k", keep)}, b"k" * 32)
        http = httpx.AsyncClient(transport=httpx.MockTransport(models))
        made = Plan(readable=is_json, seen=results.append, **plan)
        return TestClient(create_app(settings, sink, http, router=lambda ask: made))

    client.models, client.sink, client.results = models, sink, results
    return client


def post(client, **more):
    body = {"model": "big", "reasoning_effort": "low", "messages": [{"role": "user", "content": "and then?"}]}
    return client.post("/v1/chat/completions", headers=HEADERS, json=body | more)


def until(done, seconds=5):
    end = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def test_the_student_answers_and_the_original_is_not_asked(world):
    with world(student=STUDENT) as c:
        r = post(c)
    assert "student say" in r.text and r.headers["X-Distill-Route"] == "student:rewrite-1"
    assert world.models.asked["up"] == []
    sent = world.models.asked["student"][0]
    assert sent["model"] == "tiny" and "reasoning_effort" not in sent
    (event,) = world.sink.events
    assert (event.route, event.model, event.task, event.shadow_of) == ("student:rewrite-1", "big", "rewrite", None)
    assert world.results[0].used and not world.results[0].shadow


async def slow():
    await asyncio.sleep(2)
    return httpx.Response(200, json=said('{"question": "late"}'))


def refuse():
    raise httpx.ConnectError("nobody there")


@pytest.mark.parametrize(
    "bad",
    [
        lambda: httpx.Response(200, json=said("not json")),
        lambda: httpx.Response(200, json=said('{"question": "cut of', finish="length")),
        lambda: httpx.Response(200, content=b"<html>"),
        lambda: httpx.Response(200, json={"choices": []}),
        lambda: httpx.Response(500, json={}),
        slow,
        refuse,
    ],
    ids=["wrong shape", "cut off", "not json at all", "empty", "server error", "slow", "down"],
)
def test_whatever_the_student_does_wrong_the_original_answers(world, bad):
    world.models.student = bad
    with world(student=STUDENT) as c:
        r = post(c)
    assert r.status_code == 200 and "the original?" in r.text
    assert r.headers["X-Distill-Route"] == "escalated:rewrite-1"
    assert not world.results[0].used and world.sink.events[-1].route == "escalated:rewrite-1"


def test_a_streamed_request_and_an_opt_out_go_to_the_original(world):
    with world(student=STUDENT) as c:
        assert post(c, stream=True).headers["X-Distill-Route"] == "original"
        c.headers["X-Distill-Route"] = "original"
        assert post(c).headers["X-Distill-Route"] == "original"
    assert world.models.asked["student"] == []


def test_counting_that_fails_costs_nobody_an_answer(world):
    world_plan = Plan(student=STUDENT, seen=lambda _: 1 / 0)
    settings = Settings({key_digest("dk"): App("t", "a", "http://up/v1", "k", Keep.CONTENT)}, b"k" * 32)
    http = httpx.AsyncClient(transport=httpx.MockTransport(world.models))
    with TestClient(create_app(settings, world.sink, http, router=lambda ask: world_plan)) as c:
        assert "student say" in post(c).text


def test_a_shadow_copy_changes_nothing_for_the_caller(world):
    held = threading.Event()

    async def when_told():
        while not held.is_set():  # noqa: ASYNC110 (set from the test's own thread)
            await asyncio.sleep(0.01)
        return httpx.Response(200, json=said('{"question": "copy"}'))

    world.models.student = when_told
    patient = Student("rewrite-1", "http://student/v1", "tiny", timeout_s=5)
    with world(shadow=patient) as c:
        r = post(c)  # comes back although the student is still busy
        assert "the original?" in r.text and r.headers["X-Distill-Route"] == "original" and world.results == []
        held.set()
        until(lambda: len(world.sink.events) == 2)
    first, copy = world.sink.events
    assert copy.shadow_of == first.request_id and copy.route == "shadow:rewrite-1" and copy.links == first.links
    assert world.results[0].shadow and b"copy" in copy.response_body


def test_no_copy_is_made_when_text_may_not_be_kept(world):
    with world(keep=Keep.METADATA, shadow=STUDENT) as c:
        post(c)
        until(lambda: world.sink.events)
        time.sleep(0.05)
    assert world.models.asked["student"] == []


def test_a_slow_student_does_not_pile_up_copies(world, monkeypatch):
    monkeypatch.setattr(students, "MAX_SHADOWS", 2)
    world.models.student = slow
    patient = Student("rewrite-1", "http://student/v1", "tiny", timeout_s=5)
    with world(shadow=patient) as c:
        for _ in range(5):
            assert post(c).status_code == 200
        assert c.get("/v1/health").json()["shadows_skipped"] == 3
