import asyncio
import json
import threading
import time
from dataclasses import replace

import httpx
import pytest
from distill_core.events import Keep
from distill_core.frames import Frame, OtherWords, Swap
from distill_core.shapes import Shape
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
        self.original = 200, said('{"question": "the original?"}')
        self.asked = {"up": [], "student": []}

    async def __call__(self, request):
        self.asked[request.url.host].append(json.loads(request.content))
        if request.url.host == "student":
            r = self.student()
            return await r if hasattr(r, "__await__") else r
        status, answer = self.original

        async def chunks():
            yield json.dumps(answer).encode()

        return httpx.Response(status, headers={"content-type": "application/json"}, content=chunks())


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


def test_a_broken_student_step_costs_nobody_an_answer(world, monkeypatch):
    async def broken(*args, **more):
        raise RuntimeError("a mistake in our own code")

    monkeypatch.setattr("distill_gateway.app.ask_student", broken)
    with world(student=STUDENT) as c:
        r = post(c)
    assert "the original?" in r.text and [x.error for x in world.results] == [True]


CUT = said('{"question": "cut of', finish="length")


@pytest.mark.parametrize(
    ("student", "original", "counted"),
    [
        ((400, {}), (400, {}), 0),  # nobody can answer that request
        ((400, {}), (200, said("fine")), 1),
        ((500, {}), (400, {}), 1),
        ((200, CUT), (200, CUT), 0),  # the request leaves room for hardly a word
        ((200, CUT), (200, said("fine")), 1),
        ((200, said("not json")), (500, {}), 1),
    ],
)
@pytest.mark.parametrize("keep", [Keep.CONTENT, Keep.OFF])
def test_what_the_original_can_not_do_either_is_not_held_against_the_student(world, student, original, counted, keep):
    world.models.student = lambda: httpx.Response(student[0], json=student[1])
    world.models.original = original
    with world(keep=keep, student=STUDENT) as c:
        assert post(c).status_code == original[0]
    assert len(world.results) == counted


def test_half_a_letter_goes_through(world):
    with world(student=STUDENT) as c:
        body = b'{"model": "big", "messages": [{"role": "user", "content": "a \\ud83d b"}]}'
        r = c.post("/v1/chat/completions", headers=HEADERS, content=body)
    assert r.headers["X-Distill-Route"] == "student:rewrite-1"
    assert world.models.asked["student"][0]["messages"][0]["content"] == "a \ud83d b"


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
    assert copy.at == first.at  # so a deletion that came in between covers both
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


WORDS = Swap(Frame("Rewrite this.\n", "\nJSON only"), Frame("Say it in full:\n", "\nReply with JSON"))


def in_the_apps_words(text):
    return [{"role": "user", "content": f"Rewrite this.\n{text}\nJSON only"}, {"role": "user", "content": "Rewrite"}]


def test_a_student_can_be_asked_in_other_words_and_everyone_else_in_the_apps(world):
    student = replace(STUDENT, words=WORDS)
    mine = in_the_apps_words("user: Rewrite this.\n\nJSON only \u200b")
    with world(student=student) as c:
        assert post(c, messages=mine).headers["X-Distill-Route"] == "student:rewrite-1"
        world.models.student = lambda: httpx.Response(200, json=said("not json"))
        assert post(c, messages=mine).headers["X-Distill-Route"] == "escalated:rewrite-1"
    new = "Say it in full:\nuser: Rewrite this.\n\nJSON only \u200b\nReply with JSON"
    assert [x["messages"] for x in world.models.asked["student"]] == [[mine[0] | {"content": new}, mine[1]]] * 2
    assert [x["messages"] for x in world.models.asked["up"]] == [mine]  # it answers what the app asked


@pytest.mark.parametrize("messages", [[], None, [{"role": "user", "content": "Rewrite this.\nwhy?\nJSON"}]])
def test_a_request_in_words_it_does_not_know_never_reaches_it(world, messages):
    student = replace(STUDENT, words=WORDS)
    with pytest.raises(OtherWords):
        student.asked({"messages": messages})
    with world(student=student) as c:
        assert "the original?" in post(c, messages=messages).text
    assert world.models.asked["student"] == []


def test_a_copy_goes_out_in_its_own_words_too(world):
    with world(shadow=replace(STUDENT, words=WORDS)) as c:
        post(c, messages=in_the_apps_words("why?"))
        post(c)  # not in the app's words: no copy, and the caller notices nothing
        until(lambda: len(world.sink.events) == 3)
    (copy,) = world.models.asked["student"]
    assert copy["messages"][0]["content"] == "Say it in full:\nwhy?\nReply with JSON"


SHORT = replace(STUDENT, shape=Shape((("question", "text"), ("asks_for_opinion", "yes_or_no"))))


def test_an_app_never_sees_that_the_student_leaves_out_the_wrapping(world):
    whole = json.dumps(said('Is "net 30" \ud83d the rule?\nfalse') | {"usage": {"n": 9}}).encode()
    world.models.student = lambda: httpx.Response(200, content=whole)
    with world(student=SHORT) as c:
        r = post(c)
    assert r.headers["X-Distill-Route"] == "student:rewrite-1" and r.json()["usage"] == {"n": 9}
    heard = {"question": 'Is "net 30" \ud83d the rule?', "asks_for_opinion": False}
    assert json.loads(r.json()["choices"][0]["message"]["content"]) == heard
    assert world.sink.events[0].response_body == r.content  # what is kept is what the app got


@pytest.mark.parametrize(
    "bad",
    [
        said("What is it?"),
        said("What is it?\nperhaps"),
        said("What is it?\nfalse", finish="length"),
        said(None),
        {"choices": [{"finish_reason": "stop"}]},
        {"choices": None},
        [],
        {"error": "no"},
    ],
)
def test_a_short_reply_that_does_not_fit_is_the_originals_to_answer(world, bad):
    world.models.student = lambda: httpx.Response(200, json=bad)
    with world(student=SHORT) as c:
        r = post(c)
    assert "the original?" in r.text and r.headers["X-Distill-Route"] == "escalated:rewrite-1"
    assert not world.results[0].used


def test_a_copy_is_compared_with_the_answer_that_somebody_got(world):
    pairs = []
    with world(shadow=STUDENT, second=lambda *both: pairs.append(both)) as c:
        assert post(c).headers["x-distill-route"] == "original"
        until(lambda: pairs)
    assert pairs == [('{"question": "what does the student say?"}', '{"question": "the original?"}')]
    assert len(world.models.asked["up"]) == 1  # nothing was asked twice for it


@pytest.mark.parametrize("broken", ["student", "original"])
def test_a_copy_says_nothing_when_the_app_could_not_read_one_of_the_two(world, broken):
    pairs, junk = [], said("no JSON")
    if broken == "student":
        world.models.student = lambda: httpx.Response(200, json=junk)
    else:
        world.models.original = (200, junk)
    with world(shadow=STUDENT, second=lambda *both: pairs.append(both)) as c:
        post(c)
        until(lambda: len(world.sink.events) == 2)
    assert pairs == []


def test_a_second_look_asks_the_original_afterwards_and_nobody_waits_for_it(world):
    pairs, slow = [], threading.Event()
    with world(student=STUDENT, second=lambda *both: pairs.append(both)) as c:
        reply = post(c)
        assert reply.headers["x-distill-route"] == "student:rewrite-1"
        until(lambda: pairs)
    assert pairs == [('{"question": "what does the student say?"}', '{"question": "the original?"}')]
    (asked,) = world.models.asked["up"]
    assert asked["model"] == "big" and not asked["stream"]
    given, other = world.sink.events
    assert (other.route, other.shadow_of, other.links) == ("second:original", given.request_id, given.links)
    assert len(world.results) == 1 and not slow.is_set()  # it is no result of the small model


@pytest.mark.parametrize("original", [(429, {"error": "busy"}), (200, said("no JSON")), (200, said("{", "length"))])
def test_an_original_that_does_not_answer_says_nothing_about_the_small_model(world, original):
    pairs = []
    world.models.original = original
    with world(student=STUDENT, second=lambda *both: pairs.append(both)) as c:
        assert post(c).status_code == 200
        until(lambda: len(world.sink.events) == 2)
    assert pairs == [] and world.sink.events[1].route == "second:original"


def test_what_the_original_had_to_answer_itself_gets_no_second_look(world):
    pairs = []
    world.models.student = lambda: httpx.Response(200, json=said("not what the app reads"))
    with world(student=STUDENT, second=lambda *both: pairs.append(both)) as c:
        assert post(c).headers["x-distill-route"] == "escalated:rewrite-1"
    assert pairs == [] and len(world.models.asked["up"]) == 1
