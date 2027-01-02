"""The sabotage drill in one process: a broken student is let in, noticed, and gone, and nobody gets a bad answer."""

import json
import random
import time
from dataclasses import replace

import httpx
import pytest
from distill_control import routing
from distill_control.rollout import Limits, Rollout, Stage
from distill_control.routing import Route, Routes
from distill_core.alike import Usual
from distill_core.events import Keep
from distill_gateway.app import create_app
from distill_gateway.config import App, Settings, key_digest
from distill_gateway.students import Ask, Student
from fastapi.testclient import TestClient

CARD = "sha256:card"
SETTINGS = Settings({key_digest("dk"): App("t", "a", "http://up/v1", "k", Keep.METADATA)}, b"k" * 32)


class World:
    def __init__(self, broken=0.0, seed=1, stage=Stage.CANARY, steps=(1.0,), wrong=False, second=None):
        self.rng, self.broken, self.wrong = random.Random(seed), broken, wrong
        self.rollout = Rollout("rewrite", "s1", CARD, Limits(least_s=0), steps, second=second or {})
        if stage is Stage.CANARY:
            self.rollout.start(0.0, CARD)
        student = Student("s1", "http://student/v1", "tiny")
        reads = {"question": {"text": [3, 400]}}
        routes = Routes({("t", "a", "rewrite"): Route(self.rollout, student, "Rewrite", reads)})
        self.routes = routes
        http = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: self.model(request)))
        self.client = TestClient(create_app(SETTINGS, None, http, router=routes))

    async def model(self, request):
        text = '{"question": "what is owed?"}'
        if request.url.host == "student" and self.rng.random() < self.broken:
            text = "Sure! Here is your question: what is owed?"
        if request.url.host == "student" and self.wrong:
            text = '{"question": "how is the weather in Pune?"}'
        body = json.dumps({"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}).encode()

        async def chunks():
            yield body

        return httpx.Response(200, headers={"content-type": "application/json"}, content=chunks())

    def ask(self, n, task="rewrite", messages=({"role": "user", "content": "Rewrite this: why?"},)):
        headers = {"Authorization": "Bearer dk", "X-Distill-Task": task, "X-Distill-Conversation": f"c{n}"}
        r = self.client.post("/v1/chat/completions", headers=headers, json={"model": "big", "messages": messages})
        return r.headers["X-Distill-Route"], r.json()["choices"][0]["message"]["content"]


@pytest.mark.parametrize("broken", [0.05, 0.10, 0.20])
def test_a_sabotaged_student_is_sent_back_and_no_bad_answer_gets_out(broken):
    w = World(broken)
    with w.client:
        started = time.monotonic()
        for n in range(1_500):
            _, text = w.ask(n)
            assert json.loads(text)["question"]  # every single caller got something it can read
            if w.rollout.stage is Stage.ROLLED_BACK:
                break
        assert w.rollout.stage is Stage.ROLLED_BACK and "can't read" in w.rollout.history[-1].why
        assert w.ask(9_999)[0] == "original"
        assert time.monotonic() - started < 30


EXAM = {"question": Usual((0.3,) * 20 + (0.6,) * 40 + (1.0,) * 140)}  # as alike as two good models are


def test_a_model_whose_answers_read_well_and_are_wrong_is_sent_back(monkeypatch):
    """Nothing about them is slow, broken or unreadable. Only the original's own answers give it away."""
    monkeypatch.setattr(routing.random, "random", random.Random(4).random)
    w = World(wrong=True, second=EXAM)
    with w.client:
        for n in range(1_000):
            w.ask(n)
            if w.rollout.stage is Stage.ROLLED_BACK:
                break
    assert 5 * 8 < n < 200  # one answer in ten is looked at, and about eight looks are enough
    assert "answers less like the original's in “question” than before it went live" in w.rollout.history[-1].why


def test_a_good_student_is_looked_at_too_and_stays(monkeypatch):
    monkeypatch.setattr(routing.random, "random", random.Random(5).random)
    w = World(second={"question": Usual((0.9,) * 100 + (1.0,) * 100)}, steps=(0.5, 1.0))
    with w.client:
        for n in range(2_500):
            w.ask(n)
    assert w.rollout.stage is Stage.PRODUCTION and len(w.rollout._looks) > 40


def test_a_good_student_goes_all_the_way():
    w = World(steps=(0.5, 1.0))
    with w.client:
        first = [w.ask(n)[0] for n in range(300)]
        assert 90 < first.count("student:s1") < 210 and set(first) == {"student:s1", "original"}
        for n in range(700):
            w.ask(n)
    assert w.rollout.stage is Stage.PRODUCTION


def test_in_shadow_people_only_get_the_original():
    w = World(stage=Stage.SHADOW)
    with w.client:
        assert {w.ask(n)[0] for n in range(20)} == {"original"}


@pytest.mark.parametrize("stage", [Stage.SHADOW, Stage.CANARY])
def test_a_small_model_on_hold_is_asked_nothing_and_goes_on_afterwards(stage):
    w = World(stage=stage)
    asked, answer = [], w.model

    async def model(request):
        asked.append(request.url.host)
        return await answer(request)

    w.model = model
    routes = w.routes
    with w.client:
        routes.hold(("t", "a", "rewrite"), "the list can't be read")
        assert {w.ask(n)[0] for n in range(20)} == {"original"} and routes.look("t", "a")[0]["held"]
        time.sleep(0.1)
        assert set(asked) == {"up"} and w.rollout.stage is stage
        routes.hold(("t", "a", "rewrite"), None)
        if stage is Stage.CANARY:
            assert w.ask(1)[0] == "student:s1"


def test_other_tasks_are_left_alone():
    w = World()
    with w.client:
        assert w.ask(1, task="answer")[0] == "original" and w.ask(1)[0] == "student:s1"


@pytest.mark.parametrize(
    "messages",
    [
        [],
        "Rewrite",
        [None],
        [{"role": "user"}],
        [{"role": "user", "content": [{"type": "text", "text": "Rewrite this"}]}],
        [{"role": "user", "content": "Translate this question: Rewrite"}],
    ],
)
def test_another_prompt_under_the_same_name_is_left_alone(messages):
    w = World()
    with w.client:
        assert w.ask(1, messages=messages)[0] == "original"


LOOK_UP = {"type": "function", "function": {"name": "look_up", "description": "Finds a page"}}
SAYS_MORE = {"type": "function", "function": {"name": "look_up", "description": "Finds a page, or pays for it"}}
REFUND = {"type": "function", "function": {"name": "refund_order", "description": "Gives the money back"}}


@pytest.mark.parametrize(
    ("offers", "knows"),
    [
        ({}, True),
        ({"tools": None}, True),
        ({"tools": [LOOK_UP]}, True),
        ({"tools": [LOOK_UP, REFUND]}, False),
        ({"tools": [SAYS_MORE]}, False),
        ({"tools": {"refund_order": 1}}, False),
        ({"tools": [None]}, False),
        ({"functions": [LOOK_UP["function"]]}, False),
    ],
)
def test_a_tool_that_was_not_in_its_exam_goes_to_the_original(offers, knows):
    student = Student("s1", "http://student/v1", "tiny")
    route = Route(Rollout("rewrite", "s1", CARD), student, "Rewrite", {}, tools=(LOOK_UP,))
    body = {"messages": [{"role": "user", "content": "Rewrite this"}]} | offers
    assert route.covers(body) is knows
    assert replace(route, tools=None).covers(body)  # without a card it only watches


@pytest.mark.parametrize("stage", list(Stage))
def test_at_every_stage_the_plan_says_what_the_app_can_read(stage):
    """The cache keeps an answer by it, also one of the original while no student is live."""
    rollout = Rollout("rewrite", "s1", CARD, Limits(least_s=0), (1.0,))
    rollout.stage = stage
    student = Student("s1", "http://student/v1", "tiny")
    routes = Routes({("t", "a", "rewrite"): Route(rollout, student, "Rewrite", {"question": {"text": [3, 400]}})})
    app = App("t", "a", "http://up/v1", "k")
    plan = routes(Ask(app, "rewrite", "c1", {"messages": [{"role": "user", "content": "Rewrite this"}]}))
    assert plan.readable('{"question": "what is owed?"}') and not plan.readable("Sure! What is owed?")
