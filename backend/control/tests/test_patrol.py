"""The live model is asked the cases it must get right. A wrong one stops it; a server that is away does not pass."""

import json

import httpx
import pytest
from distill_control.patrol import AGAIN_S, Patrol
from distill_control.rollout import Rollout, Stage
from distill_control.routing import Route, Routes
from distill_gateway.students import Student

KEY = ("t", "a", "rewrite")
CASES = [
    {"id": k, "prompt": [{"role": "user", "content": k}], "has": [[k]], "hasnt": []} for k in ("pets", "rent", "keys")
]


class World:
    def __init__(self, stage=Stage.CANARY):
        self.now, self.asked, self.served = 1000.0, [], ["rewrite-abc"]
        self.answer = lambda k: httpx.Response(200, json=said(f"What about {k}?"))
        self.rollout = Rollout("rewrite", "rewrite-abc", "card", has_cases=True)
        if stage is Stage.CANARY:
            self.rollout.start(0.0, "card")
        student = Student("rewrite-abc", "http://s/v1", "rewrite-abc", "k", add={"thinking": False})
        self.routes = Routes({KEY: Route(self.rollout, student, "R", {}, CASES)})
        self.patrol = Patrol(self.routes, httpx.Client(transport=httpx.MockTransport(self.reply)))

    def reply(self, request):
        assert request.headers["authorization"] == "Bearer k"
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": m} for m in self.served]})
        body = json.loads(request.content)
        assert body["thinking"] is False and body["model"] == "rewrite-abc"
        self.asked.append(body["messages"][0]["content"])
        return self.answer(self.asked[-1])

    def round(self, later=0.0):
        self.now += later
        self.patrol.round(lambda: self.now)
        return self.rollout.stage


def said(question):
    return {"choices": [{"message": {"content": json.dumps({"question": question})}}]}


def test_all_cases_right_is_noted_and_asked_again_after_an_hour():
    w = World()
    assert w.round() is Stage.CANARY and w.rollout.checked == 1000.0 and w.asked == ["pets", "rent", "keys"]
    w.round(AGAIN_S - 1)
    assert len(w.asked) == 3
    w.round(1)
    assert len(w.asked) == 6


def test_a_wrong_answer_twice_rolls_back_and_says_which():
    w = World()
    w.answer = lambda k: httpx.Response(200, json=said("What about it?" if k == "rent" else k + "?"))
    assert w.round() is Stage.ROLLED_BACK and "rent" in w.rollout.history[-1].why
    n = len(w.asked)
    w.round(AGAIN_S)
    assert len(w.asked) == n  # nobody is served, so nobody is asked


def test_one_slip_is_asked_again():
    w = World()
    w.answer = lambda k: httpx.Response(200, json=said("no" if k == "rent" and w.asked.count("rent") == 1 else k + "?"))
    assert w.round() is Stage.CANARY and w.rollout.checked


def test_a_model_in_shadow_is_not_asked():
    w = World(Stage.SHADOW)
    assert w.round() is Stage.SHADOW and w.asked == []


def away(_):
    raise httpx.ConnectError("nobody there")


@pytest.mark.parametrize(
    "answer", [away, lambda k: httpx.Response(500), lambda k: httpx.Response(200, json={"choices": []})]
)
def test_no_answer_is_neither_a_pass_nor_a_failure(answer):
    w = World()
    w.answer = answer
    assert w.round() is Stage.CANARY and w.rollout.checked is None


def test_a_server_with_other_weights_does_not_pass():
    w = World()
    w.served = ["rewrite-old"]
    assert w.round() is Stage.CANARY and w.rollout.checked is None and w.asked == []
