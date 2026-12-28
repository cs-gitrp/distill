"""The live model is asked the cases it must get right. A wrong one stops it; a server that is away does not pass."""

import json

import httpx
import pytest
from distill_control.patrol import AGAIN_S, TOO_LONG_S, Patrol
from distill_control.rollout import Rollout, Stage
from distill_control.routing import Route, Routes
from distill_core.shapes import Shape
from distill_gateway.students import Student

KEY = ("t", "a", "rewrite")
CASES = [
    {"id": k, "prompt": [{"role": "user", "content": k}], "has": [[k]], "hasnt": []} for k in ("pets", "rent", "keys")
]


class World:
    def __init__(self, stage=Stage.CANARY, shape=None):
        self.now, self.asked, self.served, self.said = 1000.0, [], ["rewrite-abc"], []
        self.answer = lambda k: httpx.Response(200, json=said(f"What about {k}?"))
        self.rollout = Rollout("rewrite", "rewrite-abc", "card", has_cases=True)
        if stage is Stage.CANARY:
            self.rollout.start(0.0, "card")
        student = Student("rewrite-abc", "http://s/v1", "rewrite-abc", "k", add={"thinking": False}, shape=shape)
        self.routes = Routes({KEY: Route(self.rollout, student, "R", {}, CASES, alert=self.said.append)})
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


def test_short_replies_are_judged_as_the_app_reads_them():
    w = World(shape=Shape((("question", "text"),)))
    w.answer = lambda k: httpx.Response(200, json={"choices": [{"message": {"content": f"What about {k}?"}}]})
    assert w.round() is Stage.CANARY and w.rollout.checked == 1000.0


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


def test_a_slip_about_something_nobody_can_put_right_is_one_too_many(monkeypatch):
    monkeypatch.setitem(CASES[1], "touches", ["money"])
    w = World()
    w.answer = lambda k: httpx.Response(200, json=said("no" if k == "rent" and w.asked.count("rent") == 1 else k + "?"))
    assert w.round() is Stage.ROLLED_BACK and w.asked.count("rent") == 1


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


def test_other_weights_end_the_rollout_at_the_second_look():
    """The server answers to any name, quickly and readably, so no other rule would ever see it."""
    w = World()
    assert w.round() is Stage.CANARY
    w.served = ["rewrite-old"]
    assert w.round(30) is Stage.CANARY  # long before the cases are due again; it may be starting up
    assert w.round(30) is Stage.ROLLED_BACK and "other weights" in w.rollout.history[-1].why
    assert w.asked == ["pets", "rent", "keys"]


def test_a_server_that_answers_nonsense_does_not_keep_the_others_from_being_looked_at():
    first, second = World(), World()
    second.answer = lambda k: httpx.Response(200, json=said("What about it?"))
    odd = httpx.Response(200, content=b"[" * 200_000)
    route = next(iter(first.routes.live().values()))
    both = Routes({("t", "a", "odd"): route, KEY: next(iter(second.routes.live().values()))})
    asked = iter([odd])
    http = httpx.Client(transport=httpx.MockTransport(lambda r: next(asked, None) or second.reply(r)))
    Patrol(both, http).round(lambda: 1000.0)
    assert first.rollout.stage is Stage.CANARY and first.rollout.checked is None
    assert second.rollout.stage is Stage.ROLLED_BACK


def test_one_look_at_a_server_that_is_changing_over_ends_nothing():
    w = World()
    for served in (["rewrite-old"], ["rewrite-abc"], ["rewrite-old"], ["rewrite-abc"]):
        w.served = served
        assert w.round(30) is Stage.CANARY


@pytest.mark.parametrize("served", [None, "nonsense"])
def test_a_server_that_does_not_say_what_it_has_is_only_unchecked(served):
    w = World()
    w.reply = lambda request: httpx.Response(503) if served is None else httpx.Response(200, json=["?"])
    w.patrol = Patrol(w.routes, httpx.Client(transport=httpx.MockTransport(w.reply)))
    assert [w.round(30) for _ in range(3)] == [Stage.CANARY] * 3 and w.rollout.checked is None


def test_people_are_told_once_when_nobody_could_check_for_hours():
    w = World()
    w.round()
    w.answer = away
    for _ in range(int(TOO_LONG_S / 1800) - 1):
        w.round(1800)
    assert w.said == []
    w.round(1800)
    w.round(1800)
    assert len(w.said) == 1 and "3 hours" in w.said[0] and w.rollout.stage is Stage.CANARY
    w.answer = lambda k: httpx.Response(200, json=said(k))
    w.round(1800)
    w.answer = away
    w.round(AGAIN_S)
    w.round(TOO_LONG_S)
    assert len(w.said) == 2
