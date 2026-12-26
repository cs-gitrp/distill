"""A model whose calls have changed: something it has never seen sends everybody back to the original, a slow change
asks for a new ladder run once, and nothing it can't see is called fine. All traffic is made up
(tools/drift_traffic.py)."""

import json
import logging
import shutil
from functools import cache

import httpx
import pytest
from distill_control import drift
from distill_control.apart import Apart
from distill_control.drift import Drift, jobs
from distill_control.rollout import Rollout, Stage
from distill_control.routing import Route, Routes
from distill_control.server import build
from distill_control.slices import Slice
from distill_core import clock
from distill_core.events import CaptureEvent, Keep, Links
from distill_core.store import DAY, Scrubbed, TraceStore
from distill_evals.ledger import append, problems, read
from distill_gateway.config import App, Settings, key_digest
from distill_gateway.students import Student
from distill_learning.scrub import Scrubber
from drift_traffic import MODEL, Plan, Traffic
from fastapi.testclient import TestClient

DAYS = 9  # that the model learnt from
READS = {"label": {"text": [1, 40]}}


class Inside:
    """The helper's work, done in this process."""

    def __init__(self):
        self._jobs = jobs()

    def do(self, job, *args):
        return self._jobs[job](*args)

    def close(self):
        pass


@cache
def recorded(folder, plan, text):
    """A store with everything of one slice up to now. Writing one takes seconds, so tests share them."""
    t, now, path = Traffic(plan), clock.now(), folder / f"{abs(hash((plan, text)))}.duckdb"
    until = now - plan.days * DAY
    span, shift = (t.until - DAYS * DAY, t.until + plan.days * DAY), until - t.until
    store = TraceStore(path, plain if text else None)
    store.write([event(t, t.asked(row), shift) for row in t.between(*span)[0]])
    store._db.executemany(
        "INSERT OR REPLACE INTO outcomes VALUES ('t', 'web', ?, 'success', ?, ?)",
        [
            [run, value, at + shift]
            for run, value, at in {o.who: (o.who, str(o.value), o.at) for o in t.told(*span)}.values()
        ],
    )
    store.close()
    return t, now, path


def plain(run, request, reply):  # there is nobody real in it, and the real scrubber takes its time
    return Scrubbed("", request.decode(), ()), Scrubbed("", reply.decode(), ())


def event(t, row, shift):
    return CaptureEvent(
        request_id=row["id"], tenant="t", app="web", at=row["at"] + shift, endpoint="chat/completions", model="big",
        route=row["route"], status=200, streamed=False, completed=True, total_ms=1.0, upstream_ms=1.0,
        overhead_ms=0.1, first_byte_ms=1.0, keep=Keep.CONTENT, run_id=row["run"], task=t.app["task"],
        links=Links(row["person"], row["conversation"], ()), request_body=row["request"].encode(), response_body=b"{}",
    )  # fmt: skip


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return tmp_path_factory.mktemp("recorded")


@pytest.fixture
def world(tmp_path, folder):
    return lambda plan, **how: World(tmp_path, folder, plan, **how)


class World:
    """One slice that has been live for two days, and everything recorded of it."""

    def __init__(self, path, folder, plan, text=True, helper=Inside, stage=Stage.PRODUCTION):
        self.t, self.now, store = recorded(folder, plan, text)
        t = self.t
        shutil.copy(store, path / "t.duckdb")
        self.until = self.now - plan.days * DAY
        self.path, self.said, self.helpers, self.ledger = path, [], [], path / "ledger.jsonl"
        self.scrub = plain if text else None
        student = Student(MODEL, "http://small/v1", MODEL)
        names = {"tenant": "t", "app": "web", "task": t.app["task"], "opening": t.cut.opening, "ending": t.cut.ending}
        learnt = (self.until - DAYS * DAY, self.until)
        self.slice = Slice(**names, reads=READS, student=student, card="sha256:card", learnt=learnt)
        self.rollout = Rollout(self.slice.name, MODEL, "sha256:card")
        if stage is Stage.PRODUCTION:
            self.rollout.start(self.until, "sha256:card")
            self.rollout.stage = Stage.PRODUCTION
        self.routes = Routes({self.slice.key: Route(self.rollout, student, t.cut.opening, READS, ending=t.cut.ending)})

        def make():
            self.helpers.append(helper())
            return self.helpers[-1]

        self.make = make

    def watch(self, store):
        self.drift = Drift([self.slice], self.routes, store, self.ledger, lambda *a: self.said.append(a), self.make)
        return self.drift

    def round(self, times=1, later=0.0):
        store = TraceStore(self.path / "t.duckdb", self.scrub)
        try:
            d = self.watch(store)
            for n in range(times):
                d.round(lambda n=n: self.now + n * later)
        finally:
            store.close()
        return d.last.get(self.slice.name)

    @property
    def wanted(self):
        return [e for e in read(self.ledger) if e.body.get("trigger") == "drift"]


def plan(drift=None, size=1.0, **changes):
    values = {"half": "practice", "seed": 3, "people": 60, "app": 2, "days": 2, "drift": drift, "size": size}
    return Plan(**(values | {"calm": True, "small_from": 0.0} | changes))


def test_something_never_seen_sends_everybody_back_to_the_original(tmp_path, world):
    """Through the gateway: the small model answers, the app starts to offer a tool, and the original answers again."""
    w = world(plan("new_tool"))
    asked = []

    def models(request):
        asked.append(request.url.host)
        text = json.dumps({"label": "money"})
        body = {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}

        async def chunks():
            yield json.dumps(body).encode()

        return httpx.Response(200, headers={"content-type": "application/json"}, content=chunks())

    settings = Settings({key_digest("dk"): App("t", "web", "http://big/v1", "k", Keep.CONTENT)}, b"k" * 32)
    client = httpx.AsyncClient(transport=httpx.MockTransport(models))
    api = build(settings, str(tmp_path / "t.duckdb"), lambda text: [], client, routes=w.routes, watch=w.watch)
    body = json.loads(w.t.asked(w.t.rows[-1])["request"])
    with TestClient(api) as c:

        def ask():
            headers = {"Authorization": "Bearer dk", "X-Distill-Task": w.slice.task}
            r = c.post("/v1/chat/completions", headers=headers, json=body)
            return r.headers["x-distill-route"]

        assert ask() == f"student:{MODEL}" and asked == ["small"]
        w.drift.round()
        assert ask() == "original" and asked == ["small", "big"]
    assert w.rollout.stage is Stage.ROLLED_BACK
    assert "'look_up_customer'. The model has never seen it" in w.rollout.history[-1].why
    (entry,) = w.wanted  # and the slice needs a new model
    assert (entry.body["verdict"], entry.body["checks"]) == ("hard", ["tools"])
    assert w.said == []  # the rollback has told people already


def test_a_change_asks_for_one_ladder_run_however_often_it_is_seen(world):
    w = world(plan("topic", 0.6))
    assert w.round(times=3, later=3600).verdict == "soft"
    assert w.round().verdict == "soft"  # after a restart: what was asked for is in the ledger
    (entry,) = w.wanted
    assert problems(read(w.ledger)) == []
    body = entry.body
    assert (body["slice"], body["app"], body["model"]) == ("t/sort", "web", MODEL)
    assert body["checks"] == ["words"] and body["found"][0]["people"][1] >= 20
    assert "write about things the model has rarely seen" in body["why"]
    assert w.rollout.stage is Stage.PRODUCTION  # and nothing else happens by itself
    assert len(w.said) == 1 and "time for a new ladder run" in w.said[0][1]


@pytest.mark.parametrize(
    ("before", "again"),
    [
        ({"checks": ["length"]}, True),
        ({"checks": ["length", "words"], "looked_at": -27}, False),
        ({"looked_at": -29}, True),
        ({"model": "another-one"}, True),
        ({"trigger": "disagreement"}, True),
        ({"checks": None, "looked_at": None}, True),
    ],
    ids=["another check", "4 weeks aren't over", "nobody did it", "another model", "another reason", "by hand"],
)
def test_what_was_asked_for_already(tmp_path, world, before, again):
    w = world(plan("topic", 0.6))
    asked = {
        "decision": "a run",
        "why": "it changed",
        "trigger": "drift",
        "slice": "t/sort",
        "app": "web",
        "model": MODEL,
    } | before
    asked = {"checks": ["words"]} | asked
    if (days := before.get("looked_at", -1)) is not None:
        asked["looked_at"] = w.now + days * DAY
    append(w.ledger, "decision", asked)
    w.round()
    assert len(read(w.ledger)) == 1 + again


def test_what_people_wrote_is_in_no_ledger_alert_or_log(world, caplog):
    caplog.set_level(logging.DEBUG)
    w = world(plan("topic", 0.6))
    w.round()
    out = w.ledger.read_text(encoding="utf-8") + str(w.said) + caplog.text
    things = [n for topic in w.t.texts["new_topics"].values() for names in topic.values() for n in names]
    assert w.wanted and not [n for n in things if n.removeprefix("the ") in out]


def test_a_quiet_slice_is_left_alone(world):
    w = world(plan(people=150))
    report = w.round(times=2)
    assert report.verdict == "ok", report
    assert w.wanted == [] and w.said == [] and w.rollout.stage is Stage.PRODUCTION


def test_without_text_nobody_can_tell_and_people_hear_of_it_after_a_week(world):
    w = world(plan("new_tool"), text=False)
    report = w.round()
    assert report.verdict == "can't tell"
    assert {f.check: f.answer for f in report.findings}["tools"] == "can't tell"
    assert w.said == [] and w.rollout.stage is Stage.PRODUCTION
    w.round(times=10, later=DAY)
    (said,) = w.said
    assert "nobody could tell" in said[1] and "Only counts are kept" in said[1]
    assert w.wanted == []


def test_when_most_calls_lose_their_text_the_rest_do_not_speak_for_them(tmp_path, world):
    w = world(plan(people=90))
    with TraceStore(tmp_path / "t.duckdb")._db as db:
        db.execute(
            "DELETE FROM texts WHERE request_id IN (SELECT request_id FROM requests WHERE started_at > ? "
            "AND hash(user_code) % 10 < 7)",
            [w.until],
        )
    assert w.round().verdict == "can't tell"


def test_a_part_of_the_learnt_time_that_is_gone_makes_nothing_never_seen(tmp_path, world):
    """The tool may have been in the part that is past its keeping time."""
    w = world(plan("new_tool"))
    store = TraceStore(tmp_path / "t.duckdb", w.scrub, retention_days=DAYS + 1)
    try:
        w.watch(store).round(lambda: w.now)
    finally:
        store.close()
    assert w.drift.last[w.slice.name].verdict == "soft"
    assert w.rollout.stage is Stage.PRODUCTION


def test_a_model_in_shadow_answers_nobody_and_its_drift_is_told_all_the_same(world):
    w = world(plan("new_tool", small_from=None), stage=Stage.SHADOW)
    assert w.round().verdict == "hard"
    assert w.rollout.stage is Stage.SHADOW and len(w.wanted) == 1 and len(w.said) == 1


def test_a_model_that_was_taken_back_is_not_looked_at(world):
    w = world(plan("new_tool"))
    w.rollout.roll_back(w.now, "asked for by hand")
    assert w.round() is None and w.helpers == [] and w.wanted == []


def test_a_ledger_that_cannot_be_written_stops_no_rollback_and_is_written_later(tmp_path, world, caplog):
    w = world(plan("new_tool"))
    w.ledger.mkdir()
    store = TraceStore(tmp_path / "t.duckdb", w.scrub)
    try:
        d = w.watch(store)
        d.round(lambda: w.now)
        assert w.rollout.stage is Stage.ROLLED_BACK and "could not be written" in caplog.text
        w.ledger.rmdir()
        d.round(lambda: w.now)
        d.round(lambda: w.now)
    finally:
        store.close()
    assert len(w.wanted) == 1


class Dies(Inside):
    """Lost halfway: the one that takes its place has only seen the rest."""

    def do(self, job, *args):
        if job == "take" and args[0] == "recent":
            self._jobs = jobs()
        return super().do(job, *args)


class Fails(Inside):
    def do(self, job, *args):
        raise ValueError("Asha Kulkarni")


@pytest.mark.parametrize("helper", [Dies, Fails])
def test_half_a_look_is_none(world, helper, caplog):
    w = world(plan("new_tool"), helper=helper)
    assert w.round() is None
    assert w.rollout.stage is Stage.PRODUCTION and w.wanted == []
    assert "could not look for drift" in caplog.text and "Asha" not in caplog.text


def test_the_helper_works_in_a_process_of_its_own(world):
    w = world(plan("new_tool"), helper=lambda: Apart(jobs))
    assert w.round().verdict == "hard"
    assert not w.helpers[0]._helper.is_alive()


def test_one_slice_in_trouble_does_not_keep_the_others_from_being_looked_at(tmp_path, world, monkeypatch):
    w = world(plan("new_tool"))
    bad = Slice("t", "web", "other", "x", READS, w.slice.student, learnt=(0.0, 1.0))
    routes = Routes(w.routes._routes | {bad.key: Route(Rollout("x", MODEL, None), w.slice.student, "x", READS)})
    store = TraceStore(tmp_path / "t.duckdb", w.scrub)
    asked = store.asked
    monkeypatch.setattr(store, "asked", lambda t, a, task, *s: 1 / 0 if task == "other" else asked(t, a, task, *s))
    try:
        Drift([bad, w.slice], routes, store, w.ledger, None, Inside).round(lambda: w.now)
    finally:
        store.close()
    assert w.rollout.stage is Stage.ROLLED_BACK


def test_the_real_scrubber_does_not_look_like_a_drift(tmp_path):
    """The words around the question, the tools and the form of the answer come through it as they were."""
    t = Traffic(plan(app=1))
    scrub = Scrubber(lambda text: [], b"k" * 32)
    row = t.asked(t.rows[-1])
    reply = {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}
    request, _ = scrub("r", row["request"].encode(), json.dumps(reply).encode())
    before, after = (drift.read(row | {"request": r}, t.cut) for r in (row["request"], request.train))
    assert (after.inside, after.tools, after.shape) == (True, before.tools, before.shape)
    assert after.text.split()[:12] == before.text.split()[:12]
