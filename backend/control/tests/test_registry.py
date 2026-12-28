"""Whom a model learned from, what a deletion reaches, and that a model which may not answer any longer doesn't."""

import json
import threading
from dataclasses import replace

import duckdb
import httpx
import pytest
from distill_control.registry import ENDED, NO_LIST, NOBODYS, OTHERS, OVERDUE, SOMEBODYS, UNKNOWN, Watch
from distill_control.rollout import Rollout, Stage
from distill_control.routing import Route, Routes
from distill_control.runs import when
from distill_control.server import build, from_environment
from distill_core.codes import Coder
from distill_core.events import CaptureEvent, Keep, Links
from distill_core.store import DAY, Scrubbed, TraceStore
from distill_gateway.config import App, Settings, key_digest
from distill_gateway.students import Student
from distill_learning.ask_first import AskFirst, NotAllowed
from fastapi.testclient import TestClient

NOW = 1_800_000_000.0
SECRET = b"k" * 32
CODER = Coder(SECRET)
WEB, TWO = App("documind", "web", "http://up/v1", "k", Keep.CONTENT), App("documind", "two", "", "")
SETTINGS = Settings({key_digest("dk_app"): WEB}, SECRET)
READERS = Settings({key_digest("rk"): WEB, key_digest("rk_two"): TWO}, b"")
TRAINERS = Settings({key_digest("tk"): WEB, key_digest("tk_two"): TWO}, b"")
KEY = ("documind", "web", "rewrite")
SERVED = "rewrite-0123456789ab"
PLAN = {"name": "t1", "task": "rewrite", "base": "small", "dataset": "sha256:d", "files": "kaggle: x", "plan": "e7"}


def bearer(key):
    return {"Authorization": f"Bearer {key}"}


def event(n, user, app="web"):
    links = Links(CODER.code("user", "documind", user), None, (CODER.code("source", "documind", f"doc{n}"),))
    return CaptureEvent(
        request_id=f"r{n}", tenant="documind", app=app, at=NOW, endpoint="chat/completions", model="big",
        route="original", status=200, streamed=False, completed=True, total_ms=1.0, upstream_ms=1.0, overhead_ms=0.1,
        first_byte_ms=1.0, keep=Keep.CONTENT, run_id=f"run{n}", task="rewrite", links=links, request_body=b"{}",
        response_body=b"{}", usage_tail=b"",
    )  # fmt: skip


class Server:
    """The whole server with a small model that waits for its start, and a clock that can be moved."""

    def __init__(self, tmp_path, monkeypatch, from_people=True, days=7.0, stored=True, weights="sha256:w"):
        self.at, self.alerts, watches = NOW, [], []
        scrub = lambda *_: (Scrubbed("shown", "learnt", ()), Scrubbed("shown", "learnt", ()))  # noqa: E731
        store = TraceStore(tmp_path / "t.duckdb", scrub, clock=lambda: self.at) if stored else None
        if store:
            store.write([event(1, "asha"), event(2, "ben"), event(3, "cleo", app="two")])
        monkeypatch.setattr("distill_control.server.open_store", lambda *_: store)
        monkeypatch.setattr("distill_control.registry.clock.now", lambda: self.at)
        monkeypatch.setattr(Watch, "keep_going", lambda self, every_s=0: watches.append(self))
        student = Student(SERVED, "http://student/v1", SERVED, "none")
        self.rollout = Rollout("documind/web/rewrite", SERVED, "sha256:card")
        route = Route(self.rollout, student, "Rewrite", {}, alert=self.alerts.append)
        route = replace(route, from_people=from_people, weights=weights)
        self.routes = Routes({KEY: route})
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
        more = {"readers": READERS, "trainers": TRAINERS, "replace_days": days, "approver_key": "boss"}
        self.api = build(SETTINGS, "x", None, client, routes=self.routes, **more)
        (self.watch,) = watches
        self.c = TestClient(self.api)
        self.c.__enter__()

    def look(self):
        self.watch.look(lambda: self.at)

    def held(self):
        return self.routes.look("documind", "web")[0]["held"]

    def fail(self):
        def broken():
            raise duckdb.IOException("the disk")

        self.watch._lineage.finished = broken

    def begin(self, key="tk", **changes):
        said = PLAN | {"records": ["r1", "r2"]} | changes
        return self.c.post("/v1/registry", headers=bearer(key), json={k: v for k, v in said.items() if v is not None})

    def change(self, what, key="tk", name="t1", **said):
        return self.c.post(f"/v1/registry/{name}/{what}", headers=bearer(key), json=said)

    def trained(self, served=SERVED, **changes):
        ticket = self.begin(**changes).json()["ticket"]
        said = {"ticket": ticket, "weights": "sha256:w", "serves_as": served}
        assert self.change("ready", **said).status_code == 200
        return said

    def start(self):
        body = {"tenant": "documind", "app": "web", "task": "rewrite", "card": "sha256:card"}
        return self.c.post("/v1/slices/start", headers=bearer("boss"), json=body)

    def forget(self, user):
        r = self.c.post("/v1/forget", headers=bearer("dk_app"), json={"kind": "user", "id": user})
        assert r.status_code == 200
        return r.json()

    def get(self, what, key="rk"):
        return self.c.get(f"/v1/{what}", headers=bearer(key)).json()[what if what == "deletions" else "models"]


@pytest.fixture
def server(tmp_path, monkeypatch):
    made = []

    def make(**kw):
        made.append(Server(tmp_path, monkeypatch, **kw))
        return made[-1]

    yield make
    for s in made:
        s.c.__exit__(None, None, None)


def test_from_a_deletion_to_the_original_answering_again(server):
    """The whole way: trained, approved, answering, somebody deletes, nobody replaces it, and it's over."""
    s = server()
    s.trained()
    assert s.start().status_code == 200 and s.rollout.stage is Stage.CANARY
    s.look()
    assert s.alerts == [] and s.watch.replace_by() == {}

    s.at += DAY
    assert s.forget("ben") == {"removed": 1}
    until = NOW + 8 * DAY
    s.look()
    s.look()
    assert len(s.alerts) == 1 and when(until)[:10] in s.alerts[0] and "ben" not in s.alerts[0]
    assert s.watch.replace_by() == {KEY: until}
    (model,) = s.get("registry")
    assert (model["deletions"], model["replace_by"], model["serving"]["stage"]) == (1, when(until), "canary")
    (deletion,) = s.get("deletions")
    assert (deletion["removed"], deletion["done"]) == (1, None) and deletion["models"][0]["replace_by"] == when(until)

    s.at = until - 3600
    s.look()
    s.look()
    assert len(s.alerts) == 2 and s.rollout.stage is Stage.CANARY  # once more on the last day
    s.at = until
    s.look()
    assert s.rollout.stage is Stage.ROLLED_BACK and s.rollout.history[-1].why == OVERDUE

    assert s.change("end", why="replaced").status_code == 200
    assert s.get("deletions")[0]["done"] is None  # its files are still somewhere
    assert s.get("deletions")[0]["models"][0]["files"] == "kaggle: x"
    s.at += DAY
    assert s.change("files-gone").status_code == 200
    assert s.get("deletions")[0]["done"] == when(s.at)


def test_a_model_nobody_wrote_down_never_starts_and_never_goes_on(server):
    s = server()
    r = s.start()
    assert r.status_code == 409 and UNKNOWN in r.json()["error"]["message"]
    assert s.rollout.stage is Stage.SHADOW
    s.routes.start(KEY, NOW, "sha256:card")  # as after a restart with a new, empty store
    s.look()
    assert s.rollout.stage is Stage.ROLLED_BACK and s.rollout.history[-1].why == UNKNOWN


def test_it_isnt_enough_to_have_begun(server):
    s = server()
    s.begin()
    assert s.start().status_code == 409


def test_without_a_store_a_model_that_learned_from_people_waits(server):
    """It isn't rolled back: that's for good, and the store may only have been busy at a restart."""
    s = server(stored=False)
    r = s.start()
    assert r.status_code == 409 and NO_LIST in r.json()["error"]["message"]
    s.routes.start(KEY, NOW, "sha256:card")
    s.look()
    assert (s.rollout.stage, s.held()) == (Stage.CANARY, NO_LIST)
    assert s.begin().status_code == 503


def test_a_store_that_fails_later_changes_no_deadline(server):
    s = server()
    s.trained()
    s.start()
    s.forget("ben")
    s.look()
    s.fail()
    s.look()
    assert (s.rollout.stage, s.held()) == (Stage.CANARY, None)
    s.at += 8 * DAY
    s.look()
    assert (s.rollout.stage, s.held()) == (Stage.ROLLED_BACK, OVERDUE)


def test_a_list_that_cant_be_read_starts_nothing(server):
    s = server()
    s.trained()
    s.look()
    s.fail()
    r = s.start()
    assert r.status_code == 409 and NO_LIST in r.json()["error"]["message"]


def test_a_deletion_that_comes_between_the_question_and_the_start_counts(server, monkeypatch):
    s = server()
    s.trained()
    write = s.routes.start

    def slowly(*said):
        s.watch._lineage.end("documind", "web", "t1", "somebody deleted")
        return write(*said)

    monkeypatch.setattr(s.routes, "start", slowly)
    s.start()
    assert s.rollout.stage is Stage.ROLLED_BACK and s.rollout.history[-1].why == ENDED


def test_an_overdue_model_cant_be_started_either(server):
    s = server(days=1)
    s.trained()
    s.forget("ben")
    s.at += DAY
    r = s.start()
    assert r.status_code == 409 and OVERDUE in r.json()["error"]["message"]


def test_the_card_and_the_list_have_to_be_about_the_same_weights(server):
    s = server(weights="sha256:other")
    s.trained()
    r = s.start()
    assert r.status_code == 409 and OTHERS in r.json()["error"]["message"]


def test_a_list_that_says_nobody_doesnt_fit_a_card_that_says_somebody(server):
    s = server()
    s.trained(records=None, made_up=True)
    r = s.start()
    assert r.status_code == 409 and NOBODYS in r.json()["error"]["message"]


@pytest.mark.parametrize("from_people", [True, False])
def test_a_model_that_has_ended_is_asked_nothing_more(server, from_people):
    """Not even as a copy in shadow: its files are about to go, or gone."""
    s = server(from_people=from_people)
    s.trained(**({} if from_people else {"records": None, "made_up": True}))
    assert s.held() is None
    assert s.change("end", why="deleted").status_code == 200
    assert s.held() == ENDED
    r = s.start()
    assert r.status_code == 409 and ENDED in r.json()["error"]["message"]


def test_another_apps_model_of_the_same_name_changes_nothing(server):
    s = server(from_people=False, weights="", days=1)
    assert s.start().status_code == 200
    ticket = s.begin("tk_two", records=["r3"]).json()["ticket"]
    said = {"ticket": ticket, "weights": "sha256:two", "serves_as": SERVED}
    assert s.change("ready", "tk_two", **said).status_code == 200
    s.trained()  # the name is taken in the other app only
    s.forget("cleo")
    s.at += 2 * DAY
    s.look()
    assert (s.rollout.stage, s.held()) == (Stage.CANARY, None)


def test_a_model_of_made_up_data_needs_no_list(server):
    s = server(from_people=False)
    assert s.start().status_code == 200
    s.look()
    assert s.rollout.stage is Stage.CANARY


def test_a_look_that_fails_is_made_again(monkeypatch, caplog):
    watch, looks = Watch(Routes({}), None), []

    def look():
        looks.append(1)
        if len(looks) == 3:
            raise SystemExit  # ends the thread
        raise duckdb.IOException("the disk")

    monkeypatch.setattr(watch, "look", look)
    watch.keep_going(0.001).join(5)
    assert len(looks) == 3 and "a look failed (IOException)" in caplog.text


def test_a_training_job_and_the_server_understand_each_other(server):
    s = server()
    s.forget("ben")

    def send(url, headers, body):
        r = s.c.post(url.removeprefix("https://d"), headers=headers, content=body)
        return r.status_code, r.content

    ask = AskFirst("https://d", "tk", send, pause_s=0)
    rows, ticket = ask.begin({"train": [{"request_id": "r1"}, {"request_id": "r2"}], "dev": []}, **PLAN)
    assert rows == {"train": [{"request_id": "r1"}], "dev": []}
    ask.ready("t1", ticket, "sha256:w", SERVED)
    ask.begin_made_up(**(PLAN | {"name": "t2"}))
    assert [(m["name"], m["serves_as"]) for m in s.get("registry")] == [("t1", SERVED), ("t2", None)]
    with pytest.raises(NotAllowed, match="another name"):
        ask.begin({"train": [{"request_id": "r1"}]}, **PLAN)


def test_the_job_hears_what_to_leave_out(server):
    s = server()
    s.forget("ben")
    r = s.begin(records=["r1", "r2", "r3", "r9"])
    assert r.json()["leave_out"] == ["r2", "r3", "r9"]  # deleted, another app's, never seen
    assert (r.json()["learns_from"], r.json()["people"]) == (1, 1)
    r = s.begin(records=["r2"])
    assert r.status_code == 409 and r.json()["error"]["message"] == "None of these records may be used any more."


def test_a_training_that_came_to_nothing_stays_on_the_list(server):
    """It may have left weights behind, so a deletion isn't done before those are gone too."""
    s = server()
    s.begin()
    s.forget("ben")
    r = s.begin()
    assert r.json()["earlier"] == ["t1.start1"]
    (deletion,) = s.get("deletions")
    assert deletion["done"] is None and [m["name"] for m in deletion["models"]] == ["t1.start1"]
    assert s.change("files-gone", name="t1.start1").status_code == 200
    assert s.get("deletions")[0]["done"] == when(s.at)


@pytest.mark.parametrize(
    "bad",
    [
        {"records": None},
        {"records": [], "made_up": True},
        {"records": "r1"},
        {"records": [1]},
        {"records": None, "made_up": "yes"},
        {"name": ""},
        {"name": "a/b"},
        {"name": "x" * 501},
        {"plan": None},
        {"files": None},
        {"base": 7},
    ],
)
def test_half_an_answer_registers_nothing(server, bad):
    s = server()
    assert s.begin(**bad).status_code == 400
    assert s.get("registry") == []


def test_a_model_of_made_up_data_is_listed_with_the_rest(server):
    s = server()
    assert s.begin(records=None, made_up=True).json()["leave_out"] == []
    (m,) = s.get("registry")
    assert m["made_up"] and m["records"] == 0 and m["serving"] is None and m["ready"] is None
    assert not {"salt", "ticket"} & set(m)


def test_whoever_has_an_id_can_ask_which_models_learned_from_it(server):
    s = server()
    s.trained()

    def ask(kind, id_, key="rk"):
        r = s.c.post("/v1/learned-from", headers=bearer(key), json={"kind": kind, "id": id_})
        return r.json().get("models", r.status_code)

    assert ask("user", "asha") == ask("source", "doc2") == ask("run", "run1") == ["t1"]
    assert ask("user", "cleo") == ask("source", "asha") == []
    assert ask("user", "asha", "rk_two") == []
    assert ask("name", "asha") == ask("user", "") == ask("user", "%ff") == 400
    assert ask("run", "run%31") == []  # a run is filed under the id as the app sent it


def test_each_door_opens_for_its_own_key_only(server):
    s = server()
    s.trained()
    training = [("post", "/v1/registry"), *(("post", f"/v1/registry/t1/{w}") for w in ("ready", "end", "files-gone"))]
    reading = [("get", "/v1/registry"), ("get", "/v1/deletions"), ("post", "/v1/learned-from")]
    for doors, wrong in ((training, ("dk_app", "rk", "boss", "x")), (reading, ("dk_app", "tk", "boss", "x"))):
        for how, path in doors:
            for key in wrong:
                assert s.c.request(how, path, headers=bearer(key), json={}).status_code == 401, (path, key)
            assert s.c.request(how, path, json={}).status_code == 401
    assert s.change("end", key="tk_two", why="mine now").status_code == 409  # another app's model isn't there for it
    assert s.get("registry", "rk_two") == [] and s.get("registry")[0]["ended"] is None


def test_another_apps_models_are_only_counted(server):
    s = server()
    s.trained()
    s.forget("ben")
    assert s.get("deletions")[0]["models_of_other_apps"] == 0
    (seen,) = s.get("deletions", "rk_two")
    assert (seen["models"], seen["models_of_other_apps"], seen["done"]) == ([], 1, None)


def test_a_model_that_answers_cant_be_ended(server):
    s = server()
    s.trained()
    s.start()
    r = s.change("end", why="replaced")
    assert r.status_code == 409 and "roll that back first" in r.json()["error"]["message"]
    s.routes.roll_back(KEY, NOW, "by hand")
    assert s.change("end", why="replaced").status_code == 200
    assert s.get("registry")[0]["why"] == "replaced"


def test_wrong_words_change_nothing(server):
    s = server()
    said = s.trained()
    assert s.change("ready", **(said | {"ticket": "x"})).status_code == 409
    assert s.change("ready", ticket="x").status_code == 400
    assert s.change("end").status_code == 400
    assert s.change("destroy").status_code == 404
    assert s.change("files-gone").status_code == 409
    assert s.change("end", name="t9", why="x").status_code == 409
    assert s.get("registry")[0]["ended"] is None


def test_the_keys_and_the_days_come_from_the_environment(tmp_path):
    app = {"tenant": "documind", "name": "web", "key_env": "K", "upstream": "http://up/v1", "upstream_key_env": "G"}
    env = {
        "DISTILL_APPS": json.dumps([app]),
        "DISTILL_CODE_KEY": "x" * 32,
        "DISTILL_DB": str(tmp_path / "t.duckdb"),
        "DISTILL_TRAINERS": json.dumps([{"tenant": "documind", "app": "web", "key_env": "T"}]),
        "K": "dk", "G": "g", "T": "tk",
    }  # fmt: skip
    with TestClient(from_environment(env)) as c:
        assert c.post("/v1/registry", headers=bearer("tk"), json=PLAN | {"made_up": True}).status_code == 200
        assert c.get("/v1/registry", headers=bearer("tk")).json()["error"]["code"] == "not_set_up"
    with pytest.raises(ValueError, match="within 30 days"):
        from_environment(env | {"DISTILL_REPLACE_DAYS": "45", "DISTILL_DB": str(tmp_path / "u.duckdb")})
    with pytest.raises(ValueError, match="DISTILL_TRAINERS"):
        from_environment(env | {"T": "dk"})


def test_weights_are_known_under_any_name(server):
    """Overdue is overdue, whatever a second card calls them."""
    s = server(days=1)
    s.trained(served="rewrite-of-before")
    s.forget("ben")
    s.at += DAY
    r = s.start()
    assert r.status_code == 409 and OVERDUE in r.json()["error"]["message"]


def test_a_card_that_says_nobody_doesnt_fit_a_list_that_says_somebody(server):
    s = server(from_people=False)
    s.trained()
    r = s.start()
    assert r.status_code == 409 and SOMEBODYS in r.json()["error"]["message"]


def test_a_known_deadline_holds_while_the_store_hangs(server):
    s = server()
    s.trained()
    s.start()
    s.forget("ben")
    s.look()
    s.at += 7 * DAY
    asked, go = threading.Event(), threading.Event()
    s.watch._lineage.finished = lambda: (asked.set(), go.wait(10), {})[2]
    look = threading.Thread(target=s.look)
    look.start()
    assert asked.wait(5) and s.rollout.stage is Stage.ROLLED_BACK and s.held() == OVERDUE
    go.set()
    look.join(5)


@pytest.mark.parametrize("body", ["null", "NaN", "3", "[]", '"x"', '{"records": ["\\ud83d"]}', '{"name": "\\ud83d"}'])
def test_a_body_that_says_nothing_is_refused(server, body):
    s = server()
    said = json.dumps(PLAN)[:-1] + ", " + body[1:] if body[0] == "{" else body
    if "name" in body:
        said = said[:-1] + ', "records": ["r1"]}'
    assert s.c.post("/v1/registry", headers=bearer("tk"), content=said).status_code == 400


def test_what_can_be_deleted_can_be_asked_for(server):
    s = server()

    def ask(content):
        return s.c.post("/v1/learned-from", headers=bearer("rk"), content=content)

    assert ask(json.dumps({"kind": "source", "id": "é" * 5_000})).json() == {"models": []}
    for raw in (json.dumps("é" * 5_001), '"\\ud83d"', '"M%FCller"', "null"):
        assert ask(f'{{"kind": "source", "id": {raw}}}').status_code == 400
    assert ask('{"kind": "run", "id": "\\ud83d"}').status_code == 400


def test_a_key_that_a_models_server_is_shown_is_no_apps_key_here(server):
    s = server()
    with pytest.raises(ValueError, match="record and delete"):
        own = Settings({key_digest("none"): WEB}, SECRET)  # "none" is what the small model's server gets to see
        build(own, "x", None, routes=s.routes)
