"""Only the approver starts a rollout, anyone in the app stops it, and a restart never undoes a stop."""

import json

import httpx
import pytest
from distill_control.rollout import Stage
from distill_control.server import from_environment
from distill_control.slices import Diary, from_env, routes_for
from distill_evals.card import digest
from fastapi.testclient import TestClient

APP, OTHER, BOSS = ({"Authorization": f"Bearer {k}"} for k in ("dk", "dk2", "boss"))
KEY = ("documind", "web", "rewrite")


def card(answer="promote", about="documind/rewrite"):
    c = {"slice": about, "answer": answer, "gates": [{"name": "quality", "ok": answer == "promote"}]}
    return c | {"hash": digest(c)}


@pytest.fixture
def env(tmp_path):
    def app(name, key):
        return {"tenant": "documind", "name": name, "key_env": key, "upstream": "http://up/v1", "upstream_key_env": "G"}

    def make(c=None, student="s@1", **more):
        (tmp_path / "card.json").write_text(json.dumps(c or card()))
        row = {
            "tenant": "documind", "app": "web", "task": "rewrite", "fields": ["question"],
            "card": str(tmp_path / "card.json"),
            "student": {"name": student, "base_url": "http://student/v1", "model": "m", "key_env": "S"},
        }  # fmt: skip
        return {
            "DISTILL_APPS": json.dumps([app("web", "K"), app("other", "K2")]),
            "DISTILL_SLICES": json.dumps([row]),
            "DISTILL_ROLLOUTS": str(tmp_path / "rollouts.jsonl"),
            "DISTILL_CODE_KEY": "x" * 32,
            "DISTILL_APPROVER_KEY": "boss",
            "K": "dk", "K2": "dk2", "G": "g", "S": "secret-s",
        } | more  # fmt: skip

    return make


def start(c, headers=BOSS, card_hash=None):
    body = {"tenant": "documind", "app": "web", "task": "rewrite", "card": card_hash or card()["hash"]}
    return c.post("/v1/slices/start", headers=headers, json=body)


def look(c, headers=APP):
    return c.get("/v1/slices", headers=headers).json()["slices"]


def test_only_the_approver_starts_it_and_only_for_its_card(env):
    with TestClient(from_environment(env())) as c:
        assert [(s["stage"], s["share"]) for s in look(c)] == [("shadow", 0.0)]
        assert start(c, APP).status_code == 401
        assert start(c, {}).status_code == 401
        assert start(c, card_hash="sha256:other").status_code == 409
        assert look(c)[0]["stage"] == "shadow"
        assert start(c).json()["slices"][0]["share"] == 0.01
        assert start(c).status_code == 409  # twice
        assert "secret-s" not in c.get("/v1/slices", headers=APP).text


def test_anyone_in_the_app_can_stop_it_and_nobody_else(env):
    with TestClient(from_environment(env())) as c:
        start(c)
        assert look(c, OTHER) == []
        assert c.post("/v1/slices/rollback", headers=OTHER, json={"task": "rewrite"}).status_code == 404
        assert c.post("/v1/slices/rollback", headers=OTHER).json() == {"slices": []}
        assert c.post("/v1/slices/rollback", headers=BOSS).status_code == 401
        assert c.post("/v1/slices/rollback", headers=APP, content=b"{nope").status_code == 400
        assert look(c)[0]["stage"] == "canary"
        assert c.post("/v1/slices/rollback", headers=APP).json()["slices"][0]["stage"] == "rolled_back"


def test_a_restart_goes_on_where_it_was_and_never_undoes_a_rollback(env):
    with TestClient(from_environment(env())) as c:
        start(c)
    with TestClient(from_environment(env())) as c:
        assert (look(c)[0]["stage"], look(c)[0]["share"], len(look(c)[0]["history"])) == ("canary", 0.01, 1)
        c.post("/v1/slices/rollback", headers=APP, json={"task": "rewrite"})
    with TestClient(from_environment(env())) as c:
        assert look(c)[0]["stage"] == "rolled_back"
        assert start(c).status_code == 409
    with TestClient(from_environment(env(student="s@2"))) as c:  # a new student starts from nothing
        assert look(c)[0]["stage"] == "shadow" and look(c)[0]["history"] == []


@pytest.mark.parametrize("damage", ['{"slice": "documind/web/rew', '{"slice": "documind/web/rewrite"}', "[]"])
def test_a_damaged_record_means_shadow(env, tmp_path, damage):
    e = env()
    with TestClient(from_environment(e)) as c:
        start(c)
    with (tmp_path / "rollouts.jsonl").open("a") as f:
        f.write(damage)
    assert routes_for(from_env(e), Diary(tmp_path / "rollouts.jsonl")).look(*KEY[:2])[0]["stage"] == Stage.SHADOW


def test_a_record_with_a_step_that_no_longer_exists_means_shadow(env, tmp_path):
    path = tmp_path / "rollouts.jsonl"
    row = {"slice": "documind/web/rewrite", "student": "s@1", "card": card()["hash"], "at": 1, "stage": "canary"}
    path.write_text(json.dumps(row | {"share": 0.33, "why": "step held"}))
    found = routes_for(from_env(env()), Diary(path)).look(*KEY[:2])[0]
    assert (found["stage"], found["share"], found["history"]) == (Stage.SHADOW, 0.0, [])


def test_a_rollback_that_cannot_be_written_still_happens(env, tmp_path, caplog):
    with TestClient(from_environment(env(DISTILL_ROLLOUTS=str(tmp_path)))) as c:  # a folder, not a file
        assert start(c).status_code == 200
        assert c.post("/v1/slices/rollback", headers=APP).json()["slices"][0]["stage"] == "rolled_back"
    assert "could not be written down" in caplog.text


@pytest.mark.parametrize("bad", [card("reject"), card(about="cardiobot/answer"), card() | {"answer": "promote!"}])
def test_a_card_that_says_no_or_is_about_something_else_keeps_it_in_shadow(env, bad):
    with TestClient(from_environment(env(bad))) as c:
        assert start(c, card_hash=bad["hash"]).status_code == 409
        assert start(c, card_hash="None").status_code == 409
        assert look(c)[0]["stage"] == "shadow"


def test_settings_that_would_be_unsafe_stop_the_server(env):
    with pytest.raises(ValueError, match="approve itself"):
        from_environment(env(DISTILL_APPROVER_KEY="dk"))
    e = env()
    with pytest.raises(ValueError, match="twice"):
        from_env(e | {"DISTILL_SLICES": json.dumps(json.loads(e["DISTILL_SLICES"]) * 2)})
    with pytest.raises(ValueError, match="fields"):
        from_env(e | {"DISTILL_SLICES": json.dumps([json.loads(e["DISTILL_SLICES"])[0] | {"fields": []}])})
    with TestClient(from_environment(env(DISTILL_APPROVER_KEY=""))) as c:
        assert start(c).status_code == 503


def test_the_webhook_hears_of_every_move(env, monkeypatch):
    said = []
    monkeypatch.setattr(httpx.Client, "post", lambda self, url, json: said.append(json["text"]) or httpx.Response(200))
    with TestClient(from_environment(env(DISTILL_WEBHOOK="http://hook/secret"))) as c:
        start(c)
        c.post("/v1/slices/rollback", headers=APP)
    assert any("1% of the calls (approved)" in t for t in said) and any("asked for by hand" in t for t in said)
