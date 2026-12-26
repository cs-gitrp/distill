import json
import socket
import time
from pathlib import Path

import pytest
from distill_envs.live import Live, Unavailable

HERE = (Path(__file__).parent,)


@pytest.fixture
def live(monkeypatch):
    monkeypatch.setenv("OUR_SECRET_KEY", "hunter2")
    with socket.create_server(("127.0.0.1", 0)) as server:
        made = Live("world_for_tests:make", {"port": server.getsockname()[1]}, seconds=2, folders=HERE)
        yield made
        made.close()


def test_a_tool_that_hangs_is_stopped_and_the_next_call_works(live):
    live.call("keep", {"value": 1})
    began = time.monotonic()
    with pytest.raises(Unavailable, match="took longer than 2 s"):
        live.call("hang", {})
    assert time.monotonic() - began < 10
    assert live.call("keep", {"value": 1}) == "1"  # a fresh process


def test_a_tool_that_dies_is_not_the_end(live):
    with pytest.raises(Unavailable):
        live.call("die", {})
    assert live.call("keep", {"value": 1}) == "1"


def test_what_a_tool_prints_never_becomes_an_answer(live):
    assert live.call("shout", {}) == "quiet"
    assert live.call("keep", {"value": 1}) == "1"


def test_an_enormous_result_is_refused(live):
    with pytest.raises(Unavailable, match="too much"):
        live.call("flood", {})


@pytest.mark.parametrize("name", ["reach", "look_up", "spawn"])
def test_nothing_outside_can_be_reached(live, name):
    said = json.loads(live.call(name, {}))
    assert "reaches nothing outside" in said["error"] or "unreachable" in said["error"]


def test_the_network_is_there_when_it_is_asked_for():
    with socket.create_server(("127.0.0.1", 0)) as server:
        live = Live("world_for_tests:make", {"port": server.getsockname()[1]}, network=True, folders=HERE)
        assert live.call("reach", {}) == "reached"
        live.close()


def test_a_tool_sees_none_of_our_secrets(live):
    assert live.call("secrets", {}) == "[]"


def test_what_a_tool_raises_is_told_to_the_model_like_in_the_app(live):
    assert json.loads(live.call("fail", {})) == {"error": "ValueError: no such order"}
    assert "missing 1 required" in live.call("keep", {})


def test_a_world_that_was_changed_and_then_lost_answers_nothing_any_more():
    live = Live("world_for_tests:make", {}, seconds=2, keeps_state=True, folders=HERE)
    live.call("keep", {"value": 1})
    assert live.state() == [1]
    with pytest.raises(Unavailable):
        live.call("hang", {})
    with pytest.raises(Unavailable, match="lost"):
        live.call("keep", {"value": 2})
    with pytest.raises(Unavailable, match="lost"):
        live.state()
    live.close()


def test_a_target_that_cannot_start_says_why():
    with pytest.raises(Unavailable, match="no index here"):
        Live("world_for_tests:broken", folders=HERE).call("keep", {"value": 1})
    with pytest.raises(Unavailable, match="could not be started"):
        Live("nowhere:at_all").call("keep", {"value": 1})


def test_a_result_that_is_not_quite_text_still_comes_through(live):
    assert "नमस्ते" in live.call("odd", {})
