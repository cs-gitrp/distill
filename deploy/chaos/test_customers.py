"""The judge must not be fooled: a suite that calls a failure a success is worse than none."""

import json

import pytest
from distill_control.slices import from_env

import make_world
from customers import Got, cut_short, silence, wrong

SAID = {"n1": [{"status": 200, "sha": "a", "seconds": 0.1}], "n2": [{"status": 429, "sha": "r", "seconds": 0.1}]}
STUDENT = {"n1": [{"status": 200, "sha": "s", "seconds": 0.1}]}


def got(ask="n1", kind="chat", status=200, sha="a", route="original", seconds=0.2, **more):
    return Got(ask, "front", kind, 100.0, status=status, sha=sha, route=route, seconds=seconds, begun=True, **more)


@pytest.mark.parametrize(
    "g",
    [
        got(),
        got(route="escalated:small", seconds=2.4),
        got(route="student:small", sha="s"),
        got("n2", "refused", 429, "r"),  # the provider's own no is passed on as it is
    ],
)
def test_what_the_model_said_is_right(g):
    assert wrong(g, SAID, STUDENT) == ""


@pytest.mark.parametrize(
    "g",
    [
        got(sha="b"),  # other bytes under a good status
        got(sha=""),  # nothing at all under a good status
        got(status=503, sha="x"),
        got(status=0, sha="", error="ConnectError"),
        got(seconds=5.2),
        got(sha="s"),  # the student's words, said to be the original's
        got(route="student:small", sha="a"),
        got("n9"),  # nobody was asked
        got("n2", "refused", 200, "r"),
        got("n2", "refused", 0, "", error="ReadError"),
        got(kind="stream", sha="half", error="RemoteProtocolError"),
    ],
)
def test_anything_else_is_a_failure(g):
    assert wrong(g, SAID, STUDENT)


def test_an_answer_the_provider_never_finished_is_no_excuse():
    assert wrong(got(), {"n1": [{"status": 0}]}, {})


def test_only_a_stream_that_had_begun_can_be_cut_short():
    half = got(kind="stream", sha="half", error="RemoteProtocolError", seconds=0.3)
    assert cut_short(half, [100.2])
    assert not cut_short(half, []) and not cut_short(half, [99.0]) and not cut_short(half, [101.0])
    assert not cut_short(got(error="ReadError"), [100.2])  # it could have been asked again
    half.begun = False
    assert not cut_short(half, [100.2])


def test_silence_is_the_longest_time_without_an_answer():
    rows = [Got(f"n{i}", "server", "chat", 100.0 + i) for i in range(10)]
    bad = dict.fromkeys(["n1", "n4", "n5", "n6"], "no answer")
    assert silence(rows, bad, "server", 100, 110) == 3.0
    assert silence(rows, bad | {"n9": "x"}, "server", 109, 120) == 11.0  # it never came back
    assert silence(rows, {}, "server", 100, 110) == 0.0


def test_the_server_takes_the_made_up_cards(tmp_path):
    """If it didn't, every small model would sit in shadow, and the suite would only see that nothing answers."""
    (tmp_path / "cases.json").write_text(json.dumps(make_world.CASES))
    rows = make_world.values("distill:text")["slices"]
    for row in rows:
        path = tmp_path / row["card"]
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(make_world.card(row["task"])))
        row["student"].pop("key")
    found = from_env({"DISTILL_SLICES": json.dumps(rows)}, tmp_path)
    assert len(found) == len(make_world.TASKS) and all(s.card for s in found)
