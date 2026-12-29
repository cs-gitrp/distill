"""Everything of an app since a moment: who may delete it, how it has to be asked for, and that nothing is left."""

import pytest
from distill_control.runs import when
from test_registry import DAY, NOW, bearer, server  # noqa: F401 - a fixture


def leave(s, key="boss", **changes):
    said = {"tenant": "documind", "app": "web", "since": None} | changes
    said = {k: v for k, v in said.items() if v != "left out"}
    return s.c.post("/v1/forget/everything", headers=bearer(key), json=said)


def test_everything_of_one_app_goes_and_its_models_have_to_be_replaced(server):  # noqa: F811
    s = server()
    s.trained()
    assert s.start().status_code == 200
    s.at += DAY
    assert leave(s, since=when(NOW + 1)).json() == {"removed": 0}
    assert leave(s, since=when(NOW)).json() == {"removed": 2}
    s.look()
    until = when(NOW + 8 * DAY)
    assert until[:10] in s.alerts[-1]
    (gone,) = s.get("deletions")
    assert (gone["kind"], gone["removed"], len(gone["models"])) == ("everything", 2, 1)
    assert leave(s, app="two").json() == {"removed": 1}  # an app that is no longer set up, but still has records
    assert leave(s, app="two").status_code == 404  # and now nothing is left of it


@pytest.mark.parametrize("key", ["dk_app", "rk", "tk", "nobody"])
def test_only_the_approver_may(server, key):  # noqa: F811
    s = server()
    assert leave(s, key).status_code == 401
    assert leave(s).json() == {"removed": 2}


@pytest.mark.parametrize(
    "changes",
    [
        {"since": "left out"},  # which must not mean everything
        {"since": "2026-12-28T10:00:00"},  # where is it ten o'clock?
        {"since": "yesterday"},
        {"since": 5},
        {"since": when(NOW + 2 * DAY)},
        {"app": None},
        {"task": "rewrite"},
    ],
)
def test_an_unclear_order_deletes_nothing(server, changes):  # noqa: F811
    s = server()
    assert leave(s, **changes).status_code == 400
    assert leave(s, app="wbe").status_code == 404
    assert leave(s).json() == {"removed": 2}
