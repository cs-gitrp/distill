"""The scrubber in a process of its own: what it does well comes back, and nothing it does badly reaches the server."""

import pytest
from distill_control.apart import Apart
from helper_jobs import jobs, nothing


@pytest.fixture
def helper():
    a = Apart(jobs, limit_s=2)
    yield a
    a.close()


def test_it_answers_and_remembers(helper):
    assert helper.run_for("x") == "run of x"
    assert [helper.scrub("r", b"", b"") for _ in range(3)] == [("r", 0), ("r", 1), ("r", 2)]


@pytest.mark.parametrize(("trouble", "after"), [(b"die", 0), (b"hang", 0), (b"fail", 1)])
def test_trouble_costs_that_text_only(helper, trouble, after, caplog):
    helper.scrub("r", b"", b"")
    assert helper.scrub("r", trouble, b"") is None
    assert helper.scrub("r", b"", b"") == ("r", after)  # one that failed is still there, one that was lost is new
    assert "not kept" in caplog.text and "Asha" not in caplog.text


def test_without_a_name_finder_it_does_not_start():
    with pytest.raises(RuntimeError, match="gliner"):
        Apart(nothing)


def test_closed_is_closed(helper):
    helper.close()
    assert helper.scrub("r", b"", b"") is None
