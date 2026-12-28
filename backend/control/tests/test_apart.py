"""The scrubber in a process of its own: what it does well comes back, and nothing it does badly reaches the server."""

import threading
import time
from multiprocessing.context import SpawnProcess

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


def test_one_that_dies_while_it_starts_is_not_waited_for(monkeypatch):
    """Windows keeps its end of the pipe open then, and the wait would last until the limit."""
    start = SpawnProcess.start

    def dies(self):
        start(self)
        self.kill()

    monkeypatch.setattr(SpawnProcess, "start", dies)
    began = time.monotonic()
    with pytest.raises(RuntimeError, match="could not be started"):
        Apart(jobs, start_s=20)
    assert time.monotonic() - began < 10


@pytest.mark.parametrize("while_it", ["works", "starts"])
def test_closing_waits_for_nobody(while_it):
    a = Apart(jobs, limit_s=30)
    if while_it == "starts":
        a.scrub("r", b"die", b"")
    said = []
    asker = threading.Thread(target=lambda: said.append(a.scrub("r", b"hang", b"")))
    asker.start()
    time.sleep(1 if while_it == "works" else 0.05)
    began = time.monotonic()
    a.close()
    asker.join(10)
    assert said == [None] and time.monotonic() - began < 8 and not a._helper.is_alive()


def test_closed_is_closed(helper):
    helper.close()
    assert helper.scrub("r", b"", b"") is None
