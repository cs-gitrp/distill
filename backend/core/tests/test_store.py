import threading
import time
from pathlib import Path

import duckdb
import pytest
from distill_core.events import CaptureEvent, Keep, Links
from distill_core.store import DAY, Scrubbed, TraceStore, token_counts

NOW = 1_800_000_000.0
SECRET = "asha-phone-9876543210"


def scrub(run, request, reply):
    return Scrubbed("<X>", "fake request", ("PHONE",)), Scrubbed("<Y>", "fake reply", ())


def event(n=1, at=NOW, keep=Keep.CONTENT, tenant="documind", run=None, links=None, **changes):
    values = {
        "request_id": f"r{n}", "tenant": tenant, "app": "web", "at": at, "endpoint": "chat/completions", "model": "m",
        "route": "original", "status": 200, "streamed": False, "completed": True, "total_ms": 1.0, "upstream_ms": 1.0,
        "overhead_ms": 0.1, "first_byte_ms": 1.0, "keep": keep, "run_id": run or f"run{n}", "task": "rewrite",
        "links": links or Links("u1", f"c{n}", ("d1",)),
        "request_body": SECRET.encode(), "response_body": SECRET.encode(),
        "usage_tail": b'"usage":{"prompt_tokens":12,"completion_tokens":3}',
    }  # fmt: skip
    return CaptureEvent(**(values | changes))


@pytest.fixture
def clock():
    return [NOW]


@pytest.fixture
def make(tmp_path, clock):
    stores = []

    def make(scrubber=scrub, **kw):
        stores.append(TraceStore(tmp_path / "t.duckdb", scrubber, clock=lambda: clock[0], **kw))
        return stores[-1]

    yield make
    for s in stores:
        s.close()


def on_disk(folder: Path) -> bytes:
    return b"".join(f.read_bytes() for f in folder.iterdir())


def test_only_scrubbed_text_is_stored(make, tmp_path):
    store = make()
    store.write([event()])
    row = store.training_rows("documind")[0]
    assert (row["request"], row["reply"]) == ("fake request", "fake reply")
    store.close()
    assert SECRET.encode() not in on_disk(tmp_path)


@pytest.mark.parametrize(
    ("scrubber", "changes"),
    [
        (None, {}),
        (lambda *_: None, {}),
        (scrub, {"keep": Keep.METADATA}),
        (scrub, {"status": 400}),
        (scrub, {"completed": False}),
        (scrub, {"response_body": None}),
    ],
    ids=["no scrubber", "scrubber refused", "metadata only", "an error reply", "cut off", "too large"],
)
def test_no_text_without_a_clean_scrub_of_a_whole_answer(make, scrubber, changes):
    store = make(scrubber)
    store.write([event(**changes)])
    assert store.count("documind") == 1
    assert store.training_rows("documind") == []


def test_an_imported_call_that_was_only_counted_gets_its_text_the_next_time(make):
    store = make()
    half = {"route": "import", "keep": Keep.METADATA, "request_body": None, "response_body": None}
    store.write([event(1, **half), event(2, route="import")])
    assert store.training_rows("documind") != [] and store.found("documind", ["r1", "r2", "r3"]).keys() == {"r1", "r2"}
    assert (
        store.found("documind", ["r2"]) == {"r2": None} and store.found("other", ["r1"]) == store.found("x", []) == {}
    )
    store.write([event(1, route="import", links=Links("u1", "c1", ("d1", "d2")), total_ms=None)])
    assert store.found("documind", ["r1", "r2"]) == {"r1": None, "r2": None}
    assert len(store.training_rows("documind")) == 2
    assert store.delete("documind", "source", "d2") == 1  # its new links are the ones that count


def test_private_mode_leaves_no_row_at_all(make):
    store = make()
    store.write([event(keep=Keep.OFF)])
    assert store.count("documind") == 0


def test_nothing_is_kept_or_used_past_90_days(make, clock):
    with pytest.raises(ValueError, match="at most 90 days"):
        make(retention_days=91)
    store = make()
    store.write([event(1), event(2, at=NOW + 10 * DAY)])
    clock[0] = NOW + 90 * DAY + 1
    assert [r["request_id"] for r in store.training_rows("documind")] == ["r2"]  # even before the purge runs
    assert store.purge() == 1
    assert store.count("documind") == 1


@pytest.mark.parametrize(
    ("kind", "code", "left"),
    [
        ("conversation", "c1", ["r2", "r3"]),
        ("source", "d2", ["r1", "r3"]),
        ("run", "run3", ["r1", "r2"]),
        ("user", "u1", ["r3"]),
    ],
)
def test_a_deletion_removes_the_records_and_they_cannot_come_back(make, clock, kind, code, left):
    events = [event(1), event(2, links=Links("u1", "c2", ("d1", "d2"))), event(3, links=Links("u2", "c3", ()))]
    store = make()
    store.write(events)
    assert store.delete("documind", kind, code) == 3 - len(left)
    assert [r["request_id"] for r in store.training_rows("documind")] == left
    # the same records again, as from a retry or a restored backup
    gone = [e for e in events if e.request_id not in left]
    store.write(gone)
    assert [r["request_id"] for r in store.training_rows("documind")] == left


def test_a_user_who_deleted_everything_can_carry_on(make, clock):
    store = make()
    store.write([event(1)])
    store.delete("documind", "user", "u1")
    store.write([event(2, at=NOW + 60)])
    assert [r["request_id"] for r in store.training_rows("documind")] == ["r2"]


def test_tenants_never_see_or_delete_each_others_records(make):
    store = make()
    store.write([event(1), event(2, tenant="other")])
    assert store.delete("other", "conversation", "c1") == 0
    assert [r["request_id"] for r in store.training_rows("documind")] == ["r1"]
    assert [r["request_id"] for r in store.training_rows("other")] == ["r2"]


def test_a_failed_batch_leaves_nothing_behind(make):
    store = make()
    with pytest.raises(Exception, match=r"(?i)constraint|duplicate"):
        store.write([event(1), event(1)])
    assert store.count("documind") == 0


@pytest.mark.parametrize("side", [0, 1], ids=["the request", "the reply"])
def test_what_the_scrubber_was_not_sure_of_is_never_learnt_from(make, tmp_path, side):
    """Whatever it handed over: the store is where every training job starts."""

    def unsure(run, request, reply):
        sides = [Scrubbed("shown <X>", "learn this", ()), Scrubbed("shown <Y>", "learn that", ())]
        if run == "run2":
            sides[side] = Scrubbed("shown <Z>", "learn this too", ("PERSON",), ("number", "name", "name"))
        return tuple(sides)

    store = make(unsure)
    store.write([event(1, task=None), event(2, task=None), event(3, task=None, route="shadow:s", shadow_of="r2")])
    assert [r["request_id"] for r in store.training_rows("documind")] == ["r1"]
    sure, doubtful = store.calls("documind", "web")
    assert sure["request"] and sure["text_code"] and doubtful["request"] is doubtful["text_code"] is None
    (step,) = [c for c in store.run("documind", "web", "run2") if c["id"] == "r2"]  # people still see it, and why
    assert step["request"].startswith("shown") and step["reply"] and step["doubts"] == '["name", "number"]'
    store.close()
    assert b"learn this too" not in on_disk(tmp_path)


def test_the_piles_are_counted_for_one_app_of_one_tenant(make, clock):
    about = {"run1": (), "run2": ("name",), "run3": ("name", "address"), "run4": None, "run9": ("language",)}

    def scrubber(run, request, reply):
        doubts = about[run]
        return None if doubts is None else (Scrubbed("x", "x", (), doubts), Scrubbed("y", "y", ()))

    store = make(scrubber)
    store.write([event(n) for n in range(1, 5)])
    store.write([event(5, run="run1", keep=Keep.METADATA), event(6, run="run1", status=500)])
    store.write([event(7, run="run1", shadow_of="r1", route="shadow:s")])  # a copy nobody saw is no call
    store.write([event(8, run="run9", tenant="other"), event(9, run="run9", app="two")])
    assert store.piles("documind", "web") == {
        "sure": 1, "not_sure": 2, "not_safely_scrubbed": 1, "counts_only": 2,
        "not_sure_about": {"address": 1, "name": 2},
    }  # fmt: skip
    assert store.piles("other", "web")["not_sure_about"] == {"language": 1}
    clock[0] = NOW + 91 * DAY
    assert not any(store.piles("documind", "web").values())


def test_a_file_from_before_there_were_doubts_still_opens(make, tmp_path):
    store = make()
    store.write([event(1)])
    store.close()
    with duckdb.connect(str(tmp_path / "t.duckdb")) as db:
        db.execute("ALTER TABLE requests DROP COLUMN doubts")
        db.execute("ALTER TABLE texts ALTER COLUMN train SET NOT NULL")
    store = make(lambda *_: (Scrubbed("x", "x", (), ("name",)), Scrubbed("y", "y", ())))
    store.write([event(2)])
    assert [r["request_id"] for r in store.training_rows("documind")] == ["r1"]
    assert store.piles("documind", "web")["sure"] == store.piles("documind", "web")["not_sure"] == 1


def test_token_counts():
    assert token_counts(b'{"usage":{"prompt_tokens": 12,"total_tokens":15,"completion_tokens":3}}') == (12, 3)
    assert token_counts(b"data: [DONE]") == (None, None)


def test_deleted_text_is_gone_from_the_file_too(make, tmp_path):
    def unique(run, request, reply):
        text = f"stand-in text of {run} " * 200
        return Scrubbed(text, text, ()), Scrubbed(text, text, ())

    store = make(unique)
    store.write([event(n) for n in range(1, 30)])
    store.delete("documind", "conversation", "c7")
    store.close()
    left = on_disk(tmp_path)
    assert b"stand-in text of run8 " in left
    assert b"stand-in text of run7 " not in left


def test_a_students_own_answers_never_train_the_next_one(make):
    store = make()
    store.write([event(1), event(2, route="student:s1"), event(3, route="shadow:s1", shadow_of="r1"), event(4)])
    store.write([event(5, route="escalated:s1")])  # here the original answered after all
    assert [r["request_id"] for r in store.training_rows("documind")] == ["r1", "r4", "r5"]
    assert store.count("documind") == 5


def test_an_answer_from_the_cache_is_counted_and_never_trains_anybody(make):
    """It was written for an earlier request, maybe one in other words. Nor does a route nobody thought of."""
    store = make()
    store.write([event(1), event(2, route="cache", upstream_ms=None), event(3, route="something-new")])
    assert [r["request_id"] for r in store.training_rows("documind")] == ["r1"]
    assert store.count("documind") == 3


def test_a_deletion_that_could_not_rewrite_the_file_is_finished_by_the_next_try(make, tmp_path, monkeypatch):
    store = make(lambda *_: (Scrubbed("x", "left-behind", ()),) * 2)
    store.write([event(n) for n in range(50)])

    def full(self):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(TraceStore, "_compact", full)
        with pytest.raises(OSError, match="disk full"):
            store.delete("documind", "user", "u1")
    assert store.delete("documind", "user", "u1") == 0
    store.close()
    assert b"left-behind" not in on_disk(tmp_path)


def test_another_program_in_the_gap_of_the_swap_costs_one_try(make, monkeypatch):
    store, connect, tries = make(), duckdb.connect, []
    store.write([event(1), event(2)])

    def taken_once(path):
        tries.append(path)
        if len(tries) == 1:
            raise duckdb.IOException("in use")
        return connect(path)

    monkeypatch.setattr(duckdb, "connect", taken_once)
    with pytest.raises(duckdb.IOException):
        store.delete("documind", "conversation", "c1")
    assert store.count("documind") == 1  # it was deleted, and the store is back
    store.write([event(3)])
    assert store.count("documind") == 2
    store.close()
    with pytest.raises(duckdb.ConnectionException):  # closed on purpose stays closed
        store.purge()


def test_a_crash_before_the_file_was_rewritten_is_made_good_at_the_next_start(make, tmp_path, monkeypatch):
    store = make(lambda *_: (Scrubbed("x", "left-behind", ()),) * 2)
    store.write([event(n) for n in range(50)])
    with monkeypatch.context() as m:
        m.setattr(TraceStore, "_compact", lambda self: None)
        store.delete("documind", "user", "u1")
    store.close()
    make().close()
    assert b"left-behind" not in on_disk(tmp_path)


def test_an_error_inside_a_deletion_does_not_block_the_store(make):
    store = make()
    store.write([event(1), event(2)])
    store._db.execute("ALTER TABLE sources RENAME TO away")
    with pytest.raises(duckdb.Error):
        store.delete("documind", "conversation", "c1")
    store._db.execute("ALTER TABLE away RENAME TO sources")
    store.write([event(3)])
    assert store.count("documind") == 3
    assert store.delete("documind", "conversation", "c1") == 1
    assert store.count("documind") == 2


def test_a_deletion_does_not_wait_for_the_scrubber_and_still_reaches_what_it_is_working_on(make):
    working, go = threading.Event(), threading.Event()

    def slow(*_):
        working.set()
        go.wait(10)
        return scrub(*_)

    store = make(slow)
    writer = threading.Thread(target=store.write, args=([event()],))
    writer.start()
    assert working.wait(10)
    started = time.monotonic()
    store.delete("documind", "conversation", "c1")
    assert time.monotonic() - started < 5
    go.set()
    writer.join()
    assert store.count("documind") == 0


def test_an_exported_copy_can_ask_what_it_may_no_longer_use(make, clock):
    store = make()
    store.write([event(1), event(2), event(3, at=NOW - 89 * DAY), event(4, tenant="other")])
    assert store.gone("documind", ["r1", "r2", "r3"]) == set()
    store.delete("documind", "conversation", "c1")
    clock[0] += 2 * DAY
    assert store.gone("documind", ["r1", "r2", "r3", "r4", "never"]) == {"r1", "r3", "r4", "never"}
