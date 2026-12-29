import os
import random
import shutil
import sys
import threading
import time
from pathlib import Path

import duckdb
import pytest
from distill_core.events import CaptureEvent, Keep, Links
from distill_core.store import DAY, LATER, Scrubbed, TraceStore, token_counts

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


def test_a_text_there_was_no_room_for_says_so(make):
    store = make()
    store.write([event(1, request_body=None, response_body=None), event(2, keep=Keep.METADATA)])
    assert [r["no_text"] for r in store.calls("documind", "web")] == ["too much at once", "counts only"]


def test_half_a_character_in_a_name_costs_no_record(make):
    store = make()
    store.write([event(1, model="big\ud800", task="\udfffrewrite", run="r\ud800"), event(2, model="größe")])
    assert [r["model"] for r in store.calls("documind", "web")] == ["big?", "größe"]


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


def test_a_document_that_was_named_late_takes_the_whole_run_with_it(make, clock):
    """An agent reads it, and its app names it with the next call only. The first one has its words all the same."""
    links = {"named": Links("u1", "c1", ("d9",)), "not yet": Links("u1", "c1", ())}
    store = make()
    store.write([
        event(1, run="a", links=links["not yet"]), event(2, run="a", links=links["named"]),
        event(3, run="b", links=links["not yet"]), event(4, run="a", links=links["not yet"], app="another"),
        event(5, run="a", links=links["not yet"], tenant="other"),
    ])  # fmt: skip
    assert store.delete("documind", "source", "d9") == 2
    assert store.found("documind", ["r1", "r2", "r3", "r4"]).keys() == {"r3", "r4"} and store.count("other") == 1
    clock[0] = NOW + 60
    late = [
        event(6, run="a", links=links["not yet"], at=NOW - 1),
        event(7, run="a", links=links["not yet"], at=NOW + 50),
    ]
    store.write(late)
    assert store.found("documind", ["r6", "r7"]).keys() == {"r7"}  # it was on its way, and a new one


def test_the_rest_of_a_run_goes_whichever_of_its_calls_comes_first(make):
    """The one that names the document may be the last to arrive, long after the deletion."""
    alone, named = event(1, run="a", links=Links("u1", "c1", ())), event(2, run="a", links=Links("u1", "c1", ("d9",)))
    for order in ([alone, named], [named, alone]):
        store = make()
        store.delete("documind", "source", "d9")
        for e in order:
            store.write([e])
        store.write([alone])  # sent again
        assert store.count("documind") == 0 and store.outcome("documind", "web", "a") == {}
        with store.transaction() as db:
            assert db.execute("SELECT count(*) FROM blocked WHERE kind = 'rest of a run'").fetchone() == (1,)
        store.close()


def test_a_user_who_deleted_everything_can_carry_on(make, clock):
    store = make()
    store.write([event(1)])
    store.delete("documind", "user", "u1")
    store.write([event(2, at=NOW + 60)])
    assert [r["request_id"] for r in store.training_rows("documind")] == ["r2"]


def test_all_of_an_app_since_a_moment_goes_and_what_is_on_its_way_with_it(make, clock):
    store = make()
    none = Links()  # nobody it could be found by: this deletion reaches it all the same
    store.write([
        event(1, at=NOW - 100, run="a"), event(2, at=NOW - 50, run="a", links=none), event(3, at=NOW - 10),
        event(4, at=NOW - 10, app="another"), event(5, at=NOW - 10, tenant="other"),
    ])  # fmt: skip
    assert store.note_outcome("documind", "web", "a", {"success": "true"})
    assert store.note_outcome("documind", "another", "run4", {"success": "true"})
    assert store.delete_since("documind", "web", NOW - 50) == 2
    assert store.found("documind", ["r1", "r2", "r3", "r4"]).keys() == {"r1", "r4"} and store.count("other") == 1
    assert store.outcome("documind", "web", "a") == {} and store.outcome("documind", "another", "run4")
    assert not store.note_outcome("documind", "web", "run3", {"success": "true"})
    clock[0] = NOW + 60
    late = [
        event(6, at=NOW - 51),
        event(7, at=NOW - 50, links=none, run_id=None),
        event(8, at=NOW),
        event(9, at=NOW + 1),
    ]
    store.write(late)
    assert store.found("documind", ["r6", "r7", "r8", "r9"]).keys() == {"r6", "r9"}  # before it, and after


def test_everything_means_the_calls_the_clock_put_into_the_future_too(make, clock):
    store = make()
    store.write([event(1, at=NOW + 500)])
    assert store.delete_since("documind", "web", 0.0) == 1
    store.write([event(2, at=NOW + 499)])
    assert store.count("documind") == 0 and store.knows("documind", "web") is False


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


def test_one_disk_error_does_not_end_the_recording(make, tmp_path):
    """After a failed fsync DuckDB refuses everything until the file is opened again, however well the disk is since."""

    class Invalidated:
        def execute(self, *_):
            raise duckdb.FatalException("the database has been invalidated because of a previous fatal error")

        def close(self):
            pass

    store = make()
    store.write([event(1)])
    store._db.close()
    store._db = Invalidated()
    store.write([event(2)])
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


def test_what_a_task_was_asked_in_a_time_leaves_out_copies_and_other_apps(make, clock):
    store = make()
    for e in (
        event(1, at=NOW - 3 * DAY),
        event(2, at=NOW - 2 * DAY, route="student:s1"),
        event(3, at=NOW - 2 * DAY, route="shadow:s1", shadow_of="r1"),
        event(4, at=NOW - 2 * DAY, route="cache", upstream_ms=None),
        event(5, at=NOW - 2 * DAY, route="escalated:s1", keep=Keep.METADATA),
        event(6, at=NOW - 2 * DAY, tenant="other"),
        event(7, at=NOW - 2 * DAY, app="phone"),
        event(8, at=NOW - 2 * DAY, task="title"),
        event(9, at=NOW),
    ):
        store.write([e])
    rows, calls, with_text = store.asked("documind", "web", "rewrite", NOW - 3 * DAY, NOW - DAY)
    assert ([r["id"] for r in rows], calls, with_text) == (["r2"], 2, 1)  # r1 came at the very start of it: not after
    assert (rows[0]["route"], rows[0]["at"], rows[0]["run"]) == ("student:s1", NOW - 2 * DAY, "run2")
    assert store.requests_of("documind", ["r2", "r5", "r6"]) == {"r2": "fake request"}
    clock[0] += 88.5 * DAY  # past its keeping time, purged or not
    assert store.asked("documind", "web", "rewrite", NOW - 3 * DAY, NOW - DAY) == ([], 0, 0)


def test_only_counts_are_known_when_no_text_was_kept(make):
    store = make(None)
    store.write([event(1), event(2)])
    assert store.asked("documind", "web", "rewrite", NOW - DAY, NOW) == ([], 2, 0)


def test_a_sample_takes_whole_days_of_people_or_none_of_them(make):
    """Drawn call by call, people with many calls would be in it more often than they were there."""
    store = make()
    store.write(
        [
            event(100 * person + n, at=NOW - DAY / 2 - n, links=Links(f"p{person}", None, ()))
            for person in range(30)
            for n in range(1 + person % 7)
        ]
    )
    store.write([event(9000 + n, at=NOW - DAY / 2 - n, links=Links("busy", None, ())) for n in range(50)])

    def per_person(**most):
        rows, calls, with_text = store.asked("documind", "web", "rewrite", NOW - DAY, NOW, **most)
        assert calls == with_text == 50 + sum(1 + p % 7 for p in range(30))
        assert [r["at"] for r in rows] == sorted(r["at"] for r in rows)
        people = [r["person"] for r in rows]
        return {p: people.count(p) for p in people}

    assert per_person()["busy"] == 20 and len(per_person()) == 31
    some = per_person(most=60, each=3)
    whole = [p for p, n in some.items() if n == (3 if p == "busy" else min(3, 1 + int(p[1:]) % 7))]
    assert sum(some.values()) == 60 and len(some) - len(whole) <= 1  # the last one may be cut
    assert per_person(most=60, each=3) == some


def test_what_was_told_of_a_task_comes_with_its_time_and_its_person(make, clock):
    store = make()
    store.write([event(1), event(2, links=Links("u2", None, ())), event(3, task="title"), event(4, tenant="other")])
    for run in ("run1", "run2", "run3"):
        assert store.note_outcome("documind", "web", run, {"success": "true"})
    clock[0] += 10
    store.note_outcome("documind", "web", "run2", {"success": "false"})
    got = store.outcomes_between("documind", "web", "rewrite", NOW - DAY, NOW + 10)
    assert sorted((o["run"], o["kind"], o["value"], o["at"], o["person"]) for o in got) == [
        ("run1", "success", "true", NOW, "u1"),
        ("run2", "success", "false", NOW + 10, "u2"),
    ]
    assert store.outcomes_between("documind", "web", "rewrite", NOW, NOW + 5) == []
    store.delete("documind", "user", "u2")
    assert [o["run"] for o in store.outcomes_between("documind", "web", "rewrite", 0, NOW + 99)] == ["run1"]


def test_what_was_deleted_while_the_clock_was_behind_stays_out_when_it_is_right_again(make, clock):
    """An app may send its history again. What it says there about times is right."""
    store = make()
    theirs = [event(n, NOW - n, route="import") for n in (1, 2)]
    store.write(theirs)
    store.close()
    clock[0] = NOW - 3 * 3600
    store = make()
    assert store.delete("documind", "user", "u1") == 2
    store.close()
    for _ in range(2):
        store = make()
        store.write([*theirs, event(3, NOW + 5, route="import")])
        assert store.count("documind") == 1  # they may carry on
        store.close()
        clock[0] = NOW + 10


def test_what_became_of_a_run_goes_when_its_call_comes_after_the_deletion(make):
    """The call was still open when its person was deleted, and the app had already said how it went."""
    store = make()
    assert store.note_outcome("documind", "web", "run1", {"success": "false"})
    store.delete("documind", "user", "u1")
    store.write([event(1)])
    assert store.count("documind") == 0 and store.outcome("documind", "web", "run1") == {}
    assert not store.note_outcome("documind", "web", "run1", {"success": "true"})
    store.write([event(2, run="run1", links=Links("u1", "c1", ("d1",)))])  # once is enough
    with store.transaction() as db:
        assert db.execute("SELECT count(*) FROM blocked WHERE kind = 'outcome'").fetchone() == (1,)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows lets nobody swap an open file")
def test_a_file_that_another_server_has_swapped_is_opened_again(make, tmp_path):
    """Or this one would write into a file that nobody sees any more, and call that done."""
    store = make()
    store.write([event(1), event(2, links=Links("u2", "c2", ("d2",)))])
    with store.transaction() as db:
        db.execute("SELECT 1")
    store.close()
    other = tmp_path / "other.duckdb"
    shutil.copy(tmp_path / "t.duckdb", other)
    theirs = TraceStore(other, scrub, clock=lambda: NOW)
    theirs.delete("documind", "user", "u1")
    theirs.close()
    store = make()
    assert store.count("documind") == 2
    os.replace(other, tmp_path / "t.duckdb")
    assert store.count("documind") == 1


def everything(store):
    asked = ("SELECT * FROM requests", "SELECT * FROM sources", "SELECT * FROM outcomes", "SELECT * FROM texts")
    with store.transaction() as db:
        return [sorted(db.execute(sql).fetchall(), key=repr) for sql in asked]


@pytest.mark.parametrize("seed", range(6))
def test_a_batch_leaves_what_one_after_the_other_would(seed):
    """Deletions that came before their records, imports that come twice, two customers with the same names."""
    r = random.Random(seed)
    events = []
    for n in range(60):
        links = Links(
            r.choice([None, "u1", "u2"]),
            r.choice([None, "c1", "c2", "c3"]),
            tuple(r.sample(["d1", "d2"], r.randint(0, 2))),
        )
        what = {"at": NOW - r.randint(0, 9), "tenant": r.choice("ab"), "run": f"run{r.randint(1, 40)}", "links": links}
        again = r.random() < 0.3
        events.append(event(r.randint(1, 4) if again else 100 + n, route="import" if again else "original", **what))
    gone = [("a", "user", "u1"), ("a", "conversation", "c1"), ("b", "source", "d2"), ("b", "run", "run7")]
    stores = [TraceStore(":memory:", scrub, clock=lambda: NOW - 5) for _ in range(3)]
    for store in stores:
        for n in range(1, 41):
            assert store.note_outcome("a", "web", f"run{n}", {"success": "true"})
        for tenant, kind, code in gone:
            store.delete(tenant, kind, code)
        store.delete_since("b", "web", NOW - 7)
    together, one_by_one, in_two_steps = stores
    together.write(events)
    for e in events:
        one_by_one.write([e])
    assert everything(together) == everything(one_by_one)
    in_two_steps.write([e for e in events if e.route == "import"])
    for e in in_two_steps.write_counts([e for e in events if e.route != "import"]):
        in_two_steps.add_text(e)
    assert everything(together) == everything(in_two_steps)
    assert 0 < together.count("a") + together.count("b") < len(events)
    for store in stores:
        store.close()


def test_a_batch_with_one_bad_record_keeps_none_of_it(make):
    store = make()
    store.write([event(1)])
    with pytest.raises(duckdb.Error):
        store.write([event(2), event(1), event(3)])
    assert store.count("documind") == 1
    store.write([event(2), event(3)])
    assert store.count("documind") == 3


def test_counts_are_there_at_once_and_the_text_follows(make):
    store = make()
    private, cut_off = event(2, keep=Keep.OFF), event(3, completed=False)
    later = store.write_counts([event(1), private, cut_off, event(4, keep=Keep.METADATA)])
    assert [e.request_id for e in later] == ["r1"]
    assert store.found("documind", ["r1", "r2", "r3", "r4"]) == {
        "r1": LATER,
        "r3": "no whole answer",
        "r4": "counts only",
    }
    assert everything(store)[3] == []
    store.add_text(later[0])
    assert store.found("documind", ["r1"]) == {"r1": None}
    assert [r["request"] for r in store.training_rows("documind")] == ["fake request"]


@pytest.mark.parametrize("when", ["before", "during"])
def test_a_text_never_comes_back_to_a_record_that_was_deleted(make, when):
    scrubbed = []

    def slowly(run, request, reply):
        scrubbed.append(run)
        store.delete("documind", "conversation", "c1")
        return scrub(run, request, reply)

    store = make(slowly)
    (later,) = store.write_counts([event(1)])
    if when == "before":
        store.delete("documind", "conversation", "c1")
    store.add_text(later)
    assert len(scrubbed) == (when == "during")  # what nobody keeps is not looked at either
    assert store.count("documind") == 0 and everything(store)[3] == []


def test_a_text_is_added_once_and_only_when_it_is_clean(make):
    says = [None, scrub("", b"", b"")]
    store = make(lambda *_: says.pop(0))
    (later,) = store.write_counts([event(1)])
    store.add_text(later)
    store.add_text(later)  # asked again, it doesn't get a second look
    assert store.found("documind", ["r1"]) == {"r1": "not safely scrubbed"} and len(says) == 1
