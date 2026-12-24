from pathlib import Path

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
