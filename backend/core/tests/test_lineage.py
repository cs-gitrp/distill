"""Which models a deletion reaches (ADR-0022)."""

from pathlib import Path

import pytest
from distill_core.events import CaptureEvent, Keep, Links
from distill_core.lineage import KINDS, Lineage, NotNow, Plan
from distill_core.store import DAY, FIND, Scrubbed, TraceStore

NOW = 1_800_000_000.0


def scrub(run, request, reply):
    return Scrubbed("<X>", "fake request", ()), Scrubbed("<Y>", "fake reply", ())


def event(n, user="asha", at=NOW, **changes):
    values = {
        "request_id": f"r{n}", "tenant": "documind", "app": "web", "at": at, "endpoint": "chat/completions",
        "model": "m", "route": "original", "status": 200, "streamed": False, "completed": True, "total_ms": 1.0,
        "upstream_ms": 1.0, "overhead_ms": 0.1, "first_byte_ms": 1.0, "keep": Keep.CONTENT, "run_id": f"run{n}",
        "task": "rewrite", "links": Links(user, f"talk{n}", (f"doc{n}",)), "request_body": b"{}",
        "response_body": b"{}", "usage_tail": b"",
    }  # fmt: skip
    return CaptureEvent(**(values | changes))


def plan(name="rewrite-1", **changes):
    about = {"tenant": "documind", "app": "web", "task": "rewrite", "base": "small", "dataset": "sha256:d"}
    return Plan(**(about | {"files": "a private Kaggle dataset", "name": name} | changes))


@pytest.fixture
def clock():
    return [NOW]


@pytest.fixture
def store(tmp_path, clock):
    s = TraceStore(tmp_path / "t.duckdb", scrub, clock=lambda: clock[0])
    yield s
    s.close()


@pytest.fixture
def lineage(store):
    return Lineage(store)


def begin(lineage, name="rewrite-1", records=("r1", "r2"), **changes):
    start = lineage.begin(plan(name, **changes), records)
    lineage.ready("documind", name, start.ticket, f"sha256:{name}")
    return start


def one(lineage, name="rewrite-1"):
    return next(m for m in lineage.models("documind") if m["name"] == name)


def test_before_training_the_store_says_what_may_not_be_used_any_more(store, lineage):
    store.write(
        [
            event(1),
            event(2, "ben"),
            event(3, "cleo"),
            event(4, at=NOW - 91 * DAY),
            event(5, tenant="somebody else"),
            event(6, app="another app"),
            event(7, route="student:rewrite-0"),
            event(8, route="cache"),
            event(9, route="shadow:rewrite-0", shadow_of="r1"),
            event(10, keep=Keep.METADATA),
        ]
    )
    store.delete("documind", "user", "cleo")
    start = lineage.begin(plan(), [f"r{n}" for n in range(1, 11)] + ["never seen"])
    assert start.leave_out == {"r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "never seen"}
    assert (start.records, start.people) == (2, 2)


def test_it_allows_just_what_a_training_set_can_be_made_from(store, lineage):
    routes = ("original", "import", "escalated:rewrite-0", "student:rewrite-0", "cache", "something new")
    store.write([event(n, route=route) for n, route in enumerate(routes)])
    every = {f"r{n}" for n in range(len(routes))}
    can = {r["request_id"] for r in store.training_rows("documind")}
    assert every - lineage.begin(plan(), every).leave_out == can == {"r0", "r1", "r2"}


@pytest.mark.parametrize(
    "kind, code", [("user", "ben"), ("conversation", "talk2"), ("source", "doc2"), ("run", "run2")]
)
def test_a_deletion_reaches_the_models_that_learned_from_it(store, lineage, clock, kind, code):
    store.write([event(1), event(2, "ben"), event(3, "cleo")])
    begin(lineage, "with")
    begin(lineage, "without", ["r1", "r3"])
    assert lineage.who_learned_from("documind", kind, code) == ["with"]
    clock[0] += DAY
    store.delete("documind", kind, code)
    assert (one(lineage, "with")["deletions"], one(lineage, "without")["deletions"]) == (1, 0)
    assert lineage.must_go() == {("documind", "with"): NOW + 8 * DAY}
    (report,) = lineage.deletions("documind")
    assert (report["kind"], report["removed"], report["done"]) == (kind, 1, None)
    assert [m["name"] for m in report["models"]] == ["with"]


def test_everything_that_can_be_deleted_is_on_the_list():
    assert set(KINDS) == set(FIND)


def test_deletions_from_before_a_training_dont_count_against_it(store, lineage, clock):
    """Somebody deletes everything and goes on using the app: what came after may be learned from."""
    store.write([event(1), event(2, "ben")])
    clock[0] += DAY
    store.delete("documind", "user", "ben")
    clock[0] += DAY
    store.write([event(3, "ben", at=clock[0])])
    begin(lineage, records=["r1", "r3"])
    assert lineage.must_go() == {}
    clock[0] += DAY
    store.delete("documind", "user", "ben")
    assert lineage.must_go() == {("documind", "rewrite-1"): NOW + 10 * DAY}


def test_asking_for_the_same_deletion_again_moves_no_date(store, lineage, clock):
    store.write([event(1), event(2, "ben")])
    begin(lineage)
    store.delete("documind", "user", "ben")
    clock[0] += 3 * DAY
    store.delete("documind", "user", "ben")
    assert one(lineage)["deletions"] == 1
    assert lineage.must_go() == {("documind", "rewrite-1"): NOW + 7 * DAY}
    (report,) = lineage.deletions("documind")
    assert (report["removed"], report["models"][0]["replace_by"]) == (1, NOW + 7 * DAY)


def test_a_deletion_still_finds_the_model_when_the_records_are_long_gone(store, lineage, clock):
    store.write([event(1), event(2, "ben")])
    begin(lineage)
    clock[0] += 100 * DAY
    assert store.purge() == 2
    assert store.delete("documind", "user", "ben") == 0
    assert ("documind", "rewrite-1") in lineage.must_go()


def test_another_tenants_deletion_reaches_nothing_here(store, lineage):
    store.write([event(1), event(2, tenant="other", user="asha")])
    begin(lineage, records=["r1"])
    store.delete("other", "user", "asha")
    assert lineage.must_go() == {} and lineage.deletions("documind") == [] and lineage.models("other") == []
    assert lineage.who_learned_from("other", "user", "asha") == []


def test_the_list_says_nothing_to_whoever_opens_it(store, lineage):
    links = Links("code-of-asha", "code-of-talk", ("code-of-doc",))
    store.write([event(1, links=links, run_id="run-of-asha"), event(2, links=links, run_id="another")])
    begin(lineage, "a")
    begin(lineage, "b")
    with store.transaction() as db:
        marks = {name: db.execute("SELECT mark FROM learned_from WHERE model = ?", [name]).fetchall() for name in "ab"}
    assert len(marks["a"]) == len(set(marks["a"])) == 5  # not how often: asha, the talk, the document, two runs
    assert not set(marks["a"]) & set(marks["b"])
    assert "asha" not in str(marks)


def test_a_deletion_is_done_when_the_last_file_is_gone(store, lineage, clock):
    store.write([event(1), event(2, "ben")])
    begin(lineage, "a")
    begin(lineage, "b")
    store.delete("documind", "user", "ben")
    with pytest.raises(NotNow, match="still needed"):
        lineage.files_are_gone("documind", "a")
    for name in "ab":
        assert lineage.deletions("documind")[0]["done"] is None
        clock[0] += DAY
        lineage.end("documind", name, "replaced")
        clock[0] += DAY
        lineage.files_are_gone("documind", name)
    assert lineage.must_go() == {}
    (report,) = lineage.deletions("documind")
    assert report["done"] == NOW + 4 * DAY and len(report["models"]) == 2


def test_the_list_goes_with_the_model_and_the_report_stays(store, lineage, tmp_path):
    store.write([event(1), event(2, "ben")])
    begin(lineage)
    store.delete("documind", "user", "ben")
    lineage.end("documind", "rewrite-1", "replaced")
    with store.transaction() as db:
        before = {r[0] for r in db.execute("SELECT mark FROM learned_from").fetchall()}
    lineage.files_are_gone("documind", "rewrite-1")
    lineage.files_are_gone("documind", "rewrite-1")  # said twice
    store.purge()
    with store.transaction() as db:
        after = {r[0] for r in db.execute("SELECT mark FROM learned_from").fetchall()}
    assert len(before) == 8 and len(after) == 1
    assert [m["name"] for m in lineage.deletions("documind")[0]["models"]] == ["rewrite-1"]
    store.close()
    on_disk = b"".join(p.read_bytes() for p in Path(tmp_path).iterdir())
    assert not [m for m in before - after if m.encode() in on_disk]


def test_a_job_that_stopped_begins_again_and_its_old_weights_dont_count(store, lineage):
    store.write([event(1), event(2, "ben")])
    first = lineage.begin(plan(), ["r1", "r2"])
    store.delete("documind", "user", "ben")
    second = lineage.begin(plan(), ["r1", "r2"])
    assert second.leave_out == {"r2"}
    with pytest.raises(NotNow, match="begun again"):
        lineage.ready("documind", "rewrite-1", first.ticket, "sha256:old")
    assert lineage.known() == set()
    lineage.ready("documind", "rewrite-1", second.ticket, "sha256:new")
    lineage.ready("documind", "rewrite-1", second.ticket, "sha256:new")  # the answer got lost, so it says it again
    assert lineage.known() == {("documind", "rewrite-1")} and lineage.must_go() == {}


def test_a_name_is_used_once(store, lineage):
    store.write([event(1), event(2)])
    start = begin(lineage)
    for again in (lambda: lineage.begin(plan(), ["r1"]), lambda: lineage.begin_made_up(plan())):
        with pytest.raises(NotNow, match="another name"):
            again()
    with pytest.raises(NotNow, match="finished"):
        lineage.ready("documind", "rewrite-1", start.ticket, "sha256:others")
    lineage.end("documind", "rewrite-1", "replaced")
    assert lineage.known() == set()
    with pytest.raises(NotNow, match="another name"):
        lineage.begin(plan(), ["r1"])


def test_there_is_no_model_without_a_word_about_its_records(store, lineage):
    store.write([event(1)])
    with pytest.raises(NotNow, match="made-up"):
        lineage.begin(plan(), [])
    store.delete("documind", "user", "asha")
    with pytest.raises(NotNow, match="none of these"):
        lineage.begin(plan(), ["r1"])
    assert lineage.models("documind") == []
    with pytest.raises(NotNow, match="ever begun"):
        lineage.end("documind", "rewrite-1", "failed")


def test_a_model_of_made_up_data_is_written_down_too(store, lineage):
    store.write([event(1)])
    start = lineage.begin_made_up(plan())
    lineage.ready("documind", "rewrite-1", start.ticket, "sha256:w")
    store.delete("documind", "user", "asha")
    m = one(lineage)
    assert (m["made_up"], m["records"], m["people"], m["deletions"], m["replace_by"]) == (True, 0, 0, 0, None)
    assert "salt" not in m


def test_a_refused_start_leaves_the_old_one_as_it_was(store, lineage):
    store.write([event(1)])
    first = lineage.begin(plan(), ["r1"])
    with pytest.raises(NotNow):
        lineage.begin(plan(), ["never seen"])
    lineage.ready("documind", "rewrite-1", first.ticket, "sha256:w")
    assert lineage.who_learned_from("documind", "user", "asha") == ["rewrite-1"]


def test_it_is_all_there_after_a_restart(tmp_path, clock):
    store = TraceStore(tmp_path / "t.duckdb", scrub, clock=lambda: clock[0])
    store.write([event(1), event(2, "ben")])
    begin(Lineage(store))
    store.delete("documind", "user", "ben")  # rewrites the file
    store.close()
    store = TraceStore(tmp_path / "t.duckdb", scrub, clock=lambda: clock[0])
    lineage = Lineage(store, replace_within_days=2)
    assert lineage.must_go() == {("documind", "rewrite-1"): NOW + 2 * DAY}
    store.close()


@pytest.mark.parametrize("days", [0, -1, 31, float("nan")])
def test_the_time_to_replace_a_model_has_a_limit(store, days):
    with pytest.raises(ValueError, match="within 30 days"):
        Lineage(store, days)
