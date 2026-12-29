"""Which models a deletion reaches (ADR-0022)."""

import subprocess
import sys
from pathlib import Path

import pytest
from distill_core.events import CaptureEvent, Keep, Links
from distill_core.lineage import KINDS, Lineage, NotNow, Plan
from distill_core.store import DAY, FIND, Scrubbed, TraceStore

NOW = 1_800_000_000.0
SERVED = ("documind", "served-rewrite-1")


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
    about = {"tenant": "documind", "app": "web", "task": "rewrite", "base": "small", "dataset": "sha256:d", "plan": "p"}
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


def ready(lineage, start, name="rewrite-1", weights=None, served=None):
    lineage.ready("documind", "web", name, start.ticket, weights or f"sha256:{name}", served or f"served-{name}")


def begin(lineage, name="rewrite-1", records=("r1", "r2"), served=None):
    start = lineage.begin(plan(name), records)
    ready(lineage, start, name, served=served)
    return start


def until(lineage):
    """Until when each model may answer that hasn't ended."""
    return {who: m.replace_by for who, some in lineage.finished().items() for m in some if not m.ended}


def one(lineage, name="rewrite-1"):
    return next(m for m in lineage.models("documind", "web") if m["name"] == name)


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
    assert lineage.who_learned_from("documind", "web", kind, code) == ["with"]
    clock[0] += DAY
    store.delete("documind", kind, code)
    assert (one(lineage, "with")["deletions"], one(lineage, "without")["deletions"]) == (1, 0)
    assert until(lineage) == {("documind", "served-with"): NOW + 8 * DAY, ("documind", "served-without"): None}
    (report,) = lineage.deletions("documind")
    assert (report["kind"], report["removed"], report["done"]) == (kind, 1, None)
    assert [m["name"] for m in report["models"]] == ["with"]


def test_a_document_that_only_another_call_of_the_run_named_reaches_the_model_too(store, lineage):
    """The store deletes the whole run then, so a model that learned from any call of it has to be replaced."""
    first = event(1, run_id="a", links=Links("asha", "talk1", ()))
    store.write(
        [first, event(2, run_id="a"), event(3, run_id="a", app="another app", links=Links("ben", "t", ("d9",)))]
    )
    begin(lineage, "with", ["r1"])
    assert lineage.who_learned_from("documind", "web", "source", "doc2") == ["with"]
    assert lineage.who_learned_from("documind", "web", "source", "d9") == []  # that app has a run "a" of its own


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
    assert until(lineage) == {SERVED: None}
    clock[0] += DAY
    store.delete("documind", "user", "ben")
    assert until(lineage) == {SERVED: NOW + 10 * DAY}


def test_asking_for_the_same_deletion_again_moves_no_date(store, lineage, clock):
    store.write([event(1), event(2, "ben")])
    begin(lineage)
    store.delete("documind", "user", "ben")
    clock[0] += 3 * DAY
    store.delete("documind", "user", "ben")
    assert one(lineage)["deletions"] == 1
    assert until(lineage) == {SERVED: NOW + 7 * DAY}
    (report,) = lineage.deletions("documind")
    assert (report["removed"], report["models"][0]["replace_by"]) == (1, NOW + 7 * DAY)


def test_a_deletion_still_finds_the_model_when_the_records_are_long_gone(store, lineage, clock):
    store.write([event(1), event(2, "ben")])
    begin(lineage)
    clock[0] += 100 * DAY
    assert store.purge() == 2
    assert store.delete("documind", "user", "ben") == 0
    assert until(lineage) == {SERVED: NOW + 107 * DAY}


def test_another_tenants_deletion_reaches_nothing_here(store, lineage):
    store.write([event(1), event(2, tenant="other", user="asha")])
    begin(lineage, records=["r1"])
    store.delete("other", "user", "asha")
    assert (
        until(lineage) == {SERVED: None}
        and lineage.deletions("documind") == []
        and lineage.models("other", "web") == []
    )
    assert lineage.who_learned_from("other", "web", "user", "asha") == []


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
        lineage.files_are_gone("documind", "web", "a")
    for name in "ab":
        assert lineage.deletions("documind")[0]["done"] is None
        clock[0] += DAY
        lineage.end("documind", "web", name, "replaced")
        clock[0] += DAY
        lineage.files_are_gone("documind", "web", name)
    assert until(lineage) == {}
    (report,) = lineage.deletions("documind")
    assert report["done"] == NOW + 4 * DAY and len(report["models"]) == 2


def test_the_list_goes_with_the_model_and_the_report_stays(store, lineage, tmp_path):
    store.write([event(1), event(2, "ben")])
    begin(lineage)
    store.delete("documind", "user", "ben")
    lineage.end("documind", "web", "rewrite-1", "replaced")
    with store.transaction() as db:
        before = {r[0] for r in db.execute("SELECT mark FROM learned_from").fetchall()}
    lineage.files_are_gone("documind", "web", "rewrite-1")
    lineage.files_are_gone("documind", "web", "rewrite-1")  # said twice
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
        ready(lineage, first)
    assert until(lineage) == {}
    ready(lineage, second)
    ready(lineage, second)  # the answer got lost, so it says it again
    assert until(lineage) == {SERVED: None}


def test_weights_that_a_stopped_job_may_have_left_still_have_to_go(store, lineage):
    """It trained, and stopped before it could say so. The next start must not hide that somebody is in those files."""
    store.write([event(1), event(2, "ben")])
    assert lineage.begin(plan(), ["r1", "r2"]).earlier == ()
    store.delete("documind", "user", "ben")
    assert lineage.begin(plan(), ["r1", "r2"]).earlier == ("rewrite-1.start1",)
    ready(lineage, lineage.begin(plan(), ["r1", "r2"]))
    (report,) = lineage.deletions("documind")
    assert report["done"] is None and [m["name"] for m in report["models"]] == ["rewrite-1.start1"]
    lineage.files_are_gone("documind", "web", "rewrite-1.start1")
    assert lineage.deletions("documind")[0]["done"] is not None
    # a start on made-up data leaves nobody behind
    lineage.begin_made_up(plan("other"))
    assert lineage.begin_made_up(plan("other")).earlier == ()


def test_what_is_built_on_a_model_inherits_its_people(store, lineage):
    store.write([event(1), event(2, "ben"), event(3, "cleo")])
    begin(lineage, "a", ["r1", "r2"])
    for name, base, records in (("b", "served-a", ["r3"]), ("c", "b", None)):
        asked = plan(name, base=base)
        ready(lineage, lineage.begin(asked, records) if records else lineage.begin_made_up(asked), name)
    assert lineage.who_learned_from("documind", "web", "user", "ben") == ["c", "b", "a"]
    assert not one(lineage, "c")["made_up"]
    store.delete("documind", "user", "ben")
    assert [one(lineage, n)["deletions"] for n in "abc"] == [1, 1, 1]
    with pytest.raises(NotNow, match="nothing is built on it"):
        lineage.begin(plan("d", base="b"), ["r3"])
    # the first model's list is needed for as long as something built on it exists
    lineage.end("documind", "web", "a", "replaced")
    lineage.files_are_gone("documind", "web", "a")
    assert lineage.who_learned_from("documind", "web", "user", "asha") == ["c", "b"]
    store.delete("documind", "user", "asha")
    assert one(lineage, "c")["deletions"] == 2
    for name in "cb":
        lineage.end("documind", "web", name, "replaced")
        lineage.files_are_gone("documind", "web", name)
    with store.transaction() as db:
        assert db.execute("SELECT count(*) FROM learned_from").fetchone() == (2,)  # who reached them, for the report
    assert all(r["done"] for r in lineage.deletions("documind"))


def test_the_same_weights_get_no_second_list(store, lineage):
    store.write([event(1), event(2, "ben")])
    begin(lineage, "a")
    store.delete("documind", "user", "ben")
    again = lineage.begin(plan("b"), ["r1"])
    with pytest.raises(NotNow, match="these are the weights of a"):
        ready(lineage, again, "b", weights="sha256:a")


def test_apps_of_one_tenant_dont_get_in_each_others_way(store, lineage):
    """The same name for a training, and the same name for what is served."""
    store.write([event(1), event(2, "ben", app="two")])
    web = lineage.begin(plan("a"), ["r1"])
    two = lineage.begin(plan("a", app="two"), ["r2"])
    ready(lineage, web, "a", weights="sha256:1", served="served")
    lineage.ready("documind", "two", "a", two.ticket, "sha256:2", "served")
    store.delete("documind", "user", "ben")
    found = {m.app: m for m in lineage.finished()["documind", "served"]}
    assert found["web"].replace_by is None and found["two"].replace_by
    assert lineage.who_learned_from("documind", "web", "user", "ben") == []
    assert lineage.who_learned_from("documind", "two", "user", "ben") == ["a"]


def test_a_clock_that_is_put_right_hides_nobody(store, lineage, clock):
    store.write([event(1), event(2, "ben")])
    clock[0] += 600
    begin(lineage)
    clock[0] -= 600
    store.delete("documind", "user", "ben")
    assert one(lineage)["deletions"] == 1


def test_a_deletion_that_isnt_done_is_always_shown(store, lineage, clock):
    store.write([event(1), event(2, "ben")])
    begin(lineage)
    store.delete("documind", "user", "ben")
    for n in range(5):
        clock[0] += 1
        store.delete("documind", "user", f"nobody{n}")
    rows = lineage.deletions("documind", most=3)
    assert [r["done"] is None for r in rows] == [False, False, False, True]


def test_a_server_killed_in_the_middle_of_a_deletion_has_done_nothing_yet(tmp_path):
    """Nobody was told that it's done, so nothing may look as if it were."""
    path = tmp_path / "t.duckdb"
    store = TraceStore(path, scrub, clock=lambda: NOW)
    store.write([event(1), event(2, "ben")])
    store.close()
    killed = """
import os, sys
from distill_core.store import TraceStore
s = TraceStore(sys.argv[1])
s._clean = lambda: None
real = s._remove
s._remove = lambda *a: (real(*a), os._exit(9))
s.delete("documind", "user", "ben")
"""
    assert subprocess.run([sys.executable, "-c", killed, str(path)], check=False).returncode == 9  # noqa: S603
    store = TraceStore(path, scrub, clock=lambda: NOW)
    lineage = Lineage(store)
    assert store.count("documind") == 2 and lineage.deletions("documind") == []
    assert store.delete("documind", "user", "ben") == 1
    assert lineage.begin(plan(), ["r1", "r2"]).leave_out == {"r2"}
    store.close()


def test_a_name_is_used_once(store, lineage):
    store.write([event(1), event(2)])
    start = begin(lineage)
    for again in (lambda: lineage.begin(plan(), ["r1"]), lambda: lineage.begin_made_up(plan())):
        with pytest.raises(NotNow, match="another name"):
            again()
    with pytest.raises(NotNow, match="finished"):
        ready(lineage, start, weights="sha256:others")
    with pytest.raises(NotNow, match="rewrite-1 is served so"):
        begin(lineage, "rewrite-2", served="served-rewrite-1")
    lineage.end("documind", "web", "rewrite-1", "replaced")
    assert until(lineage) == {}
    with pytest.raises(NotNow, match="another name"):
        lineage.begin(plan(), ["r1"])


def test_there_is_no_model_without_a_word_about_its_records(store, lineage):
    store.write([event(1)])
    with pytest.raises(NotNow, match="made-up"):
        lineage.begin(plan(), [])
    store.delete("documind", "user", "asha")
    with pytest.raises(NotNow, match="none of these"):
        lineage.begin(plan(), ["r1"])
    assert lineage.models("documind", "web") == []
    with pytest.raises(NotNow, match="ever begun"):
        lineage.end("documind", "web", "rewrite-1", "failed")


def test_a_model_of_made_up_data_is_written_down_too(store, lineage):
    store.write([event(1)])
    start = lineage.begin_made_up(plan())
    ready(lineage, start)
    store.delete("documind", "user", "asha")
    m = one(lineage)
    assert (m["made_up"], m["records"], m["people"], m["deletions"], m["replace_by"]) == (True, 0, 0, 0, None)
    assert "salt" not in m


def test_a_refused_start_leaves_the_old_one_as_it_was(store, lineage):
    store.write([event(1)])
    first = lineage.begin(plan(), ["r1"])
    with pytest.raises(NotNow):
        lineage.begin(plan(), ["never seen"])
    ready(lineage, first)
    assert lineage.who_learned_from("documind", "web", "user", "asha") == ["rewrite-1"]


def test_it_is_all_there_after_a_restart(tmp_path, clock):
    store = TraceStore(tmp_path / "t.duckdb", scrub, clock=lambda: clock[0])
    store.write([event(1), event(2, "ben")])
    begin(Lineage(store))
    store.delete("documind", "user", "ben")  # rewrites the file
    store.close()
    store = TraceStore(tmp_path / "t.duckdb", scrub, clock=lambda: clock[0])
    lineage = Lineage(store, replace_within_days=2)
    assert until(lineage) == {SERVED: NOW + 2 * DAY}
    store.close()


@pytest.mark.parametrize("days", [0, -1, 31, float("nan")])
def test_the_time_to_replace_a_model_has_a_limit(store, days):
    with pytest.raises(ValueError, match="within 30 days"):
        Lineage(store, days)


def test_nothing_is_built_on_a_training_that_nobody_called_ready(store, lineage):
    """Its weights may be there all the same, and whoever takes them would lose sight of the people in them."""
    store.write([event(1), event(2, "ben")])
    first = lineage.begin(plan("a"), ["r1", "r2"])
    with pytest.raises(NotNow, match="nobody has said that it is ready"):
        lineage.begin(plan("b", base="a"), ["r2"])
    with pytest.raises(NotNow, match="nobody has said that it is ready"):
        lineage.begin_made_up(plan("b", base="a"))
    ready(lineage, first, "a")
    lineage.begin(plan("b", base="a"), ["r2"])
    assert lineage.who_learned_from("documind", "web", "user", "asha") == ["b", "a"]


def test_nothing_is_built_on_a_model_whose_files_and_list_are_gone(store, lineage):
    store.write([event(1), event(2, "ben")])
    begin(lineage, "a")
    lineage.end("documind", "web", "a", "replaced")
    lineage.files_are_gone("documind", "web", "a")
    for base in ("a", "served-a", "sha256:a"):
        with pytest.raises(NotNow, match="are gone"):
            lineage.begin(plan("b", base=base), ["r2"])


def test_a_clock_that_was_ahead_at_a_deletion_gives_no_model_more_time(tmp_path):
    """Whoever puts it right starts the server again, and from then on the days count."""
    at, path = [NOW], tmp_path / "t.duckdb"

    def opened():
        s = TraceStore(path, scrub, clock=lambda: at[0])
        return s, Lineage(s)

    store, lineage = opened()
    store.write([event(1)])
    begin(lineage, records=["r1"])
    at[0] = NOW + 60 * DAY
    store.delete("documind", "user", "asha")
    assert until(lineage)[SERVED] == NOW + 67 * DAY
    store.close()
    for later in (1, 3):  # the first start that knows better counts, not each one
        at[0] = NOW + later * DAY
        store, lineage = opened()
        assert until(lineage)[SERVED] == NOW + 8 * DAY
        assert lineage.deletions("documind")[0]["at"] == NOW + DAY
        store.close()


def test_everything_since_a_moment_reaches_the_models_that_learned_from_it(store, lineage, clock):
    store.write([event(1, at=NOW - 100), event(2, at=NOW - 10), event(3, at=NOW - 10, app="another")])
    begin(lineage, "early", ["r1"])
    begin(lineage, "late", ["r1", "r2"])
    ready(lineage, lineage.begin_made_up(plan("made-up")), "made-up")
    ready(lineage, lineage.begin(plan("further", base="late"), ["r1"]), "further")
    store.delete_since("documind", "another", 0.0)
    assert [one(lineage, name)["deletions"] for name in ("early", "late", "made-up", "further")] == [0, 0, 0, 0]
    store.delete_since("documind", "web", NOW - 50)
    assert [one(lineage, name)["deletions"] for name in ("early", "late", "made-up", "further")] == [0, 1, 0, 1]
    assert one(lineage, "late")["replace_by"] == NOW + 7 * DAY
    (last, other) = lineage.deletions("documind")
    assert (last["kind"], last["removed"], last["done"]) == ("everything", 1, None)
    assert {m["name"] for m in last["models"]} == {"late", "further"} and other["models"] == []
    # one that begins now never had them
    begin(lineage, "next", ["r1", "r2"])
    assert one(lineage, "next")["deletions"] == 0

    for name in ("further", "late"):
        lineage.end("documind", "web", name, "replaced")
        lineage.files_are_gone("documind", "web", name)
    assert lineage.deletions("documind")[0]["done"] == NOW
