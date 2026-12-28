"""What a reviewer who set out to break the Engineer managed to do, each once."""

from dataclasses import replace

import pytest
from distill_engineer import ladder, made_up
from distill_engineer.choose import ByTheList, Choice, planner
from distill_engineer.lab import Book
from distill_engineer.made_up import world
from distill_engineer.shapes import Recipe, Verdict
from distill_engineer.trial import Trial, broken, by_chance, judged
from distill_evals.decide import Rule
from meridian_harness import Done, Failed, Journal, Stop
from world import Crash

LIST = planner(ByTheList())
EASY, HOPELESS = world(4), world(6)
SMALLEST = Recipe(student="Qwen3.5-0.8B", epochs=1)


def jobs(t, kind):
    return [j for j in t.lab.jobs.values() if j.work.kind == kind]


def ends(t):
    return [e.body["outcome"] for e in t.lab.book.entries() if e.kind == "result"]


def changed(t, change):
    """The lab does what it always does, and `change` has the last word about what came out."""
    real = t.lab._do

    def do(work, key):
        out, hours = real(work, key)
        return change(work, out) or out, hours

    t.lab._do = do


def until(t, h, action, handle=""):
    """As far as the step that waits for `action`."""
    while not (s := h.go("run")).open or s.open.action != action or not s.open.handle.startswith(handle):
        t.clock.now = max(t.clock.now + 1, s.open.look_at)
    return s


# the goldens are opened once


@pytest.mark.parametrize("again", [True, False])
def test_an_exam_that_broke_half_way_was_the_only_one(tmp_path, again):
    t = Trial(EASY, LIST, tmp_path)
    changed(t, lambda w, out: Failed("lost_the_machine", "after 400 of 841", again) if w.kind == "exam" else None)
    end = judged(t, t.to_the_end())
    assert end.how == "exam_broke" and len(jobs(t, "exam")) == 1 and ends(t) == ["undecided"]
    more = Trial(EASY, LIST, tmp_path, run="another")
    assert judged(more, more.to_the_end()).how == "goldens_used" and not jobs(more, "exam")


def test_an_exam_that_surely_never_began_may_be_sat_later(tmp_path):
    t, first = Trial(EASY, LIST, tmp_path), [1]

    def once(work, out):
        return Failed("goldens_stayed_closed") if work.kind == "exam" and first and first.pop() else None

    changed(t, once)
    assert judged(t, t.to_the_end()).how == "promote" and len(jobs(t, "exam")) == 2


def test_the_ledger_remembers_what_a_lost_journal_does_not(tmp_path):
    """A free machine wipes its disk, the ledger is in git, and the run gets the same name again."""
    Trial(EASY, LIST, tmp_path).to_the_end()
    for f in tmp_path.glob("*.db*"):
        f.unlink()
    second = Trial(EASY, LIST, tmp_path)
    assert judged(second, second.to_the_end()).how == "goldens_used"
    assert not jobs(second, "train") and not jobs(second, "exam")


def test_two_journals_and_one_ledger_make_one_exam(tmp_path):
    a = Trial(EASY, LIST, tmp_path)
    (tmp_path / "b").mkdir()
    b = Trial(EASY, LIST, tmp_path / "b")
    b.lab.book = Book(tmp_path / f"{EASY.seed}.jsonl")
    a.to_the_end(), b.to_the_end()
    assert len(jobs(a, "exam")) + len(jobs(b, "exam")) == 1


# what was announced decides


def test_a_bar_that_changes_after_the_announcement_changes_nothing(tmp_path, monkeypatch):
    lost = EASY.ceiling["Qwen3.5-2B"] - EASY.gap(Recipe())
    behind = replace(EASY, ceiling=dict.fromkeys(EASY.ceiling, lost - 0.042), too_slow=frozenset(), goldens=3000)
    t = Trial(
        behind, planner(lambda m: Choice("sit_the_exam") if m.where.best else Choice("train", Recipe())), tmp_path
    )

    def change(work, out):
        if work.kind == "score":  # luck in development
            return Done(out.result.model_copy(update={"student": 0.95, "chance": 0.6}), {})
        if work.kind == "exam":  # a new version is installed between the exam and the card
            for module in (ladder, made_up):
                monkeypatch.setattr(module, "rule_for", lambda touches: Rule(red_team=False, margin=0.15))
        return None

    changed(t, change)
    t.to_the_end()
    assert ends(t)[0] in ("missed", "undecided") and t.lab.shown == []


def test_a_yes_right_at_the_edge_is_a_yes(tmp_path):
    """The interval began at -2.996 points and the lab said -3.00, so the check called its own yes wrong."""
    t = Trial(world(1083), planner(by_chance(1083)), tmp_path)
    state = t.to_the_end()
    verdict = next(s.result for s in state.steps if s.action == "make_card")
    assert -0.03 < verdict["low"] < -0.02995 and judged(t, state).how == "promote" and broken(t) == []


def test_a_card_about_another_model_is_not_shown(tmp_path):
    t = Trial(EASY, LIST, tmp_path)
    wrong = Verdict(model="never-sat", answer="promote", low=0.5, card="card-of-another", rule="x")
    changed(t, lambda work, out: Done(wrong, {}) if work.kind == "card" else None)
    t.to_the_end()
    assert t.lab.shown == []


def test_the_lab_can_not_change_what_is_announced(tmp_path):
    t = Trial(EASY, LIST, tmp_path)
    t.lab.terms = lambda job: {"bar": "anything goes"}
    t.to_the_end()
    assert t.lab.book.entries() == [] and not jobs(t, "train")


def test_nothing_is_trained_without_its_announcement_in_the_ledger(tmp_path):
    """A power cut: the journal says `announced`, and the ledger never got to the disk."""
    t = Trial(EASY, LIST, tmp_path)
    until(t, t.harness(Journal), "try_the_exam")
    wrote = t.lab.book.announce

    def lost(body, key):
        entry = wrote(body, key)
        (tmp_path / f"{EASY.seed}.jsonl").unlink()
        return entry

    t.lab.book.announce = lost
    t.to_the_end()
    assert not jobs(t, "train") and not jobs(t, "exam")


# hours


@pytest.mark.parametrize("room", [0.05, 0.6])
def test_with_too_few_hours_it_does_what_fits_or_says_so_first(tmp_path, room):
    """Less than the smallest training and the exam need, then enough for the smallest and none on the list."""
    t = Trial(EASY, LIST, tmp_path, hours=round(SMALLEST.hours(EASY.train) + 1 - 0.1 + room, 2))
    state = t.to_the_end()
    assert state.stopped is Stop.SUCCESS and broken(t) == []
    if room < 0.1:
        assert judged(t, state).how == "too_few_hours" and [e.kind for e in t.lab.book.entries()] == ["decision"]
        more = Trial(EASY, LIST, tmp_path, run="with-more-hours")
        assert more.to_the_end().stopped is Stop.SUCCESS and jobs(more, "exam")
    else:
        assert jobs(t, "train")


def test_two_runs_do_not_both_get_the_last_hours_of_the_week(tmp_path):
    t = Trial(EASY, LIST, tmp_path)
    h = t.harness(Journal)
    until(t, h, "try_the_exam")
    week, used, left = t.clock.now // (7 * 86400), t.lab.hours_left, [1.2]
    t.lab.hours_left = lambda: left[0] if t.clock.now // (7 * 86400) == week else used()
    real = h.spec.by_name["train"].most

    def most(a):  # the other run gets there between the question and the start
        left[0] = 0.15
        return real(a)

    object.__setattr__(h.spec.by_name["train"], "most", most)
    until(t, h, "train", "room:")
    assert not jobs(t, "train")


def test_a_job_that_got_out_of_the_waiting_room_is_stopped_with_its_run(tmp_path):
    """It waits, gets its hours and starts. The process dies before it can write that down, and the owner cancels."""

    class Dies(Journal):
        armed = False

        def _add(self, db, run, kind, body):
            if self.armed and kind == "pending":
                raise Crash
            return super()._add(db, run, kind, body)

    t = Trial(EASY, LIST, tmp_path)
    used = t.lab.hours_left
    t.lab.hours_left = lambda: 0.2
    h = t.harness(Dies)
    s = until(t, h, "train", "room:")
    t.lab.hours_left, t.clock.now, h.journal.armed = used, s.open.look_at + 1, True
    with pytest.raises(Crash):
        h.go("run")
    h = t.harness(Journal)
    h.cancel("run", "owner")
    h.go("run")
    (job,) = jobs(t, "train")
    assert job.stopped


# what the ledger says of a search that came to nothing


@pytest.mark.parametrize(("at", "outcome"), [("score", "stopped"), ("sit_the_exam", "undecided")])
def test_a_run_that_is_called_off_leaves_a_result(tmp_path, at, outcome):
    t = Trial(EASY, LIST, tmp_path)
    h = t.harness(Journal)
    until(t, h, at)
    h.cancel("run", "owner")
    assert t.to_the_end().stopped is Stop.CANCELLED and t.to_the_end() and ends(t) == [outcome]
    again = Trial(EASY, LIST, tmp_path, run="another")
    again.to_the_end()
    assert len(jobs(again, "exam")) == (outcome == "stopped")


def test_trainings_that_were_lost_with_their_machine_are_counted(tmp_path):
    t, left = Trial(HOPELESS, LIST, tmp_path), [1, 1]
    changed(t, lambda work, out: Failed("machine_gone") if work.kind == "train" and left and left.pop() else None)
    t.to_the_end()
    assert t.lab.book.entries()[-1].body["metrics"]["trainings"] == len(jobs(t, "train"))


def test_giving_up_takes_a_reason_that_is_true(tmp_path):
    def tired(view):
        said = LIST(view)
        return replace(said, said={"action": "give_up", "why": "I am tired"}) if len(view["steps"]) == 4 else said

    t = Trial(EASY, tired, tmp_path)
    state = t.to_the_end()
    assert [s.action for s in state.steps][4] == "give_up" and state.steps[4].status == "unusable" and jobs(t, "exam")
