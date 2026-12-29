import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import make_card
import pytest
from announce_rewrite import SERVED, STUDENTS, TRAINING
from choose_student import Files, can_settle
from distill_core.shapes import Shape
from distill_evals.card import NotReady
from distill_evals.exam import Closed
from distill_evals.ledger import Entry

PLAN = {k: "x" for k in ("experiment", "hypothesis", "data", "eval", "bar", "decision_rule")}
PLAN |= {"slice": "documind/rewrite", "dataset": "sha256:d", "rule": asdict(make_card.RULE), "places": 1}
PLAN |= {"cases": make_card.fingerprint(make_card.ROOT / make_card.CASES), "prices": make_card.prices_now()}
ORIGINAL = {"p95_s": 0.4, "tokens": {"in": 500, "out": 150}}
SHAPE = Shape((("question", "text"), ("asks_for_opinion", "yes_or_no"))).body()
PLAN |= {"extra_margin": make_card.EXTRA_MARGIN, "original": ORIGINAL, "shape": SHAPE, "students": STUDENTS}
PLAN |= {"served": SERVED | {"loads": [1, 8, 32]}, "training_settings": TRAINING}
BOOK = [Entry.after(None, "preregister", PLAN, "2026-12-24T12:00:00Z")]
PRICES = json.loads((make_card.ROOT / "config" / "prices.json").read_text(encoding="utf-8"))


def model(student):
    return {
        "name": f"rewrite-{student['name']}", "weights": f"sha256:{student['name']}", "trained_from": student["model"],
        "revision": student["revision"], "dataset": "sha256:d", "shape": SHAPE, "packed": "Q8_0", "settings": TRAINING,
    }  # fmt: skip


SMALL, BIG = map(model, STUDENTS)
TEACHER = {"model": "gpt-oss-20b", "provider": "self-hosted", "policy": "yes", "calls": 200}
BARS = make_card.ROOT / "evals" / "bars"


def good_replies():
    """A reply that satisfies each case: one word of every group it needs."""
    cases = json.loads((make_card.ROOT / make_card.CASES).read_text(encoding="utf-8"))["cases"]
    return {
        c["id"]: json.dumps(
            {"question": " ".join(g[0] for g in c["has"]) + " ?", "asks_for_opinion": c.get("asks_for_opinion")}
        )
        for c in cases
    }


def sha(text):
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def golden(i, worse, lost, sharp, never=False):
    hit = {"raw": i % 2 == 0, "wrong": True, "meant": True, "teacher": True, "student": i >= worse, "untrained": True}
    hit |= {"0.8b": i >= worse, "2b": i >= worse}
    rank = dict.fromkeys(hit, 1) | {"wrong": None if sharp else 1, "student": 1 if i >= lost else 4}
    lean = "opinion" if i % 14 == 0 else "pronoun"
    opinion = dict.fromkeys(hit, lean == "opinion") | {"wrong": lean == "opinion" and i % 3 == 0}
    if never:  # the student never says so, and the teacher now and then says it for nothing
        opinion |= {"student": opinion["wrong"], "teacher": lean == "opinion" or i % 25 == 1}
    return {
        "id": str(i), "scored": True, "answerable": i % 2 == 0, "typed": f"why {i}?", "lean": lean, "hit": hit,
        "rank": rank, "opinion": opinion, "query": {k: f"{k} {i}" for k in hit}, "source": f"doc-{i % 3}",
    }  # fmt: skip


@pytest.fixture
def folders(tmp_path: Path):
    def write(
        worse=0,
        lost=0,
        sharp=True,
        loads=((1, 0.2, 5.0), (8, 0.4, 8.0), (32, 0.9, 20.0)),
        replies=None,
        never=False,
        dev=0,
        big=((1, 0.6, 4.0), (8, 0.9, 7.0), (32, 2.0, 9.0)),
        **more,
    ):
        rows = [golden(i, worse, lost, sharp, never) for i in range(1000)]
        rows.append(golden(0, 0, 0, True) | {"id": "out", "scored": False, "answerable": False})
        steps, slow = (
            [{"in_flight": n, "p95_s": p, "questions_per_s": q} for n, p, q in some] for some in (loads, big)
        )
        tried = [golden(i, 0, 0, sharp) for i in range(100)]
        for i, row in enumerate(tried):
            row["rank"] |= {"0.8b": 4 if i < dev else 1, "raw": None if i < 60 else 1}
        said = [{"request_id": k, "text": v} for k, v in (replies or good_replies()).items()]

        def lines(what):
            return "\n".join(map(json.dumps, what))

        def summary(part, rows, answers):
            of = {"part": part, "dataset": "sha256:d", "answers": answers, "scores": sha(lines(rows))}
            return of | {"distill": "a", "documind": "b"}

        answers = {"golden-student": "sha256:g"}
        answers |= {"must-pass-student": sha(lines(said)), "must-pass-untrained": sha(lines(said[:3]))}
        passed = sha(lines(said))
        students = {
            "0.8b": {"model": SMALL, "loads": steps, "answers": {"dev": "sha256:dev", "must-pass": passed}},
            "2b": {"model": BIG, "loads": slow, "answers": {"dev": "sha256:big", "must-pass": passed}},
        }
        files = {
            "trial.json": {"plan": BOOK[0].hash, "rehearsal": False, "dataset": "sha256:d", "students": students},
            "must-pass-0.8b.jsonl": said,
            "must-pass-2b.jsonl": said,
            "dataset.json": {
                "id": "sha256:d",
                "teacher": "gpt-oss-20b-Q8_0.gguf",
                "teachers": [TEACHER],
                "by_source": {"train": {"synthetic": 1800}, "dev": {"synthetic": 250}, "golden": {"synthetic": 1100}},
            },
            "speed.json": {"student": {"loads": steps}, "model": SMALL},
            "exam.json": {
                "goldens_opened": "2026-12-26T01:00:00Z", "goldens": 1001, "model": SMALL, "dataset": "sha256:d",
                "distill": "a", "asks": SERVED["asks"], "answers": answers, "plan": BOOK[0].hash, "rehearsal": False,
            },
            "original.json": ORIGINAL | {"dataset": "sha256:d", "model": "gpt-oss-20b"},
            "dev-summary.json": summary("dev", tried, {"0.8b": "sha256:dev", "2b": "sha256:big"}),
            "golden-summary.json": summary("golden", rows, {"student": "sha256:g"}),
            "dev-scores.jsonl": tried,
            "golden-scores.jsonl": rows,
            "must-pass-student.jsonl": said,
            "must-pass-untrained.jsonl": said[:3],
        }  # fmt: skip
        for name, what in more.items():
            files[name] = files[name] | what if isinstance(what, dict) else what
        for name, what in files.items():
            text = lines(what) if isinstance(what, list) else json.dumps(what)
            (tmp_path / name).write_text(text, encoding="utf-8")
        return tmp_path

    return write


@pytest.fixture
def card(folders, monkeypatch, tmp_path_factory):
    def made(**more):
        m = make_card.measure(Files([folders(**more)]), BOOK[0])
        monkeypatch.setattr(make_card, "fingerprint", lambda path: "sha256:1")
        return make_card.card(m, "results/x.json", BOOK, 1)

    return made


def gate(card, name):
    return next(g for g in card["gates"] if g["name"].startswith(name))


@pytest.mark.parametrize("teacher", ["scripted", "Qwen3-0.6B-Q8_0.gguf", None])
def test_a_rehearsal_never_becomes_a_card(card, teacher):
    with pytest.raises(NotReady, match="rehearsal"):
        card(**{"dataset.json": {"teacher": teacher}})
    with pytest.raises(NotReady, match="rehearsal"):
        card(**{"exam.json": {"rehearsal": True, "plan": None}})


def test_an_original_that_was_timed_on_other_questions_makes_no_card(card):
    with pytest.raises(NotReady, match="original was timed on other questions"):
        card(**{"original.json": {"dataset": "sha256:rehearsal"}})


def second(**more):
    """A plan after the first round, and what the jobs under it leave."""
    plan = Entry.after(None, "preregister", PLAN | {"original_measured_on": "sha256:old", "goldens": 1000} | more, "2")
    files = {"original.json": {"dataset": "sha256:old"}} | {f: {"plan": plan.hash} for f in ("trial.json", "exam.json")}
    return plan, files


def test_a_second_round_keeps_the_original_as_it_was_measured_in_the_first(folders, monkeypatch):
    plan, files = second()
    m = make_card.measure(Files([folders(**files)]), plan)
    with pytest.raises(NotReady, match="other questions than the plan says"):
        make_card.measure(Files([folders(**files | {"original.json": {}})]), plan)
    monkeypatch.setattr(make_card, "fingerprint", lambda path: "sha256:1")
    assert m["original"]["dataset"] == "sha256:old"
    assert make_card.card(m, "results/x.json", [plan], 1)["answer"] == "promote"


def test_the_goldens_stay_closed_when_no_exam_could_end_in_a_yes(folders):
    plan, files = second(goldens=400)  # two models are never taken to differ on fewer than 5%, and that needs 436
    found = make_card.look(Files([folders(**files)]), plan)
    assert found.chosen is None and "takes 436 goldens. There are 400" in found.why
    can_settle(841, 0.0965, 0.03)
    with pytest.raises(Closed, match=r"9\.7% .* takes 841 goldens"):
        can_settle(580, 0.0965, 0.03)


def test_a_good_student_passes_and_the_page_shows_where_it_was_worse(card):
    c = card(worse=4)
    assert c["answer"] == "promote", c["gates"]
    assert c["quality"]["n"] == 1000  # the question nobody could answer isn't counted
    assert c["failures"]["count"] == 4 and c["failures"]["shown"][0]["small model looked for"] == "student 0"
    assert c["serves"]["model"] == "rewrite-0.8b" and c["serves"]["slow_s"] == 0.44
    assert c["serves"]["words"] is None and c["student"] == "Qwen3.5-0.8B, fine-tuned, 8-bit weights"
    assert c["serves"]["shape"] == SHAPE and c["serves"]["asks"]["top_k"] == 1  # asked and read as in the exam
    assert (c["must_pass"]["asked"], c["must_pass"]["must"], c["must_pass"]["failed"]) == (38, 36, {})
    assert c["numbers"]["finds the exact answer, first 1"]["student"] == 1.0


LATE = {"speed.json": {"student": {"loads": [{"in_flight": 1, "p95_s": 0.9, "questions_per_s": 5.0}]}}}


@pytest.mark.parametrize(
    ("more", "name", "ok"),
    [
        ({"worse": 200}, "quality", False),
        ({"lost": 200}, "finds the exact", False),  # on the right subject every time, but not the answer asked for
        ({"sharp": False}, "the exam catches", None),
        (LATE, "p95", False),  # quick enough in the trial, and not on the day
        ({"replies": good_replies() | {"subject-1": "not json"}}, "must-pass", False),
        ({"never": True}, "sees the questions", False),
    ],
)
def test_one_condition_that_does_not_hold_is_enough(card, more, name, ok):
    c = card(**more)
    assert gate(c, name)["ok"] is ok
    assert c["answer"] == ("cant_tell" if ok is None else "reject")


def test_only_the_rare_questions_themselves_show_a_student_that_never_sees_them(card):
    c = card(never=True)
    assert gate(c, "knows when an opinion")["ok"] is True  # over all goldens it is not far behind
    assert [g["name"] for g in c["gates"] if g["ok"] is False] == [make_card.SEES_OPINIONS]


def test_a_failed_case_that_only_gets_reported_is_still_shown(card):
    c = card(replies=good_replies() | {"negation-1": "not json"})
    assert c["answer"] == "promote" and c["must_pass"]["failed_only_reported"] == {
        "negation-1": "the reply can't be read"
    }


def test_cost_and_speed_are_read_at_the_same_load(card):
    c = card()
    assert c["numbers"]["time, 95% within"]["student"] == 0.4  # 32 at a time is cheaper, and too slow
    assert c["numbers"]["cost"]["student"] == pytest.approx(0.40 / 3600 / 8 * 1e6, abs=0.01)


def test_cost_is_metered_tokens_against_a_busy_machine():
    got = make_card.costs(10, {"in": 1_000_000, "out": 0}, PRICES["models"][0], 0.40)
    assert got["original"] == pytest.approx(0.17) and got["student"] == pytest.approx(0.40 / 36_000)
    assert got["break_even_a_day"] == 57  # 24 h of a machine at 0.40 against 0.17 a question


@pytest.mark.parametrize(
    ("more", "why"),
    [
        ({"dataset.json": {"id": "sha256:other"}}, "other data"),
        ({"speed.json": {"model": {}}}, "speed is that of another model"),
        ({"golden-scores.jsonl": [golden(1, 0, 0, True)]}, "belongs to another summary"),
        (
            {"golden-summary.json": {"answers": {"student": "sha256:better"}}},
            "golden scores are those of another model",
        ),
        ({"golden-summary.json": {"part": "dev"}}, "other questions"),
        ({"dev-summary.json": {"dataset": "sha256:old"}}, "other questions"),
        (
            {"dev-summary.json": {"answers": {"0.8b": "sha256:better"}}},
            "scores of 0.8b are those of",
        ),
        ({"must-pass-student.jsonl": [{"request_id": "subject-1", "text": "{}"}]}, "that of another exam"),
        ({"exam.json": {"plan": "0" * 64}}, "another plan"),
        ({"exam.json": {"goldens": 1002}}, "1001 goldens were scored and 1002"),
        ({"dev": 70}, "the plan stops here: 0.8b: it finds the exact answer less often"),
        ({"loads": ((1, 0.6, 5.0), (8, 0.9, 7.0), (32, 2.0, 9.0))}, "0.8b: over the limit for p95 time; 2b: over"),
        ({"dev": 1, "big": ((1, 0.4, 5.0), (8, 0.9, 7.0), (32, 2.0, 9.0))}, "the rule chose 2b, and another model"),
        ({"trial.json": {"rehearsal": True}}, "not tried under entry 1"),
        ({"trial.json": {"plan": "0" * 64}}, "not tried under entry 1"),
        ({"exam.json": {"asks": {}}}, "in another way than the plan"),
        ({"original.json": {"p95_s": 0.5}}, "not the measurement of the original"),
        ({"dataset.json": {"by_source": {"train": {"synthetic": 9}, "golden": {"real": 1}}}}, "real people"),
    ],
)
def test_jobs_that_do_not_belong_together_are_refused(folders, more, why):
    with pytest.raises(NotReady, match=why):
        make_card.measure(Files([folders(**more)]), BOOK[0])


@pytest.mark.parametrize(
    ("change", "why"), [({"cases": "sha256:easier"}, "cases were changed"), ({"extra_margin": 0.1}, "margin")]
)
def test_nothing_the_plan_fixed_can_change_after_it(folders, change, why):
    plan = Entry.after(None, "preregister", PLAN | change, "2026-12-24T12:00:00Z")
    with pytest.raises(NotReady, match=why):
        make_card.measure(Files([folders(**{f: {"plan": plan.hash} for f in ("exam.json", "trial.json")})]), plan)


def test_a_price_that_changed_after_the_plan_does_not_decide(folders):
    prices = json.loads(json.dumps(PLAN["prices"]))
    prices["machine"]["usd_per_hour"] *= 2
    plan = Entry.after(None, "preregister", PLAN | {"prices": prices}, "2026-12-24T12:00:00Z")
    jobs = Files([folders(**{f: {"plan": plan.hash} for f in ("exam.json", "trial.json")})])
    assert make_card.measure(jobs, plan)["prices"]["machine"]["usd_per_hour"] == prices["machine"]["usd_per_hour"]


def test_the_rule_in_the_code_is_the_registered_one():
    def bars(name):
        return json.loads((BARS / name).read_text(encoding="utf-8"))

    first = {b["id"]: b for b in bars("2026-12-24-phase1.json")["bars"]}
    added = bars("2026-12-25-phase1-l4-method.json")["added_conditions"]
    assert -100 * make_card.EXTRA_MARGIN == added["finds_the_exact_answer"]["value"]
    assert -100 * make_card.EXTRA_MARGIN == added["knows_when_an_opinion_is_asked"]["value"]
    assert 100 * make_card.RULE.control_gap == added["the_exam_catches_a_wrong_model"]["value"]
    assert bars("2026-12-25-phase1-l4-added-1.json")["added_condition"]["name"] == make_card.SEES_OPINIONS
    assert -100 * make_card.RULE.margin == first["L4.rewrite_quality"]["value"]
    assert make_card.RULE.cost == pytest.approx(first["P6.cost"]["value"], abs=1e-4)
    assert make_card.RULE.latency == first["P6.latency"]["value"]


def test_a_card_that_is_out_keeps_its_measurements(tmp_path):
    make_card.save(tmp_path / "x.json", {"a": 1})
    make_card.save(tmp_path / "x.json", {"a": 1})  # the same again, after a crash
    with pytest.raises(NotReady, match="already there"):
        make_card.save(tmp_path / "x.json", {"a": 2})
    assert json.loads((tmp_path / "x.json").read_text()) == {"a": 1}


def test_the_card_covers_the_whole_prompt_and_says_how_many_documents(card):
    c = card()
    assert len(c["serves"]["opening"]) > 400 and c["serves"]["ending"].startswith("\n\nReturn ONLY JSON")
    assert any("from 3 documents" in x for x in c["caveats"])


@pytest.mark.parametrize("taught", [None, [], [TEACHER, TEACHER | {"model": "claude-sonnet-5", "policy": "no"}]])
def test_no_card_for_what_nobody_may_have_taught(card, taught):
    with pytest.raises(NotReady, match="nothing says that this was allowed"):
        card(**{"dataset.json": {"teachers": taught}})


def test_only_a_signature_for_a_teacher_is_on_the_card(card):
    signed = {"signed_by": "A. Person", "signed_at": "2026-12-26", "legal_basis": "it stays inside our own app."}
    asked = TEACHER | {"provider": "groq", "policy": "ask", "calls": 1800, "signed": signed}
    c = card(**{"dataset.json": {"teachers": [TEACHER, asked]}})
    (said,) = (x for x in c["caveats"] if "learned from" in x)
    assert "gpt-oss-20b (groq) answered 1800" in said and "A. Person signed for it on 2026-12-26" in said
    assert said.endswith("it stays inside our own app.")


def test_a_missing_file_or_two_versions_of_one_are_refused(folders, tmp_path):
    here = folders()
    other = tmp_path / "other"
    other.mkdir()
    (other / "exam.json").write_text("{}")
    with pytest.raises(NotReady, match="two different"):
        Files([here, other]).one("exam.json")
    (here / "exam.json").unlink()
    (other / "exam.json").unlink()
    with pytest.raises(NotReady, match="not there"):
        Files([here, other]).one("exam.json")
