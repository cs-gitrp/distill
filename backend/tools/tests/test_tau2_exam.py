import json

import pytest
import tau2_exam
from distill_evals.exam import Closed
from distill_evals.ledger import NEEDED, Entry
from ledger import record

CUSTOMER = {"model": "gpt-oss-20b", "args": {"temperature": 0.7}}
GAME = {"customer": CUSTOMER, "task": "telecom", "tau2": "989d328", "llama_cpp": "b1", "most_tokens": 2048, "people": 8}
PRACTICE = [f"[mms_issue]p{i}" for i in range(20)]
EXAM = [f"[mms_issue]e{i}" for i in range(40)]


def teacher(effort):
    kwargs = {"chat_template_kwargs": {"reasoning_effort": effort}}
    return {"model": "gpt-oss-20b", "weights": "gpt-oss.gguf", "args": {"temperature": 0.0, "extra_body": kwargs}}


def small(weights):
    return {"model": "tau2-x", "weights": weights, "args": {"extra_body": {}}}


def play(folder, who, agent, solved, part="practice", tasks=PRACTICE, many=1, **more):
    """What a run of the playing job leaves: `solved` of its tasks are solved in every try, the first ones."""
    marks = [
        {
            "task": t, "trial": k, "solved": i < solved, "kind": "mms_issue", "ended": "user_stop", "again": 0,
            "agent_turns": 20, "agent_in": 200_000, "agent_read_before": 150_000, "agent_out": 3_000, "seconds": 90.0,
        }
        for k in range(many)
        for i, t in enumerate(tasks)
    ]  # fmt: skip
    about = GAME | {"part": part, "who": who, "agent": agent, "finished": True, "tries": many, "plan": None} | more
    folder.mkdir(parents=True)
    (folder / "marks.jsonl").write_text("".join(json.dumps(m) + "\n" for m in marks))
    (folder / "about.json").write_text(json.dumps(about))


def lessons(folder, effort="low"):
    played = {"who": "teacher", "tau2": "989d328", "customer": CUSTOMER, "agent": teacher(effort)}
    body = {"id": "sha256:d", "lessons": 180, "conversations": 296, "tasks_with_a_lesson": 60, "turns": 3600}
    folder.mkdir()
    (folder / "dataset.json").write_text(
        json.dumps(body | {"played": played, "by_source": {"train": {"synthetic": 180}}})
    )


def pack(folder, name, **more):
    student = next(s for s in tau2_exam.STUDENTS if s["name"] == name)
    model = {
        "student": name, "name": f"tau2-{name}", "weights": f"sha256:{name}", "untrained": f"sha256:{name}-0",
        "trained_from": student["model"], "revision": student["revision"], "dataset": "sha256:d", "rehearsal": False,
        "settings": tau2_exam.TRAINING,
    }  # fmt: skip
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.gguf").write_bytes(b"")
    (folder / f"{name}.json").write_text(json.dumps(model | more))


def announced(tmp_path, low=9, medium=9, effort="low"):
    practice = tmp_path / "before"
    play(practice / "low", "teacher", teacher("low"), low)
    play(practice / "medium", "teacher", teacher("medium"), medium)
    lessons(practice / "data", effort)
    body = tau2_exam.plan(
        tau2_exam.runs(practice), json.loads((practice / "data" / "dataset.json").read_text(encoding="utf-8"))
    )
    return [Entry.after(None, "preregister", body, "2027-01-02T00:00:00Z")]


@pytest.fixture
def ready(tmp_path):
    """Announced, trained and practised: the 4B solved more."""
    book, folder = announced(tmp_path), tmp_path / "in"
    for name, solved in (("2b", 7), ("4b", 8)):
        pack(folder, name)
        play(folder / f"practice-{name}", name, small(f"sha256:{name}"), solved)
    return book, folder


def test_the_plan_says_everything_the_ledger_asks_for_and_what_the_bars_are(tmp_path):
    body = announced(tmp_path)[0].body
    assert all(body[k] for k in NEEDED["preregister"])
    assert "D3.pass1" in body["bar"] and "-0.05" in body["bar"] and "D3.cost" in body["bar"]
    assert "180 solved conversations of 296, about 60 of the tasks" in body["data"]
    assert body["prices"]["read_before"]["off"] == 0.5 and body["prices"]["machine"]["usd_per_hour"] == 0.4


def test_the_teacher_thinks_longer_only_if_that_solves_more(tmp_path):
    assert announced(tmp_path / "level")[0].body["teacher"]["effort"] == "low"
    longer = announced(tmp_path / "more", medium=10, effort="medium")[0].body["teacher"]
    assert longer["effort"] == "medium" and longer["practice_solved"] == {"low": 9, "medium": 10}


def test_the_lessons_come_from_the_teacher_that_was_picked(tmp_path):
    with pytest.raises(Closed, match="thinks 'medium'"):
        announced(tmp_path, medium=10, effort="low")


def test_the_teacher_the_better_student_and_its_untrained_model_may_sit(ready):
    book, folder = ready
    seats = {who: tau2_exam.sit(folder, who, GAME, book) for who in tau2_exam.TRIES}
    assert {who: (s["who"], s["tries"]) for who, s in seats.items()} == {
        "teacher": ("teacher", 4),
        "student": ("4b", 4),
        "student-untrained": ("4b-untrained", 1),
    }
    assert {s["plan"] for s in seats.values()} == {book[0].hash}


@pytest.mark.parametrize(
    ("who", "game", "why"),
    [
        ("2b", {}, "only teacher"),  # nobody picks the student by hand
        ("teacher", {"most_tokens": 4096}, "another game"),
        ("teacher", {"people": 16}, "another game"),
    ],
)
def test_nobody_else_and_no_other_game(ready, who, game, why):
    with pytest.raises(Closed, match=why):
        tau2_exam.sit(ready[1], who, GAME | game, ready[0])


def test_without_an_open_plan_the_exam_stays_closed(ready):
    book, folder = ready
    with pytest.raises(Closed, match="0 open plans"):
        tau2_exam.sit(folder, "teacher", GAME, [])
    over = {"of": 1, "outcome": "missed", "metrics": {"x": 1}, "evidence": ["x"]}
    with pytest.raises(Closed, match="0 open plans"):
        tau2_exam.sit(folder, "teacher", GAME, [*book, Entry.after(book[0], "result", over, "2027-01-03T00:00:00Z")])


def test_other_bars_than_the_announced_ones_close_it(ready):
    body = ready[0][0].body | {"bars": {"file": tau2_exam.BARS, "sha256": "sha256:other"}}
    with pytest.raises(Closed, match="the bars"):
        tau2_exam.sit(ready[1], "teacher", GAME, [Entry.after(None, "preregister", body, "2027-01-02T00:00:00Z")])


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"dataset": "sha256:other"}, "trained as announced"),
        ({"settings": tau2_exam.TRAINING | {"epochs": 9}}, "trained as announced"),
        ({"rehearsal": True}, "trained as announced"),
        ({"revision": "main"}, "announced students"),
        ({"weights": "sha256:newer"}, "other weights"),
    ],
)
def test_a_student_made_otherwise_does_not_sit(ready, change, why):
    book, folder = ready
    pack(folder, "4b", **change)
    with pytest.raises(Closed, match=why):
        tau2_exam.sit(folder, "student", GAME, book)


def test_every_packed_student_practises_first(ready, tmp_path):
    book, folder = ready
    (folder / "practice-4b" / "about.json").unlink()
    with pytest.raises(Closed, match="0 runs of 4b"):
        tau2_exam.sit(folder, "student", GAME, book)
    (folder / "4b.gguf").unlink()  # it was never packed, so it is out
    assert tau2_exam.sit(folder, "student", GAME, book)["who"] == "2b"


def examined(book, folder, student, many=4, **more):
    here = {"part": "exam", "tasks": EXAM, "plan": book[0].hash}
    replay = {"replay": {"conversations": 40, "at_once": 8, "seconds": 600.0}, "played_s": 7200.0}
    play(folder / "e1", "teacher", teacher("low"), 20, many=4, **here)
    play(folder / "e2", "4b", small("sha256:4b"), student, many=many, **here | replay | more)
    play(folder / "e3", "4b-untrained", small("sha256:4b-0"), 0, **here)


def test_the_result_is_worked_out_by_the_plan_and_fits_the_ledger(ready, tmp_path):
    book, folder = ready
    examined(book, folder, 20)
    found = tau2_exam.score(folder, book)
    assert found["outcome"] == "passed" and [b["ok"] for b in found["bars"]] == [True] * 3
    usd = found["usd_for_a_conversation"]
    assert usd["teacher"] == pytest.approx((50_000 * 0.17 + 150_000 * 0.085 + 3_000 * 0.36) / 1e6)
    assert usd["student"] == pytest.approx(600 / 3600 * 0.4 / 40)
    assert usd["student_waiting_for_customers_included"] == pytest.approx(2 * 0.4 / 160)
    assert found["practice_solved"] == {"low": 9, "medium": 9, "2b": 7, "4b": 8}
    assert found["players"]["teacher"]["solved_in_all_of_k_tries"]["4"]["mean"] == 0.5
    root = tmp_path / "root"
    for place in ("results", "frontend/web/data"):
        (root / place).mkdir(parents=True)
    record("preregister", book[0].body, root)
    assert record("result", tau2_exam.result(found, "results/x.json"), root).body["outcome"] == "passed"


def test_a_student_that_solves_too_little_has_missed(ready):
    examined(*ready, 17)
    assert tau2_exam.score(ready[1], ready[0])["outcome"] == "missed"


@pytest.mark.parametrize(
    ("more", "why"),
    [
        ({"plan": "other"}, "another plan"),
        ({"agent": small("sha256:newer")}, "other weights"),
        ({"finished": False}, "hasn't finished"),
        ({"many": 3}, "not 4"),
        ({"replay": {"conversations": 40, "at_once": 32, "seconds": 9.0}}, "played again"),
        ({"tau2": "main"}, "another game"),
    ],
)
def test_a_run_that_does_not_belong_to_the_plan_is_not_scored(ready, more, why):
    book, folder = ready
    many = more.pop("many", 4)
    examined(book, folder, 20, many)
    path = folder / "e2" / "about.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | more))
    with pytest.raises(Closed, match=why):
        tau2_exam.score(folder, book)
