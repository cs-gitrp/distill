import hashlib
import json

import pytest
from choose_lessons import lessons, main
from choose_student import Files
from distill_evals.card import NotReady


def says(question, opinion=False):
    return json.dumps({"question": question, "asks_for_opinion": opinion})


TYPED = "Is that reasonable?"
FULL = "Is it reasonable to throw carpet away when mold is found?"


def put(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def folder(tmp_path):
    """Two questions: one that the teacher handed on as typed, and one to which nobody finds the answer."""
    chat = [
        ["user", "What about carpet with mold?"],
        ["assistant", "Throw it away when mold is found."],
        ["user", TYPED],
    ]
    talk = {
        "source": "mold",
        "passage": "...",
        "person": "p",
        "language": "English",
        "leans": ["opinion"],
        "turns": chat,
    }
    rows = [
        {
            "request_id": f"r{n}",
            "run_id": f"d2-{n}-1",
            "prompt": [],
            "completion": [{"role": "assistant", "content": c}],
        }
        for n, c in enumerate([says(TYPED), says("What else?")])
    ]
    put(tmp_path / "train.jsonl", rows)
    put(tmp_path / "endings.jsonl", [talk | {"id": f"d2-{n}-1", "meant": FULL, "answer": "a"} for n in range(2)])
    tries = put(tmp_path / "train-try-1.jsonl", [{"request_id": f"r{n}", "text": says(FULL)} for n in range(2)])
    places = [{"teacher": 2, "try-1": 1, "meant": 3, "raw": 2}, {"teacher": None, "try-1": None, "meant": None}]
    scores = put(tmp_path / "train-scores.jsonl", [{"id": f"r{n}", "rank": p} for n, p in enumerate(places)])
    (tmp_path / "dataset.json").write_text('{"id": "sha256:d"}')
    summary = {"dataset": "sha256:d", "answers": {"try-1": tries}, "scores": scores}
    (tmp_path / "train-summary.json").write_text(json.dumps(summary))
    return tmp_path


def test_it_keeps_the_rewrite_that_found_the_answer_and_counts_what_changed(folder, tmp_path):
    main([str(tmp_path / "out"), str(folder)])
    (row,) = map(json.loads, (tmp_path / "out" / "lessons.jsonl").read_text(encoding="utf-8").splitlines())
    assert row["request_id"] == "r0" and json.loads(row["completion"][0]["content"])["question"] == FULL
    about = json.loads((tmp_path / "out" / "lessons.json").read_text())
    assert (about["questions"], about["lessons"], about["whose"]) == (2, 1, {"try-1": 1})
    assert about["handed_on_as_typed"] == {"the teacher": 1, "the lessons": 0} and about["of"] == "sha256:d"


@pytest.mark.parametrize("changed", ["train-try-1.jsonl", "train-scores.jsonl", "dataset.json"])
def test_answers_and_scores_have_to_belong_together(folder, changed):
    path = folder / changed
    path.write_text(path.read_text().replace("r0", "r1") if changed != "dataset.json" else '{"id": "sha256:other"}')
    with pytest.raises(NotReady):
        lessons(Files([folder]))


def test_scores_from_before_the_exam_grew_still_count(folder):
    before = lessons(Files([folder]))
    (folder / "dataset.json").write_text('{"id": "sha256:grown", "before": {"id": "sha256:d"}}')
    after = lessons(Files([folder]))
    assert after[0] == before[0] and after[1] == before[1] | {"of": "sha256:grown"}
