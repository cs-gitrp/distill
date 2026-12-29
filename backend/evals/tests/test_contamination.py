from pathlib import Path

import pytest
from distill_evals.contamination import Guard, Registered

QUESTION = "What purpose does the river authority's flood plan serve for towns that sit below the old dam?"
DOCUMENT = " ".join(
    f"Section {i} says that keepers of lock number {i * 3} write the water level down at dawn." for i in range(60)
)
GUARD = Guard([Registered.of("river", "made up", [QUESTION, "Why?"], [DOCUMENT])])


def why(*texts):
    hits = GUARD.check([texts])
    return hits[0].why if hits else None


def test_a_planted_question_is_caught_wherever_it_sits():
    assert why(QUESTION) == "text"
    assert why("Be brief.", f"Context: none.\nQuestion: {QUESTION.upper()}\nAnswer:") == "text"
    assert why(QUESTION.replace("?", "").replace(" ", "\n")) == "text"


def test_small_rewording_is_caught_and_the_same_topic_is_not():
    assert why(QUESTION.replace("the old dam", "a dam")) == "reworded"
    assert why("What should a town below a dam do when the river rises?") is None


def test_two_sentences_of_a_test_document_are_caught():
    at = DOCUMENT.index("Section 20")
    assert why("As the book says: " + DOCUMENT[at : at + 700]) == "document"
    assert why("Keepers write the water level down.") is None


def test_a_very_short_text_counts_only_as_a_whole_message():
    assert why("Why?") == "text" and why("Why is the lock closed today?") is None


def test_rows_are_numbered_and_clean_rows_pass():
    hits = GUARD.check([["fine"], ["also fine", QUESTION], []])
    assert [(h.row, h.test_set) for h in hits] == [(1, "river")]


def test_saved_lists_hold_no_text_and_still_catch(tmp_path: Path):
    path = Registered.of("river", "made up", [QUESTION], [DOCUMENT]).save(tmp_path)
    assert "river authority" not in path.read_text() and "keepers" not in path.read_text()
    assert Guard.from_folder(tmp_path).check([[QUESTION]])[0].why == "text"


def test_a_guard_with_nothing_registered_refuses_to_start(tmp_path: Path):
    with pytest.raises(ValueError):
        Guard.from_folder(tmp_path)


def test_the_committed_lists_load():
    guard = Guard.from_folder(Path(__file__).resolve().parents[3] / "evals" / "exclusions")
    names = {s.name for s in guard.sets}
    assert {"documind", "bfcl"} <= names
    asked = "What purpose does the AI RMF serve for entities that create or use AI systems?"
    refusal = "I cannot find this information in the provided document."
    assert [h.row for h in guard.check([[refusal], [asked], ["What can I deduct for a rented flat?"]])] == [1]
