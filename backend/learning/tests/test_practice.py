import pytest
from distill_learning.practice import Mixed, grow, typed

ASK = "Rewrite the user's latest message as one self-contained question ...\nLatest message: {}\n\nReturn ONLY JSON ..."


def row(run, question="Which of the two forms has to be sent in first, and by when?"):
    prompt = [{"role": "user", "content": ASK.format(question)}]
    return {"request_id": f"r-{run}", "run_id": run, "prompt": prompt, "completion": []}


SPENT = {
    "train": [row("d1-1-1", "What is the limit for a car that is used at home?")],
    "dev": [row("d1-2-1", "Does that also hold for a flat that I only rent out?")],
    "golden": [row("d1-3-1"), row("d1-3-2", "And the second?")],
}
NEW = {
    "train": [*SPENT["train"], row("d2-1-1"), row("d2-2-1", "And the second?")],
    "dev": [row("d2-3-1", "What about it?")],
    "golden": [row("d2-4-1", "Is that everything one has to know about the fee?")],
}


def ids(rows):
    return [r["run_id"] for r in rows]


def test_what_was_typed_is_read_out_of_the_prompt():
    assert typed(row("d1-1-1", "And  the second?")) == "And  the second?"


def test_a_used_up_exam_becomes_practice_and_no_exam_is_left():
    made = grow(SPENT)
    assert ids(made.parts["dev"]) == ["d1-2-1", "d1-3-1", "d1-3-2"] and made.parts["golden"] == []
    assert made.parts["train"] == SPENT["train"] and (made.added, made.left) == (2, [])


def test_the_new_exam_is_untouched_and_a_lesson_that_repeats_an_old_question_leaves():
    made = grow(SPENT, NEW)
    assert made.parts["golden"] == NEW["golden"]
    assert ids(made.parts["dev"]) == ["d2-3-1", "d1-2-1", "d1-3-1", "d1-3-2"]
    # "And the second?" is everybody's question, the long one isn't
    assert ids(made.parts["train"]) == ["d1-1-1", "d2-2-1"] and made.left == ["r-d2-1-1"]


@pytest.mark.parametrize(
    ("new", "why"),
    [
        (NEW | {"dev": [*NEW["dev"], SPENT["golden"][0]]}, "two parts"),
        (NEW | {"train": [row("d2-4-2", "Who pays for the second one, if anybody has to?")]}, "learnt from and asked"),
    ],
)
def test_sets_that_overlap_are_refused(new, why):
    with pytest.raises(Mixed, match=why):
        grow(SPENT, new)


def test_an_exam_without_questions_is_none():
    with pytest.raises(Mixed, match="no questions"):
        grow(SPENT | {"golden": []})
