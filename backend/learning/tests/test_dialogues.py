import json

import pytest
from distill_learning.dialogues import LEANS, Dialogue, plan, read, write
from distill_learning.traffic import Source

SOURCES = [Source(f"s{i}", f"Title {i}", (f"text {i}a", f"text {i}b")) for i in range(5)]


def chat(n: int, answered: bool = False) -> str:
    turns = [t for i in range(n) for t in ({"person": f"question {i}?"}, {"app": f"answer {i}."})]
    return "Sure! " + json.dumps({"chat": turns if answered else turns[:-1]})


def test_the_last_documents_are_new_to_the_earlier_conversations():
    plans = plan(SOURCES, 100, seed=3)
    assert {p.source.id for p in plans[:80]}.isdisjoint({p.source.id for p in plans[80:]})
    assert len({p.source.id for p in plans}) == 5


def test_the_same_seed_gives_the_same_plan_and_a_person_asks_five_times():
    plans = plan(SOURCES, 50, seed=3)
    assert plans == plan(SOURCES, 50, seed=3) != plan(SOURCES, 50, seed=4)
    assert len({p.person for p in plans}) == 10


def test_the_prompt_says_how_each_follow_up_leans_on_the_chat():
    p = next(p for p in plan(SOURCES, 50, seed=3) if len(p.leans) == 3)
    text = p.prompt()
    assert all(LEANS[k][1] in text for k in p.leans)
    assert "There are 4 questions" in text and "4. a follow-up" in text and p.passage in text


def test_a_single_follow_up_never_goes_back_to_the_first_question():
    assert all(p.leans != ("back",) for p in plan(SOURCES, 500, seed=1))


def test_each_follow_up_comes_with_what_was_said_before_it():
    d = Dialogue("d", "s", "text", "p", "English", ("short", "back"), read(chat(3), 3))
    first, second = d.followups()
    assert first == (
        [{"role": "user", "content": "question 0?"}, {"role": "assistant", "content": "answer 0."}],
        "question 1?",
        "short",
    )
    assert [m["content"] for m in second[0]] == ["question 0?", "answer 0.", "question 1?", "answer 1."]
    assert second[1:] == ("question 2?", "back")


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "no json",
        '{"chat": "x"}',
        '{"talk": []}',
        chat(2),
        chat(4),
        chat(3).replace("person", "user"),
        chat(3).replace("question 1?", ""),
        chat(3).replace("answer 1.", "The passage says so."),
        chat(3).replace("question 1?", "x" * 500),
        '{"chat": [1, 2, 3, 4, 5]}',
    ],
)
def test_a_reply_that_is_not_what_was_asked_for_is_dropped(reply):
    assert read(reply, 3) == ()


def test_an_answer_to_the_last_question_is_cut_off():
    assert read(chat(3, answered=True), 3) == read(chat(3), 3) != ()


def test_failed_and_bad_replies_cost_one_conversation_each():
    plans = plan(SOURCES, 12, seed=0)
    n = {p.prompt(): len(p.leans) + 1 for p in plans}
    bad = {plans[2].prompt(), plans[5].prompt()}

    def complete(prompt: str) -> str:
        if prompt == plans[2].prompt():
            raise TimeoutError
        return "?" if prompt in bad else chat(n[prompt])

    done = write(complete, plans, workers=3)
    assert [d.id for d in done] == [p.id for i, p in enumerate(plans) if i not in (2, 5)]
