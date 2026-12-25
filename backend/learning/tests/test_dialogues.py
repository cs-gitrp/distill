import json

import pytest
from distill_learning.dialogues import LEANS, Dialogue, annotate, left_out, plan, quotes, read, write
from distill_learning.traffic import Source

SOURCES = [Source(f"s{i}", f"Title {i}", (f"text {i}a", f"text {i}b")) for i in range(5)]


PASSAGE = " ".join(f"Rule {i} says that a tenant pays {i} hundred rupees by day {i} of the month." for i in range(4))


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


def talk(last: str = "and by when?", **more: str) -> Dialogue:
    turns = (("user", "What does a tenant pay under rule 2?"), ("assistant", "Two hundred rupees."), ("user", last))
    return Dialogue("d0-1", "lease", PASSAGE, "p", "English", ("short",), turns, **more)


def test_the_last_question_gets_its_meaning_and_the_words_that_answer_it():
    asked = []

    def complete(prompt: str) -> str:
        asked.append(prompt)
        return json.dumps(
            {"means": "By when does a tenant pay under rule 2?", "found_in": "pays 2 hundred rupees by day 2"}
        )

    (d,) = annotate(complete, [talk()])
    assert (d.meant, d.answer) == ("By when does a tenant pay under rule 2?", "pays 2 hundred rupees by day 2")
    assert "The last message: and by when?" in asked[0] and "person: What does a tenant pay under rule 2?" in asked[0]


@pytest.mark.parametrize(
    "reply", ["no idea", "[1]", '{"means": 3}', '{"found_in": "the landlord mends the roof in ten days"}']
)
def test_words_the_document_does_not_hold_are_not_kept_as_an_answer(reply):
    (d,) = annotate(lambda _: reply, [talk()])
    assert d.answer == "" and d.turns == talk().turns


def test_a_failed_call_costs_the_notes_and_not_the_conversation():
    def complete(_: str) -> str:
        raise TimeoutError

    assert annotate(complete, [talk()]) == [talk()]


def test_how_much_a_question_leaves_to_the_chat():
    means = "By when does a tenant pay under rule 2?"
    assert left_out(talk(meant=means)) == 1
    assert left_out(talk("what does he pay by then?", meant=means)) == 0.8
    assert left_out(talk("By when does a tenant pay under rule 2?", meant=means)) == 0
    assert left_out(talk()) == 0


def test_a_slip_in_copying_still_counts_and_a_few_common_words_do_not():
    words = "a tenant pays 2 hundred rupees by day 2 of the month"
    assert quotes(PASSAGE, words) and quotes(PASSAGE, words.replace("the month", "that month"))
    assert not quotes(PASSAGE, "a tenant pays nothing at all by law in this month")
    assert not quotes(PASSAGE, "of the month") and not quotes(PASSAGE, "")


def test_when_time_runs_out_no_document_is_left_without_conversations():
    plans = plan(SOURCES, 100, seed=0)
    n = {p.prompt(): len(p.leans) + 1 for p in plans}
    calls = []

    def complete(prompt: str) -> str:
        calls.append(prompt)
        if len(calls) == 40:
            clock[0] = 10.0
        return chat(n[prompt])

    clock = [0.0]
    with pytest.MonkeyPatch.context() as m:
        m.setattr("distill_learning.traffic.time.monotonic", lambda: clock[0])
        done = write(complete, plans, workers=1, until=5.0)
    assert len(done) == 40 and {d.source for d in done} == {s.id for s in SOURCES}
    assert [d.id for d in done] == sorted((d.id for d in done), key=lambda i: int(i.split("-")[1]))
