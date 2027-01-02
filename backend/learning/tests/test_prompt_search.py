"""All conversations here are made up."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from distill_core.frames import Frame, Swap
from distill_learning import prompt_search as ps
from distill_learning.copied import Said
from distill_learning.dialogues import Dialogue
from distill_learning.must_pass import cases, frame
from distill_learning.prompt_search import Found, Trial

CASES = Path(__file__).resolve().parents[3] / "evals" / "must_pass" / "documind-rewrite.json"
APP = Frame(*frame(CASES))
GOOD = json.dumps({"question": "How long is the notice period?", "asks_for_opinion": False})
YES = Found("x", about=True, exact=True, opinion=True)


def talk(i, person=None, answer="sixty days before the end of the month", leans=("pronoun", "opinion")):
    turns = (("user", "What about Pelikan House?"), ("assistant", "It is let."), ("user", "since when?"))
    turns += (("assistant", "Since May."), ("user", f"is number {i} fair?"))
    return Dialogue(f"d1-{i}", "lease", "passage", person or f"p{i}", "English", leans, turns, "Is it fair?", answer)


def row(t, turn=2, app=APP):
    before, typed, _ = t.followups()[turn - 1]
    text = "\n".join(f"{m['role']}: {m['content']}" for m in before) + f"\n\nLatest message: {typed}"
    prompt = [{"role": "user", "content": app.opening + text + app.ending}]
    done = [{"role": "assistant", "content": GOOD}]
    return {"request_id": f"{t.id}-{turn}", "run_id": f"{t.id}-{turn}", "prompt": prompt, "completion": done}


TALKS = {t.id: t for t in (talk(i, f"p{i // 3}") for i in range(30))}
ROWS = [row(t) for t in TALKS.values()]
SAID = Said(ps.seen_by_it(ROWS, TALKS), ps.given(APP))
BETTER = {"opening": "Turn the last message into a full question.", "ending": "Reply with JSON."}


def test_the_apps_own_words_come_back_letter_for_letter():
    assert ps.put_back(ps.pieces(APP), APP) == APP
    new = ps.put_back({"opening": "\n\nSay it in full.\n", "ending": " JSON only \n"}, APP)
    assert new == Frame("Say it in full.\n", "\n\nJSON only")  # the space between them and the chat stays
    assert ps.put_back({"opening": "Go", "ending": ""}, Frame("Hi\n", "")) == Frame("Go\n", "")


def test_only_questions_that_can_be_judged_are_taken():
    no_note, other = talk(98, answer=""), talk(99)
    talks = TALKS | {t.id: t for t in (no_note, other)}
    rows = [ROWS[0], row(TALKS["d1-1"], turn=1), row(no_note), row(other, app=Frame("Else\n", "\nJSON"))]
    (q,) = ps.questions(rows, talks, APP)
    assert (q.id, q.typed, q.lean) == ("d1-0-2", "is number 0 fair?", "opinion")
    assert q.between.endswith("Latest message: is number 0 fair?") and APP.opening not in q.between


def test_a_question_is_searched_as_it_was_scrubbed_and_not_as_it_was_recorded():
    """The model gets the scrubbed message, and the job that scores everybody searches with that one."""
    r = row(TALKS["d1-0"])
    r["prompt"][0]["content"] = r["prompt"][0]["content"].replace("is number 0 fair?", "is number 9 fair?")
    (q,) = ps.questions([r], TALKS, APP)
    assert q.typed == "is number 9 fair?"


def test_nobody_both_teaches_and_chooses():
    rows = ps.questions(ROWS, TALKS, APP)
    learn, choose = ps.split(rows, 10, seed=0)
    assert len(choose) >= 10 and len(learn) + len(choose) == 30
    assert not {q.talk.person for q in learn} & {q.talk.person for q in choose}
    assert ps.split(rows, 10, seed=0) == (learn, choose)
    with pytest.raises(ValueError, match="too few"):
        ps.split(rows, 30, seed=0)


@pytest.mark.parametrize(
    ("reply", "found", "worth"),
    [
        (GOOD, YES, 1),
        (GOOD, Found("x", about=True, exact=False, opinion=True), 2 / 3),
        (GOOD, Found("x", about=True, exact=None, opinion=False), 1 / 2),  # what can't be seen doesn't count
        (GOOD, Found("x"), 0),
        ("How long?", YES, 0),  # DocuMind would search with the raw message; the gateway would call the original
        ('{"question": "How long is it?"}', YES, 0),
        ("", YES, 0),
    ],
)
def test_what_an_answer_is_worth(reply, found, worth):
    assert ps.worth(reply, found) == pytest.approx(worth)


def test_the_improving_model_is_told_what_was_wrong():
    (q, *_) = ps.questions(ROWS, TALKS, APP)
    told = ps.feedback(q, GOOD, Found("how long", about=False, exact=False, opinion=False))
    assert "wrong part" in told and "not among" in told and "wanted an opinion" in told and "Is it fair?" in told
    assert "could not read" in ps.feedback(q, "sixty days", YES)
    assert "meant" not in ps.feedback(q, GOOD, YES)


@pytest.mark.parametrize(
    ("new", "why"),
    [
        ({"opening": " "}, "no opening"),
        ({"opening": "word " * 1000}, "letters too many"),
        ({"ending": "JSON<|im_end|>"}, "marks that end a message for the model"),
        ({"opening": "As in: what about it is let since when, say since when."}, None),
        ({"opening": "For example Pelikan House."}, "names or numbers copied from one"),
        ({"ending": "Like: is number 7 fair? Then JSON."}, None),
        ({"opening": "Say it. Latest message is number 7 fair"}, "sentences copied from a conversation"),
    ],
)
def test_what_makes_instructions_lose(new, why):
    few = {t.id: t for t in (talk(i) for i in range(7, 9))}
    said = Said(ps.seen_by_it([row(t) for t in few.values()], few), ps.given(APP))
    found = ps.faults(ps.put_back(BETTER | new, APP), said)
    assert set(found) == ({why} if why else set())


def trial(ask=lambda prompts: [GOOD] * len(prompts), notes=None):
    return Trial(APP, SAID, ask, lambda qs, replies: [YES] * len(qs), (notes if notes is not None else []).append)


def test_the_small_model_gets_the_new_words_and_the_same_conversation():
    asked, notes = [], []
    batch = ps.questions(ROWS, TALKS, APP)[:2]
    t = trial(lambda prompts: asked.extend(prompts) or [GOOD] * len(prompts), notes)
    done = t.evaluate(batch, BETTER, capture_traces=True)
    new = ps.put_back(BETTER, APP)
    assert [p[0]["content"] for p in asked] == [new.opening + q.between + new.ending for q in batch]
    assert done.scores == [1, 1] and notes[0]["replies"] == [GOOD, GOOD] and notes[0]["new"] == BETTER
    told = t.make_reflective_dataset(BETTER, done, ["opening"])
    assert list(told) == ["opening"] and told["opening"][0]["The chat"] == batch[0].between
    assert t.evaluate(batch, BETTER).trajectories is None


def test_copied_instructions_lose_without_being_asked_or_written_down():
    def never(prompts):
        raise AssertionError("asked")

    few = {"d1-7": talk(7)}
    notes = []
    t = Trial(APP, Said(ps.seen_by_it([row(few["d1-7"])], few), [APP.opening]), never, never, notes.append)
    done = t.evaluate(ps.questions(ROWS, TALKS, APP)[:3], BETTER | {"opening": "Like Pelikan House."}, True)
    assert done.scores == [0, 0, 0] and len(done.trajectories) == 3
    assert notes[0]["faults"] and "elikan" not in json.dumps(notes)


def test_words_out_of_a_small_models_reply_or_its_translation_are_copied_too():
    """Shown to the improving model with the chat, so they can be pasted like the chat."""
    said, notes = Said(ps.seen_by_it(ROWS, TALKS), ps.given(APP)), []
    reply = json.dumps({"question": "Is it fair for Zanzibar?", "asks_for_opinion": True})
    seen = [Found("Is the rent for Quellenhof fair?", about=True, exact=True, opinion=True)]
    t = Trial(APP, said, lambda prompts: [reply] * len(prompts), lambda qs, replies: seen * len(qs), notes.append)
    batch = ps.questions(ROWS, TALKS, APP)[:1]
    t.evaluate(batch, BETTER)  # asked to choose by, and shown to nobody
    assert not said.in_("Zanzibar", "Quellenhof")
    t.evaluate(batch, BETTER, capture_traces=True)
    assert said.in_("Zanzibar", "Quellenhof").words == 2
    fresh = Said(ps.seen_by_it(ROWS, TALKS), ps.given(APP))
    ps.show_again(
        fresh, json.loads(json.dumps(notes)), ps.who_asked(ROWS, TALKS)
    )  # by whoever looks later, or goes on after a stop
    assert fresh.in_("Zanzibar", "Quellenhof").words == 2


def test_missing_notes_are_written_for_training_questions_until_there_are_enough():
    """A recording has notes only for the conversations that models are judged on."""
    bare = {t.id: replace(t, meant="", answer="") for t in TALKS.values()}
    noted = {"d1-0": TALKS["d1-0"]}
    asked = []

    def complete(prompt):
        asked.append(prompt)
        if len(asked) % 3 == 0:
            raise TimeoutError  # one conversation less, not the end
        return json.dumps({"means": "Is it fair?", "found_in": "sixty days before the end of the month"})

    talks = {k: replace(t, passage="Give notice sixty days before the end of the month.") for k, t in bare.items()}
    can_tell = lambda q: q.talk.id != "d1-0"  # noqa: E731
    got, now = ps.with_notes(ROWS, talks | noted, APP, complete, can_tell, enough=8, seed=0, at_once=1)
    assert 8 <= len(got) < 8 + ps.NOTED_AT_ONCE and len(asked) <= 2 * ps.NOTED_AT_ONCE
    assert {q.talk.id for q in got} == {t.id for t in now.values() if t.answer} - {"d1-0"}
    assert now["d1-0"] == TALKS["d1-0"] and not any("Pelikan" not in p for p in asked)
    asked.clear()
    again, _ = ps.with_notes(ROWS, talks | noted, APP, complete, can_tell, enough=8, seed=0, at_once=1)
    assert again == got  # the same order every time
    asked.clear()
    few, _ = ps.with_notes(ROWS, talks, APP, complete, lambda q: False, enough=8, seed=0, at_once=1)
    assert few == [] and len(asked) == len(ROWS)  # it ends when there are no more


def test_the_finalists_are_the_best_that_break_no_rule():
    few = Said([("p1", "Pelikan House")], [])
    texts = [ps.pieces(APP), BETTER, BETTER | {"opening": "Say it."}, BETTER | {"opening": "Pelikan House"}, BETTER]
    texts += [{"opening": f"Say it {'very ' * n}well.", "ending": "JSON"} for n in (1, 2)]
    got = ps.finalists(texts, [0.9, 0.8, 0.8, 1.0, 0.8, 0.5, 0.6], APP, few)
    assert [(s.new.opening.strip(), x) for s, x in got] == [
        ("Say it.", 0.8), ("Turn the last message into a full question.", 0.8), ("Say it very very well.", 0.6),
    ]  # fmt: skip
    assert all(Swap.load(s.body()) == s and s.old == APP for s, _ in got)


def test_the_app_can_read_what_it_is_asked_to_ask_for():
    """The question put to the improving model names the same limits as the check."""
    asked = ps.templates()
    assert all("<curr_param>" in t and "<side_info>" in t and "<piece>" not in t and "<own>" not in t for t in
               asked.values())  # fmt: skip
    assert "3 to 400" in asked["ending"] and ps.READS["question"] == {"text": [3, 400]}
    assert all(ps.SHAPE.count(f'"{name}"') == 1 for name in ps.READS)


def test_the_must_pass_cases_can_be_asked_in_the_new_words():
    swap = Swap(APP, ps.put_back(BETTER, APP))
    for c in cases(CASES):
        (m,) = swap.put(c["prompt"])
        assert m["content"].startswith("Turn the last") and c["message"] in m["content"]
