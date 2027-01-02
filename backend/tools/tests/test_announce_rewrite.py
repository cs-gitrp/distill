import json

import announce_rewrite
import make_card
import pytest
from distill_core.shapes import Shape
from distill_evals.card import NotReady
from distill_evals.datasets import goldens_needed
from distill_evals.ledger import NEEDED, Entry

DATASET = {"id": "sha256:d", "teacher": "gpt-oss-20b-Q8_0.gguf", "rows": {"train": 1800, "dev": 250, "golden": 1100}}
DATASET |= {"teacher_reply_unusable": {"train": 55, "dev": 3}}
DATASET |= {"teachers": [{"model": "gpt-oss-20b", "provider": "self-hosted", "policy": "yes"}]}


ORIGINAL = {"p95_s": 0.1921, "tokens": {"in": 353.3, "out": 92.2, "thinking": 59.2}}
SHAPE = Shape((("question", "text"), ("asks_for_opinion", "yes_or_no")))


def reply(question, opinion=False):
    text = json.dumps({"question": question, "asks_for_opinion": opinion}, ensure_ascii=False)
    return {"completion": [{"role": "assistant", "content": text}]}


def summary(teacher, wrong, **more):
    who = {"raw": 0.2, "wrong": 0.9, "meant": 0.95, "teacher": 0.9} | more
    found = {
        f"in_first_{k}": who | {"teacher": t, "wrong": w} for k, t, w in zip((1, 3, 5), teacher, wrong, strict=True)
    }
    counted = {"questions": 250, "scored": 240, "answerable": 170}
    return {"part": "dev", "dataset": "sha256:d", "all": counted | {"about_the_subject": who} | found}


def test_the_first_place_that_tells_right_from_wrong_is_taken():
    assert announce_rewrite.places(summary((0.6, 0.8, 0.9), (0.45, 0.7, 0.85))) == 1
    assert announce_rewrite.places(summary((0.5, 0.8, 0.9), (0.45, 0.7, 0.85))) == 3


def test_no_training_without_an_exam_that_works():
    with pytest.raises(SystemExit, match="nothing is trained"):
        announce_rewrite.places(summary((0.5, 0.75, 0.9), (0.45, 0.7, 0.85)))


def test_the_count_is_not_chosen_after_a_student_was_seen():
    with pytest.raises(SystemExit, match="too late"):
        announce_rewrite.places(summary((0.6, 0.8, 0.9), (0.3, 0.7, 0.85), student=0.6))


def test_the_entry_has_what_the_ledger_and_the_card_ask_for():
    body = announce_rewrite.entry(DATASET, summary((0.6, 0.8, 0.9), (0.4, 0.7, 0.85)), ORIGINAL, SHAPE)
    assert all(body[k] for k in NEEDED["preregister"])
    assert body["places"] == 1 and body["extra_margin"] == make_card.EXTRA_MARGIN
    assert (body["slice"], body["dataset"]) == ("documind/rewrite", "sha256:d")
    assert (make_card.ROOT / announce_rewrite.BARS).is_file() and "1100 goldens" in body["data"]
    assert (make_card.ROOT / announce_rewrite.ADDED).is_file() and "1745 calls to learn from" in body["data"]
    assert body["before_training"]["questions"] == 170  # the shares are of these, not of all development questions
    assert "in the first result." in body["eval"]
    assert "above -3 points" in body["bar"] and "all 36 must-pass cases" in body["bar"]
    assert body["cases"].startswith("sha256:") and body["prices"]["original"]["model"] == make_card.ORIGINAL
    assert body["limits"] == {"p95_s": 0.2113, "usd_for_a_million_questions": 31.08}  # those of the rungs before it
    assert "Qwen3.5-0.8B or Qwen3.5-2B" in body["experiment"] and Shape.load(body["shape"]) == SHAPE
    assert json.loads(json.dumps(body)) == body  # what the jobs read is what was written


def test_the_second_round_changes_what_is_learnt_and_no_limit():
    counts = summary((0.6, 0.8, 0.9), (0.4, 0.7, 0.85))
    first = announce_rewrite.entry(DATASET, counts, ORIGINAL, SHAPE)
    plan = Entry(7, "2026-12-28T12:40:19Z", "preregister", first | {"dataset": "sha256:old"}, "", "h7")
    lessons = {
        "of": "sha256:d",
        "id": "sha256:l",
        "lessons": 1200,
        "whose": {"teacher": 700, "try-1": 480, "meant": 20},
    }
    body = announce_rewrite.entry(DATASET, counts, ORIGINAL, SHAPE, (plan, lessons))
    same = ("rule", "extra_margin", "limits", "bar", "choice", "decision_rule", "served", "training_settings")
    assert all(body[k] == first[k] for k in same) and body["after"] == 7 and body["lessons"]["id"] == "sha256:l"
    assert [(s["model"], s["learns"]) for s in body["students"]] == [
        ("Qwen/Qwen3.5-0.8B", "train"), ("Qwen/Qwen3.5-0.8B", "lessons"),
    ]  # fmt: skip
    # the unusable replies aren't learnt from, and what 1,100 goldens can settle is worked out, not guessed
    assert "every reply of the teacher (1745)" in body["why_two"] and "1745 calls to learn from" in body["data"]
    assert "20 of them from the notes" in body["why_two"]
    # 783 questions to choose on, 677 of them from the exam that is over and what came with it: the plan says so
    wide = DATASET | {"rows": DATASET["rows"] | {"dev": 783}, "practice": {"added": 677}}
    body = announce_rewrite.entry(wide, counts, ORIGINAL, SHAPE, (plan, lessons))
    assert "783 for development (677 of them from the first round" in body["data"]
    assert "less than about 2 points can be luck" in body["why_two"]  # 1.96 * sqrt(0.097 / 783)
    assert body["goldens"] == 1100 and "1100 are enough for 12.6% of the questions" in body["stops"]
    assert goldens_needed(0.126, 0.03) <= 1100 < goldens_needed(0.127, 0.03)
    assert body["original_measured_on"] == "sha256:old" and body["original"] == first["original"]
    assert "1200 rewrites chosen" in body["why_two"] and "2B" not in json.dumps(body["students"])
    # both kinds of layer that Qwen3.5 mixes words with, and it is said that the first round had only one
    assert {"q_proj", "in_proj_qkv", "in_proj_z", "out_proj"} <= set(body["training_settings"]["layers"])
    assert "every fourth of the layers" in body["training"] and "every fourth" not in first["training"]
    with pytest.raises(NotReady, match="other training questions"):
        announce_rewrite.entry(DATASET, counts, ORIGINAL, SHAPE, (plan, lessons | {"of": "sha256:x"}))
    with pytest.raises(NotReady, match="no result yet"):
        announce_rewrite.first_round([plan])
    over = Entry(9, "2026-12-29T12:00:00Z", "result", {"of": 7, "outcome": "missed"}, "h7", "h9")
    assert announce_rewrite.first_round([plan, over]) is plan


def test_the_shape_is_that_of_every_reply_the_teacher_gave():
    assert announce_rewrite.shape_of([reply("Why?"), reply("क्यों?", True)]) == SHAPE
    with pytest.raises(NotReady, match="don't share one shape"):
        announce_rewrite.shape_of([reply("Why?"), {"completion": [{"content": "Why?"}]}])
    with pytest.raises(NotReady, match="1 replies would not come back"):
        announce_rewrite.shape_of([reply("Why?"), reply(" Why?")])


def test_the_original_is_the_one_that_rung_1_timed():
    book = climbed((1, "skipped"), (2, "missed"))
    with pytest.raises(NotReady, match="rung 1 is not in the ledger"):
        announce_rewrite.measured_original(book, "sha256:other")
    timed = Entry(1, "", "decision", book[0].body | {"original": ORIGINAL}, "", "")
    assert announce_rewrite.measured_original([timed], "sha256:d") == ORIGINAL


def climbed(*rungs):
    """A ledger with these rungs in it: (which, how it came out, or None while it is open)."""
    book, on = [], {"slice": "documind/rewrite", "on": {"dataset": "sha256:d"}}
    for rung, how in rungs:
        body = on | {"rung": rung, "decision": "x", "why": "x"} | {k: "x" for k in NEEDED["preregister"]}
        kind = "decision" if how == "skipped" else "preregister"
        book.append(Entry.after(book[-1] if book else None, kind, body | {"outcome": how}, "2026-12-26T12:00:00Z"))
        if how and how != "skipped":
            result = {"of": book[-1].seq, "outcome": how, "metrics": {"a": 1}, "evidence": ["x"]}
            book.append(Entry.after(book[-1], "result", result, "2026-12-26T12:00:00Z"))
    return book


@pytest.mark.parametrize(
    ("rungs", "why"),
    [
        ([], "rung 1 .an existing cheaper model. is not in the ledger"),
        ([(1, None)], "rung 1 .an existing cheaper model. is still open"),
        ([(1, "skipped")], "rung 2 .better instructions. is not in the ledger"),
        ([(1, "missed"), (2, None)], "rung 2 .better instructions. is still open"),
        ([(1, "skipped"), (2, "passed")], "rung 2 .better instructions. passed: its candidate sits the exam first"),
        ([(1, "passed"), (2, "missed")], "rung 1 .an existing cheaper model. passed"),
    ],
)
def test_no_training_is_announced_before_the_cheaper_ways_are_on_record(rungs, why):
    with pytest.raises(NotReady, match=why):
        announce_rewrite.climbed_to_training(climbed(*rungs), "sha256:d")
    for done in ("missed", "undecided"):
        announce_rewrite.climbed_to_training(climbed((1, "skipped"), (2, done)), "sha256:d")


def test_nothing_is_announced_for_what_nobody_may_have_taught():
    with pytest.raises(NotReady, match="nothing says that this was allowed"):
        announce_rewrite.entry(DATASET | {"teachers": []}, summary((0.6, 0.8, 0.9), (0.4, 0.7, 0.85)), ORIGINAL, SHAPE)


@pytest.mark.parametrize("other", [{"part": "golden"}, {"dataset": "sha256:rehearsal"}])
def test_only_this_datas_development_questions_decide_how_it_is_counted(other):
    with pytest.raises(NotReady, match="not the development questions"):
        announce_rewrite.entry(DATASET, summary((0.6, 0.8, 0.9), (0.4, 0.7, 0.85)) | other, ORIGINAL, SHAPE)


def test_a_rehearsal_is_not_announced():
    with pytest.raises(NotReady, match="scripted"):
        announce_rewrite.entry(
            DATASET | {"teacher": "scripted"}, summary((0.6, 0.8, 0.9), (0.4, 0.7, 0.85)), ORIGINAL, SHAPE
        )
