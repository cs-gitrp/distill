import announce_rewrite
import make_card
import pytest
from distill_evals.card import NotReady
from distill_evals.ledger import NEEDED

DATASET = {"id": "sha256:d", "teacher": "gpt-oss-20b-Q8_0.gguf", "rows": {"train": 1800, "dev": 250, "golden": 1100}}
DATASET |= {"teacher_reply_unusable": {"train": 55, "dev": 3}}
DATASET |= {"teachers": [{"model": "gpt-oss-20b", "provider": "self-hosted", "policy": "yes"}]}


def summary(teacher, wrong, **more):
    who = {"raw": 0.2, "wrong": 0.9, "meant": 0.95, "teacher": 0.9} | more
    found = {
        f"in_first_{k}": who | {"teacher": t, "wrong": w} for k, t, w in zip((1, 3, 5), teacher, wrong, strict=True)
    }
    return {"part": "dev", "dataset": "sha256:d", "all": {"about_the_subject": who} | found}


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
    body = announce_rewrite.entry(DATASET, summary((0.6, 0.8, 0.9), (0.4, 0.7, 0.85)))
    assert all(body[k] for k in NEEDED["preregister"])
    assert body["places"] == 1 and body["extra_margin"] == make_card.EXTRA_MARGIN
    assert (body["slice"], body["dataset"]) == ("documind/rewrite", "sha256:d")
    assert (make_card.ROOT / announce_rewrite.BARS).is_file() and "1100 goldens" in body["data"]
    assert (make_card.ROOT / announce_rewrite.ADDED).is_file() and "1745 calls to learn from" in body["data"]
    assert "above -3 points" in body["bar"] and "all 36 must-pass cases" in body["bar"]
    assert body["cases"].startswith("sha256:") and body["prices"]["original"]["model"] == make_card.ORIGINAL


def test_nothing_is_announced_for_what_nobody_may_have_taught():
    with pytest.raises(NotReady, match="nothing says that this was allowed"):
        announce_rewrite.entry(DATASET | {"teachers": []}, summary((0.6, 0.8, 0.9), (0.4, 0.7, 0.85)))


@pytest.mark.parametrize("other", [{"part": "golden"}, {"dataset": "sha256:rehearsal"}])
def test_only_this_datas_development_questions_decide_how_it_is_counted(other):
    with pytest.raises(NotReady, match="not the development questions"):
        announce_rewrite.entry(DATASET, summary((0.6, 0.8, 0.9), (0.4, 0.7, 0.85)) | other)


def test_a_rehearsal_is_not_announced():
    with pytest.raises(NotReady, match="scripted"):
        announce_rewrite.entry(DATASET | {"teacher": "scripted"}, summary((0.6, 0.8, 0.9), (0.4, 0.7, 0.85)))
