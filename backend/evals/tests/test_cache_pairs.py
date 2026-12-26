import pytest
from distill_evals.cache_pairs import KINDS, half, read


def test_the_halves_are_drawn_the_same_way_every_time_and_share_no_question():
    practice, test = half("practice"), half("test")
    assert practice == half("practice")
    assert not {p.family for p in practice} & {p.family for p in test}
    assert not {p.asked for p in practice} & {p.asked for p in test}
    with pytest.raises(ValueError, match="no half"):
        half("all")


def test_there_are_enough_pairs_of_every_kind_and_language():
    both = half("practice") + half("test")
    apart, same = [p for p in both if not p.may_share], [p for p in both if p.may_share]
    assert len(apart) >= 900 and len(same) >= 400
    assert {p.kind for p in apart} == KINDS
    # one wrong answer in the test half still leaves its one-sided 95% bound under 1%
    assert sum(not p.may_share for p in half("test")) >= 475
    for language in ("english", "hinglish", "hindi"):
        assert sum(p.language == language for p in apart) >= 100


def test_no_pair_is_a_question_and_itself():
    for p in half("practice") + half("test"):
        assert p.cached != p.asked and p.asked == p.asked.strip()


def test_a_line_that_is_no_pair_is_an_error(tmp_path):
    bad = tmp_path / "x.txt"
    for text in ("= no question first", "? q\nnumbr: 5", "? q\n=", "? q\nplain"):
        bad.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            list(read(bad, "english"))
