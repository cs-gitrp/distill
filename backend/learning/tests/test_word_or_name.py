import pytest
from distill_learning.word_or_name import is_person

LONG = (
    "The agency reviews every claim within thirty days. {} remains the first concern of the reviewers, and a second "
    "letter is sent only when the file is not complete."
)


def about(text, word, **how):
    start = text.index(word)
    return is_person(text, start, start + len(word), **how)


@pytest.mark.parametrize(
    ("word", "text"),
    [
        ("hope", "ask hope what the letter said"),
        ("hope", "did hope get the refund"),
        ("hope", "hope says it is paid"),
        ("hope", "hope and me are both on the lease"),
        ("hope", "hope ka form kahan hai"),
        ("hope", "aur hope ke liye kya rule hai"),
        ("hope", "tell hope the truth"),
        ("will", "will says no"),
        ("will", "send it to will"),
        ("may", "ask may"),
        ("may", "may ne form bhar diya"),
        ("best", "hi best, did you see it"),
        ("HOPE", "ASK HOPE ABOUT IT"),
        ("May", "Good morning, May. What is it about?"),
        ("will", "thanks, will"),
    ],
)
def test_clear_signs_of_a_person(word, text):
    assert about(text, word) and about(text, word, surely=False)


@pytest.mark.parametrize(
    ("word", "text"),
    [
        ("hope", "i hope this helps"),
        ("hope", "the hope is small"),
        ("hope", "hope the card arrives"),
        ("hope", "there is no hope"),
        ("will", "will it renew by itself"),
        ("will", "when will the money come"),
        ("will", "the tenant will pay"),
        ("may", "may i pay in parts"),
        ("may", "it ends in may"),
        ("may", "due by may 5"),
        ("page", "go to page 12"),
        ("hope", "thanks, hope this helps"),
        ("will", "thanks, will do"),
        ("best", "a best-selling book"),
        ("mark", "can you mark it"),
        ("grant", "grant of licence"),
    ],
)
def test_clear_signs_of_a_word(word, text):
    assert not about(text, word)


def test_when_it_is_not_clear_somebody_who_is_there_counts():
    assert about("what does page 4 say about hope", "hope")
    assert not about("what does page 4 say about hope", "hope", surely=False)
    assert about("he left and hope stayed", "hope")
    assert about("is this hope's policy", "hope") and not about("this hope is all i have", "hope")


def test_who_writes_with_care_would_have_given_a_name_its_capital():
    assert not about(LONG.format("After the hearing, hope"), "hope")
    assert about(LONG.format("After the hearing, i said, hope"), "hope")
    assert about(LONG.lower().format("after the hearing hope"), "hope")
    assert about(LONG.format("Later they asked hope, who"), "hope")  # clear is clear


def test_a_line_is_read_alone():
    assert about("i do not see the\nhope\nis 62", "hope")
    assert is_person("hope", 0, 4)


def test_any_length_is_read_in_no_time():
    text = "hope " * 200_000
    assert is_person(text, 500_000, 500_004) in (True, False)
