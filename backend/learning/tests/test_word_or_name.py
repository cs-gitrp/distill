import re
import time

import pytest
from distill_learning.names import NameFinder
from distill_learning.scrub import Scrubber
from distill_learning.word_or_name import Around, is_person, is_term, spoken_of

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
        ("hope", "my supervisor hope is on leave"),
        ("hope", "we have a new lodger, hope, since june"),
        ("hope", "its hope again"),
        ("hope", "hope here, from flat 9"),
        ("hope", "i have lunch with hope"),
        ("hope", "a cleaner called hope"),
        ("suraj", "suraj ki salary"),
        ("suraj", "suraj ka PAN card"),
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
        ("suraj", "suraj ki roshni"),
        ("kamal", "kamal ka phool"),
        ("kiran", "pehli kiran"),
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


@pytest.mark.parametrize(
    "text",
    [
        "my supervisor [daisy] wrote to me",
        "is there a message from [daisy]",
        "ask [daisy] if she has the key",
        "tell my boss i am late. did [daisy] send it",
        "text [daisy] that i am outside",
        "let [daisy] know",
        "[daisy] ko message karo",
        "when [daisy] says yes we sign",
        "me and [daisy] share the flat",
        "hi this is [daisy] i have a question",
        "what is [daisy]'s phone number",
        "what is the birthday of [daisy]?",
        "a meeting on friday with [daisy]",
        "message [daisy] that i am late",
        "wish [daisy] a happy birthday",
        "kal tak [daisy] ko ek mail bhejo",
        "kya ye [daisy] ke ghar ka bill hai",
    ],
)
def test_people_nobody_has_found_yet(text):
    start = text.index("[")
    assert spoken_of(text.replace("[", "").replace("]", "")) == [(start, start + 5)]


@pytest.mark.parametrize(
    "text",
    [
        "i have a daisy on my desk",
        "the daisy is a flower",
        "plant daisy seeds in march",
        "is there a message from home",  # few are called that, and everybody has one
        "what does line 34 mean",
        "Daisy says so",  # with a capital the name model sees it
        "daisy-chain the lamps",
        "@daisy",
        "a message from the pilot",
        "ask key questions",  # some are called Key
        "a friend, colleague, boss or other authority",
        "a login page, banner or similar",
        "my customers hope that it is paid",
        "pencil box mein daisy ko lagao",
    ],
)
def test_words_that_are_nobody_as_long_as_nobody_was_found(text):
    assert spoken_of(text) == []


@pytest.mark.parametrize(
    ("word", "text"),
    [
        ("Grace", "How long is the Grace Period?"),
        ("Butler", "Ask the Head Butler."),
        ("Honor", "Our values are Teamwork, Honor and Kindness."),
    ],
)
def test_a_term_with_capitals(word, text):
    start = text.index(word)
    assert is_term(text, start, start + len(word))


@pytest.mark.parametrize("text", ["I asked Grace about it.", "Rohan, Grace and Asha", "Grace Manager", "Lead Grace"])
def test_somebody_with_a_capital_is_no_term(text):
    start = text.index("Grace")
    assert not is_term(text, start, start + 5)


def test_any_length_is_read_in_no_time():
    text = "hope " * 20_000
    around, begin = Around(text), time.perf_counter()
    spoken_of(text)
    assert all(around.is_person(at, at + 4) in (True, False) for at in range(0, len(text), 5))
    assert time.perf_counter() - begin < 3  # here it takes 0.5 s; with a look at the whole line each time, minutes


@pytest.mark.parametrize("text", ["hope ", "Hope ", "hope, ", "hope's ", "Respect, Courage, Hope and "])
def test_a_long_line_full_of_somebody_is_scrubbed_in_no_time(text):
    line = text * (100_000 // len(text))
    scrubber = Scrubber(lambda t: [m.span() for m in re.finditer("(?i)hope", t)], b"0" * 32)
    begin = time.perf_counter()
    scrubber.find(line)
    assert time.perf_counter() - begin < 6  # here it takes 1 s; with a set of words made anew each time, 27 s


class Sees:
    """Stands in for a model that sees this one name."""

    def __init__(self, name):
        self.name = name

    def predict_entities(self, text, labels, threshold):
        return [{"start": m.start(), "end": m.end(), "score": 0.9} for m in re.finditer(self.name, text)]


@pytest.mark.parametrize("name", ["shields", "burger", "Light", "mark shields"])
@pytest.mark.parametrize("text", ["The report by {} is late.", "Is {} on the list?", "I spoke to {} about it."])
def test_what_the_model_sees_stays_hidden_where_nothing_says_it_is_a_word(name, text):
    found = Scrubber(NameFinder(Sees(name)), b"0" * 32).find(text.format(name))
    assert [(s.start, s.end) for s in found] == [(text.index("{"), text.index("{") + len(name))]


def test_a_term_the_model_takes_for_somebody_is_not_hidden():
    text = "Our values are Teamwork, Courage and Kindness. Which value comes after Courage in the handbook?"
    assert Scrubber(NameFinder(Sees("Courage")), b"0" * 32).find(text) == []


@pytest.mark.parametrize("text", ["Contact\nBusiness \nLeader:\nPhone", "Contact: Business Leader, phone"])
def test_a_title_over_two_lines_is_not_cut_in_the_middle(text):
    assert Scrubber(NameFinder(Sees(r"Business\s+Leader")), b"0" * 32).find(text) == []
