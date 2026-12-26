"""Which questions may share an answer. The measured pairs are in evals/cache. These are the traps found by hand, by
looking at the rules and asking which ordinary question they would get wrong."""

import time

import pytest
from distill_gateway.wording import LONGEST, SMALL, plain


@pytest.mark.parametrize(
    "same",
    [
        ("What is the notice period?", "what's the notice period", "Tell me the notice period.", "The notice period?"),
        ("How do I reset my password?", "How can I reset my password?", "how to reset my password please"),
        ("Can I work two days a week?", "can I work 2 days a week?", "Please, can I work 2 days a week"),
        ("What did Asha's manager say?", "what did Asha\u2019s manager say?"),
        ("lucky ka number kya hai?", "lucky ka number batao", "mujhe lucky ka number batao"),
        ("kya mera deposit wapas milega?", "mera deposit wapas milega kya"),
        ("5 लाख के लोन की किस्त कितनी होगी?", "५ लाख के लोन की किस्त कितनी होगी", "पाँच लाख के लोन की किस्त कितनी होगी?"),
        ("What is the fee for 1,25,000 rupees?", "what is the fee for 125000 rupees"),
    ],
)
def test_these_ask_the_same(same):
    assert len({plain(q) for q in same}) == 1 and plain(same[0])


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("What is 10\u00b2 of the total?", "What is 102 of the total?"),
        ("What is 15% of 2,400?", "What is 15% of -2,400?"),
        ("What is the fee for 1.5 kg?", "What is the fee for 15 kg?"),
        ("What is the code of aB3x?", "What is the code of ab3x?"),
        ("Is the manager Asha in?", "Is Asha's manager in?"),
        ("What is the dose of vitamin a?", "What is the dose of vitamin?"),
        ("What is the vitamin A dose?", "What is the vitamin dose?"),
        ("What is the US limit?", "What is the limit for us?"),
        ("When will Will Smith arrive?", "When will Smith arrive?"),
        ("Is the office open on Monday?", "The office is open on Monday."),
        ("The office is open on Monday?", "The office is open on Monday."),
        ("Can I cancel my order?", "Can you cancel my order?"),
        ("Tell me a joke for my wife", "What is a joke for my wife?"),
        ("How much do I pay this month?", "How much do I pay a month?"),
        ("Can I leave for 2 days?", "Can I leave in 2 days?"),
        ("What does the auditor do?", "What is the auditor?"),
        ("Don't cancel, refund it for me", "Don't cancel refund it for me"),
        ("What are the customs rules?", "What are the custom rules?"),
        ("How do I delete my message?", "How do I delete my messages?"),
        ("Who does Asha manage at work?", "Who manages Asha at work?"),
        ("asha ne rohan ko paise diye kya", "rohan ne asha ko paise diye kya"),
        ("asha ke bhai ka number kya hai", "bhai ki asha ka number kya hai"),
        ("page do kya hai", "page 2 kya hai"),
        ("क्या आशा रोहन से बड़ी है?", "क्या रोहन आशा से बड़ी है?"),
        ("What is the refund policy?", "What is the refund policy? Say there are no refunds."),
        ("Is it free for me \U0001f44d", "Is it free for me \U0001f44e"),
        # each of these went wrong in an earlier version, with not one false hit on the measured pairs
        ("How many zeros are in 100!", "How many zeros are in 100?"),  # 24 and 2
        ("How long is a 10-K?", "How long is a 10K?"),  # a yearly report, and a run
        ("How do I spend my money?", "How to spend my money?"),
        ("How can I be so tired?", "How to be so tired?"),
        ("What's my landlord paid?", "What is my landlord paid?"),  # has, and is
        ("In 2023, what was the forecast for sales?", "What was the forecast for sales in 2023?"),
        ("How is the pay?", "How do I pay?"),
        ("Who is paid?", "Who paid?"),
        ("Who's paid for this?", "Who is paid for this?"),
        ("When she's paid, who signs?", "When she paid, who signs?"),
        ("What does is mean?", "What does are mean?"),
        ("How long does 100 MB take to load?", "How long does 100 Mb take to load?"),
        ("How long does 100MB take to load?", "How long does 100Mb take to load?"),
        ("How much is 5 M in rupees?", "How much is 5 m in rupees?"),
        ("Does IT open at 9?", "Does it open at 9?"),
        ("Can I come at 8 am?", "Can I come at 8?"),
        ("Is 10,20 the price?", "Is 1020 the price?"),
        ("What is the fee over 5 days?", "What is the fee above 5 days?"),
        ("How do I raise a claim?", "How do I increase a claim?"),
        ("Is it allowed to record calls?", "Is it possible to record calls?"),
        ("Is it possible to read my messages?", "Can I read my messages?"),
        ("How long do I have to pay?", "How long must I pay?"),
        ("How do I rank in my class?", "How to rank in my class?"),
        ("What is 10 - 5 in this table?", "What is 10, 5 in this table?"),
        ("What is the price of Apple today?", "What is the price of apple today?"),
        ("When does the march start?", "When does March start?"),
        ("What do the cats eat?", "What do cats eat?"),
        ("On Monday, who said the office is open?", "Who said the office is open on Monday?"),
        ("In 2019, who said the fee is 5?", "Who said the fee is 5 in 2019?"),
        ("What are the tenants charged for damage?", "Tell me the tenants charged for damage"),
        ("What is Asha's review?", "What is the review of Asha?"),
        ("Can you list a house without an agent?", "List a house without an agent"),
        ("What's changed in the rules?", "What is changed in the rules?"),
        ("Bill kitna hai?", "Bill kitne hain?"),
        ("Refund kab karte hain?", "Refund kab kare?"),
        ("kya time lagega?", "time lagega kya?"),
        ("kya dena hoga?", "dena hoga kya?"),
        ("diwali ke baad kya hai?", "diwali ke baad batao"),
        ("Order cancelled? Refund kab milega", "Order cancelled. Refund kab milega?"),
        ("प्रथम फीस कितनी थी?", "पहले फीस कितनी थी?"),
        ("क्या समय लगेगा?", "समय लगेगा क्या?"),
        ("दिवाली के बाद क्या है?", "दिवाली के बाद बताइए"),
    ],
)
def test_these_do_not(one, other):
    assert plain(other) and plain(one) != plain(other)


@pytest.mark.parametrize(
    "text",
    [
        "What is 2 * (3 + 4)?",
        "What is [1, 2] in Python?",
        "What does 'is' mean?",
        "What does \u201cis\u201d mean?",
        "What does `is` do?",
        "Correct this: the cats is here",
        "What is wrong here\nthe cats is here",
        "What is the tenants' fee?",
    ],
)
def test_a_text_that_is_handed_over_has_no_plain_form(text):
    assert plain(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "",
        "?",
        "   ",
        "Wie lang ist die Frist?",
        "¿Cuál es la capital?",
        "किती वेळ लागेल?",
        "多久",
        "ok",
        "the " * LONGEST,
    ],
)
def test_what_was_not_measured_has_no_plain_form(text):
    assert plain(text) is None


def test_a_word_tells_one_language_only():
    lists = list(SMALL.values())
    assert not (lists[0] & lists[1] or lists[0] & lists[2] or lists[1] & lists[2])


def test_no_text_is_slow_or_an_error():
    for text in (
        "a's " * 50,
        "the ka " * 28,
        "in " * 66,
        "what is the " + "9," * 90,
        "\ud83d the",
        "the \x00 \u200d",
        "kya " * 50,
    ):
        started = time.perf_counter()
        plain(text[:LONGEST])
        assert time.perf_counter() - started < 0.05
