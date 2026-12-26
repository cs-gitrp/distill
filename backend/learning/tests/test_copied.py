"""All conversations here are made up."""

import pytest
from distill_learning.copied import MANY, Said

GIVEN = "Rewrite the user's latest message as one self-contained question.\n\nConversation:\n"
TALK = "user: My name is Pooja Nair, flat 4207-B. Can the landlord keep the deposit for a broken window?"
HINDI = "user: मेरा नाम गोपाल कृष्णन है और किराया कितना है"


def said(*texts, people=1):
    return Said([(f"p{i}", t) for i in range(people) for t in texts], [GIVEN])


@pytest.mark.parametrize(
    "text",
    [
        "Example: can the landlord keep the deposit?",
        "Example: CAN  the\nlandlord, 'keep' the — deposit!",  # other signs between the same words
        "Example: c\u200ban the land\u00adlord keep the deposit",  # signs nobody sees
        "Example: ｃａｎ ｔｈｅ ｌａｎｄｌｏｒｄ ｋｅｅｐ ｔｈｅ deposit",  # wide letters
    ],
)
def test_five_words_in_a_row_from_one_persons_chat_are_copied(text):
    assert said(TALK).in_(text).runs


def test_a_name_a_number_and_a_code_are_copied_on_their_own():
    assert said(TALK).in_("If Pooja asks, say who. Nair too.").words == 2
    assert said(TALK).in_("such as 4207").words == 1
    assert said(TALK).in_("As in flat 4,207").words == 0  # a limit: written in another way it isn't found


def test_hindi_words_are_whole_words():
    assert said(HINDI).in_("जैसे: गोपाल").words == 1
    assert said(HINDI).in_("नाम गोपाल कृष्णन है और").runs == 1
    assert not said(HINDI).in_("गोपा")  # the beginning of a word is another word


def test_what_was_given_to_start_with_and_ordinary_words_are_nobodys():
    s = said(TALK, "user: Rewrite the user's latest message as one self-contained question, Zubeida")
    assert not s.in_(GIVEN, "Name the landlord, the deposit and the window when the last message leaves them out.")
    assert not s.in_("")
    assert s.in_("Zubeida")


def test_what_many_people_say_belongs_to_nobody():
    text = "What does 'can the landlord keep the' lean on? Ask Pooja."
    assert said(TALK, people=MANY - 1).in_(text)
    assert not said(TALK, people=MANY).in_(text)
    assert said(*[TALK] * 20).in_(text)  # one person who says it twenty times is one person


def test_two_conversations_do_not_make_one_sentence():
    s = said("can the landlord", "keep the deposit")
    assert s.in_("can the landlord keep the deposit").runs == 0


def test_the_pieces_are_counted_and_never_told():
    found = said(TALK).in_("Pooja Nair: can the landlord keep the deposit")
    assert found and "ooja" not in repr(found)
