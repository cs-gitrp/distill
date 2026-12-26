import json

import pytest
from distill_core.frames import Frame, OtherWords, Swap

OLD = Frame("Rewrite the message.\n\nConversation:\n", "\n\nReturn ONLY JSON")
SWAP = Swap(OLD, Frame("Say it in full.\n", "\nJSON only"))


def asked(between, *more):
    return [{"role": "user", "content": OLD.opening + between + OLD.ending, "name": "n"}, *more]


@pytest.mark.parametrize(
    "between",
    [
        "user: pets?\n\nLatest message: how much?",
        "",
        "  \n\t ",
        "user: गोपाल क्‍या é e\u0301 \u200b\ud83d\r\n",  # joiners, two ways to write é, half a letter, a carriage return
        OLD.ending + OLD.opening + "Rewrite the message.",  # somebody types the app's own words
        '{"question": "{history}"} %s \\1 $&',
    ],
)
def test_what_people_said_goes_through_letter_for_letter(between):
    (first,) = SWAP.put(asked(between))
    assert first == {"role": "user", "content": "Say it in full.\n" + between + "\nJSON only", "name": "n"}


def test_only_the_first_message_changes_and_the_apps_own_request_does_not():
    later = {"role": "assistant", "content": OLD.opening + OLD.ending}
    mine = asked("a", later)
    before = json.dumps(mine)
    assert SWAP.put(mine)[1:] == [later] and json.dumps(mine) == before


@pytest.mark.parametrize(
    "messages",
    [
        None,
        [],
        "Rewrite",
        [None],
        [{"role": "user"}],
        [{"role": "user", "content": [{"type": "text", "text": OLD.opening + OLD.ending}]}],
        [{"role": "user", "content": OLD.opening + "a" + OLD.ending + " "}],
        [{"role": "user", "content": " " + OLD.opening + "a" + OLD.ending}],
        [{"role": "user", "content": OLD.opening.lower() + "a" + OLD.ending}],
        [{"role": "user", "content": OLD.opening + OLD.ending[1:]}],  # the two would overlap
    ],
)
def test_a_request_in_any_other_words_is_refused(messages):
    with pytest.raises(OtherWords):
        SWAP.put(messages)


def test_an_app_without_an_ending_keeps_its_last_words():
    assert Frame("Hi ", "").between("Hi there") == "there"


def test_the_hash_is_of_all_four_pieces_and_a_changed_file_is_refused():
    assert Swap.load(json.loads(json.dumps(SWAP.body()))) == SWAP
    moved = Swap(OLD, Frame("Say it in full.", "\n\nJSON only"))  # the same letters, cut elsewhere
    assert len({SWAP.hash, moved.hash, Swap(SWAP.new, SWAP.old).hash}) == 3
    with pytest.raises(ValueError, match="changed"):
        Swap.load(SWAP.body() | {"new": {"opening": "Do as you like.\n", "ending": ""}})
