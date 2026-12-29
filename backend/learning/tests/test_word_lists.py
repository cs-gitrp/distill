"""What the word lists say, and what is left of a finding once they were asked."""

import pytest
from distill_learning.names import narrowed
from distill_learning.word_lists import (
    CALLED,
    IN_HINDI,
    NO_NAME,
    builds,
    in_hindi,
    is_hindi,
    is_little_hindi,
    is_mostly_name,
    too,
)


@pytest.mark.parametrize(
    "word", ["provider", "borrowers", "preparer", "policyholder", "firefighters", "verifier", "implementers"]
)
def test_a_word_for_what_people_do_is_no_name(word):
    assert word in NO_NAME


@pytest.mark.parametrize("word", ["huntsman", "swindler", "crumb", "trader", "plumber", "lenders", "letter", "milk"])
def test_a_word_that_somebody_is_called_is_left_to_the_words_around_it(word):
    assert word not in NO_NAME
    assert too(word)


@pytest.mark.parametrize(
    "word", ["hicks", "weaver", "glover", "carver", "samer", "tamer", "singer", "poppy", "serenity", "kissinger"]
)
def test_a_name_that_only_looks_made_from_a_word_is_one(word):
    assert word not in NO_NAME


@pytest.mark.parametrize("word", ["daisy", "poppy", "donna", "bobby"])
def test_first_names_more_than_a_word(word):
    assert word in CALLED


@pytest.mark.parametrize("word", ["thoda", "thora", "ladka", "byaaj", "subah", "bheje"])
def test_hindi_words_in_any_spelling(word):
    assert is_hindi(word, IN_HINDI) or builds(word)


@pytest.mark.parametrize("word", ["sharma", "rohan", "kiran", "suraj", "aarti"])
def test_hindi_names_are_not_only_words(word):
    assert not is_hindi(word)
    assert not is_little_hindi(word, "")


@pytest.mark.parametrize("word", ["suman", "kalpana", "aarti", "arti", "neelam", "kamal", "poppy"])
def test_more_a_name_than_a_word_in_a_hindi_sentence(word):
    assert is_mostly_name(word)


@pytest.mark.parametrize("word", ["umar", "mausam", "haan", "jaane", "kardo", "subha", "kia", "manager", "रोहन"])
def test_more_a_word_than_a_name_there(word):
    assert not is_mostly_name(word)


@pytest.mark.parametrize("word", ["marvellous", "evidence", "clemency", "witness", "endurance"])
def test_first_names_from_africa_are_not_only_words(word):
    assert word not in NO_NAME


def test_things_in_nature_are_names_too():
    assert too("suraj")
    assert too("kiran")


@pytest.mark.parametrize(
    ("text", "hindi"),
    [
        ("[Khans] ka ghar", True),
        ("kal subah [maine] form bhara", True),
        ("The [Khans] moved to the first floor to be near us", False),
        ("Give it to me, [Khans] said", False),
    ],
)
def test_whether_the_words_around_are_hindi(text, hindi):
    start, end = text.index("["), text.index("]") - 1
    assert in_hindi(text.replace("[", "").replace("]", ""), start, end) is hindi


@pytest.mark.parametrize(
    ("text", "left"),
    [
        # What people do or are, alone or as a group
        ("ask the [Fire Warden] for a key", []),
        ("does the [mason] have a key", []),
        ("send it to [IRS agents] today", []),
        ("we train [staff with cybersecurity duties] twice", []),
        ("help for [families with young children] is new", []),
        ("[3 young tenants] called", []),
        ("for each [qualifying person(s)] you list", []),
        ("the [training implementers] meet", []),
        # A title of several words, wherever it stands
        ("what does a [Senior Tenant Officer] do", []),
        ("[Branch Operations Manager] aapka case dekhta hai", []),
        ("checked by: [Night Team]", []),
        ("care for the [qualify-\ning person] at home", []),
        ("many of the [em\xad\nployer] pay", []),
        ("[two or more qualifying persons] live there", []),
        ("R[ohan Moyo] called", ["Rohan Moyo"]),
        ("[You’re special] is one of the tricks", []),
        ("[policyholder] ko kab paise dene hain", []),
        # Words in a Hindi sentence
        ("[mujhe] kal form bharna tha", []),
        ("mujhe [thoda] time chahiye", []),
        ("mujhe [zyada] paise lage", []),
        # Somebody
        ("kal [Kinsey] ko call karo", ["Kinsey"]),
        ("kal [Huntsman] aaya tha", ["Huntsman"]),  # that it is a role too is no reason to leave it
        ("kal [prannath] aaya tha", ["prannath"]),  # nor that it is a Hindi word
        ("kal [karun] aaya tha", ["karun"]),  # nor "what shall I do"
        ("[borni] ne form bhara", ["borni"]),
        ("mujhe [Borni] se baat karni hai", ["Borni"]),
        ("[abhi] ko bolo ki main aa raha hoon", ["abhi"]),
        ("the lease is for [Mason]", ["Mason"]),
        ("ask [Grace Warden]", ["Grace Warden"]),
        ("is [Christian Huntsman] in", ["Christian Huntsman"]),  # no title: people are called both words
        ("please call [Mr Seller]", ["Mr Seller"]),
        ("signed by [A. Seller]", ["A. Seller"]),
        ("my nephew [marvellous] says so", ["marvellous"]),
        ("[sharma] ko kal bulao", ["sharma"]),
        ("is it [Weaver] who signed", ["Weaver"]),
        ("the [Hicks] family moved", ["Hicks"]),
        ("[tenant hope] says no", ["hope"]),  # of a finding, what can be a name
        ("a [Manager] also approves leave", []),
        ("claim a [qualifying child] first", []),
        ("how many children per [teacher] may come", []),
        ("the [doctor] was late", []),
        ("I spoke to [doctor] about it", ["doctor"]),  # somebody has that name, and nothing here says that it's none
        ("ask [Julia Child] first", ["Julia Child"]),
    ],
)
def test_what_of_a_finding_can_be_a_name(text, left):
    start, end = text.index("["), text.index("]") - 1
    text = text.replace("[", "").replace("]", "")
    assert [text[a:b] for a, b in narrowed(text, start, end)] == left


@pytest.mark.parametrize(
    "text", ["nondependent child", "biobank participants", "a qualified mitigator", "co-owner", "PDP"]
)
def test_words_with_something_before_them_and_abbreviations(text):
    assert narrowed(f"ask {text} first", 4, 4 + len(text)) == []


@pytest.mark.parametrize("text", ["my friend underwood", "ramesh driver", "sunita nurse", "SAM", "friend SAM"])
def test_somebody_beside_such_a_word_stays(text):
    assert narrowed(f"ask {text} first", 4, 4 + len(text))


@pytest.mark.parametrize("name", ["amir alam khan", "Amir Alam Khan", "Raj Kumari", "Rakesh Barr"])
def test_a_full_name_in_a_hindi_sentence_stays_whole(name):
    text = f"kal {name} se baat hui thi"
    assert narrowed(text, 4, 4 + len(name)) == [(4, 4 + len(name))]


def test_a_finding_of_any_shape_is_no_trouble():
    text = "kal 98765 ka phool, Mr. Seller's & 'Raj' (ne) kaha:\n— PDP! क्या baby को -5 .  ka's the"
    for start in range(len(text)):
        for end in range(start + 1, len(text) + 1):
            assert all(a < b <= end for a, b in narrowed(text, start, end))
