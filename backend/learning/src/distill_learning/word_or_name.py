"""Is "hope" somebody here, or just hope? For a word in small letters, once a person of that name is known.

The name model can't say: put any name in its place and it sees a person nearly everywhere, "we rohan this helps"
included. So what stands around the word decides. Some places are only for a person ("ask hope", "hope says", "hope ka
form"), some only for a word ("the hope", "we hope", "hope the"). In between a person is assumed, because missing one is
worse than a word replaced. Except in writing that takes care of its capitals, such as a document: whoever wrote that
would have written the name with one.
"""

from __future__ import annotations

import re


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


# A word follows these, and hardly ever a name
BEFORE_A_WORD = _words(
    """
    a an the these those this each every any no some another other such which whose my your his her its our their
    more most much many few less very too two three four five six same own
    """
)
WHO_DOES = _words("i you he she we they it i'll you'll we'll they'll there")
MAY_DO = _words(
    "do don't didn't can can't could couldn't would wouldn't should shouldn't must might won't never always also"
)
# A name follows these, and hardly ever a word
BEFORE_A_NAME = _words(
    """
    ask asks asked asking tell tells told telling call calls called calling phone phoned text texted email emailed
    remind reminded inform informed notify invite invited thank thanks met meet meets married named did does
    hi hello hey dear mr mrs ms miss dr aunt aunty auntie uncle poor friend brother sister son daughter wife husband
    mother father mom mum dad cousin nephew niece neighbour neighbor flatmate roommate colleague boss grandma grandpa
    aur kal kya toh lekin
    """
)
# Whoever these are done to can have something behind it: "tell hope the truth"
GIVES = BEFORE_A_NAME | _words(
    """
    give gives gave send sends sent show shows showed owe owes owed pay pays paid charge charges charged offer offered
    teach taught bring brought hand handed lend lent get got add adds added remove removed help helped let lets
    """
)
AFTER_A_NAME = _words(
    """
    says said told tells asks asked wants wanted needed lives lived works worked moved signed sent went thinks thought
    knows knew called calls writes wrote replied agreed refuses refused doesn't didn't hasn't hadn't isn't wasn't won't
    can't couldn't lost died left forgot
    ka ki ke ko ne se ji bhi bhai didi
    """
)
AFTER_A_VERB = _words(
    "a an the this that these those me you him us them it my your his her our their its i we they he she"
)
BESIDE = _words("to with for from by about of at on than like behind beside near against without")
TO_DO = _words("have want need going like able how try wish used easy hard ability right decide decision ultimately")
QUALITY = re.compile(r"\w{2,}(?:al|ive|ous|ful|less|able|ible|ic)$")
NO_QUALITY = _words(
    """
    receive arrive drive survive forgive enable disable table cable trial rental approval refusal proposal referral
    hospital renewal appeal deal meal manual individual public clinic topic traffic relative detective executive
    representative music plastic picnic festival journal official professional criminal rival animal
    """
)
MONTHS = _words("january february march april may june july august september october november december")
WHEN = _words("in since by until till before after from on this last next early late mid during between through")
HAIL = _words("hi hello hey morning afternoon evening thanks you sorry welcome")
HELPS = _words("will may")  # they stand before nearly every other verb, so here only a clear sign makes a person
LINE = re.compile(r"[^\n]*")
PIECE = re.compile(r"[^\W_]+(?:['’][^\W\d_]+)?|[^\w\s]")
LONG = 150  # letters. A shorter line may be somebody's own, whose phone puts a capital at the start and nowhere else


def is_person(text: str, start: int, end: int, surely: bool = True) -> bool:
    """Whether the word at this place, which somebody is called, is about somebody. Unless `surely` somebody is, only
    when it is clear."""
    begin = text.rfind("\n", 0, start) + 1
    line = LINE.match(text, begin)
    assert line  # noqa: S101 - it matches everywhere
    signs = _signs(line[0], start - begin, end - begin)
    return signs if signs is not None else surely and not _with_care(line[0])


def _signs(line: str, start: int, end: int) -> bool | None:
    """None when what stands around the word fits both."""
    word = line[start:end].lower()
    before = [w.lower().replace("’", "'") for w in PIECE.findall(line[max(0, start - 40) : start])][-3:]
    after = [w.lower().replace("’", "'") for w in PIECE.findall(line[end : end + 40])][:2]
    third, second, first = ["", "", "", *before][-3:]
    then, later = [*after, "", ""][:2]
    owns = line[end : end + 2].lower() in ("'s", "’s")
    if (then == "-" and line[end] == "-") or (first == "-" and line[start - 1] == "-"):
        return False
    if first in BEFORE_A_WORD:
        return None if first == "this" and owns else False
    if first == "it" and second in ("was", "is", "isn't", "wasn't") and word not in HELPS:
        return True
    if first in WHO_DOES or (first in MAY_DO and second in WHO_DOES):
        return False
    if owns or then in AFTER_A_NAME or (then == "and" and later in ("i", "me", "my")):
        return True
    if first == "," and second in HAIL and then in ("", ".", "!", "?", ","):
        return True
    if word in MONTHS and (first in WHEN or first.isdigit() or then.isdigit() or "from" in (second, third)):
        return False
    if word in HELPS:
        return (first in BESIDE or first in GIVES or first in ("is", "was", "has")) and then not in ("be", "not")
    if first in BEFORE_A_NAME:
        return True
    if then == "of" or (then.isdigit() and len(then) < 4) or (QUALITY.fullmatch(first) and first not in NO_QUALITY):
        return False
    if then in AFTER_A_VERB and first not in GIVES | BESIDE:
        return False
    if first == "to" and second in TO_DO:
        return False
    return None


def _with_care(line: str) -> bool:
    """Long, every sentence with a capital, and no "i" for "I"."""
    if len(line) < LONG or re.search(r"(?<![\w.])i(?![\w.])", line):
        return False
    begins = re.findall(r"(?:^|[.!?]\s+)[^\w]*(\w)", line)
    return sum(c.isupper() or c.isdigit() for c in begins) >= 0.8 * len(begins) > 0
