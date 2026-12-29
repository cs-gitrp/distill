"""Is "hope" somebody here, or just hope? For a word in small letters, once a person of that name is known.

The name model can't say: put any name in its place and it sees a person nearly everywhere, "we rohan this helps"
included. So what stands around the word decides. Some places are only for a person ("ask hope", "hope says", "hope ka
form"), some only for a word ("the hope", "we hope", "hope the"). In between a person is assumed, because missing one is
worse than a word replaced. Except in writing that takes care of its capitals, such as a document: whoever wrote that
would have written the name with one.
"""

from __future__ import annotations

import bisect
import re

from distill_learning.word_lists import (
    CALLED,
    LITTLE,
    NO_NAME,
    NOBODY,
    PEOPLE,
    ROLE,
    ROLE_TOO,
    ROLES,
    has_nature,
    of_nature,
    too,
)


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


# A word follows these, and hardly ever a name
BEFORE_A_WORD = _words(
    """
    a an the these those this each every any no some another other such which whose per my your his her our their
    more most much many few less very too two three four five six same own
    har koi kuch kitna kitni kitne pehla pahla pehli pahli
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
    message messaged wish wished alert alerted given make makes made leave leaves buy buys bought cook cooked save saved
    find finds
    """
)
AFTER_A_NAME = _words(
    """
    says said told tells asks asked wants wanted needed lives lived works worked moved signed sent went thinks
    thought knows knew called calls writes wrote replied agreed refuses refused doesn't didn't hasn't hadn't isn't
    wasn't won't can't couldn't doesnt didnt hasnt hadnt isnt wasnt wont cant couldnt lost died left forgot gave
    joined joins agrees insists insisted promised texted messaged emailed phoned ka ki ke ko ne se ji bhi bhai didi
    """
)
AFTER_A_VERB = _words(
    "a an the this that these those me you him us them it my your his her our their its i we they he she"
)
BESIDE = _words("to with for from by about of at on than like behind beside near against without")
# "three hours of sunshine", "a lack of courage"
HOW_MUCH = _words(
    """
    minutes hours days weeks months years lot lots bit piece pieces cup cups glass bottle bag box spoon spoons pound
    pounds kilo kilos gram grams litre litres amount level levels degree kind kinds type types sort sorts lack loss
    source sources sense feeling act sign signs form forms full plenty enough
    """
)
TO_DO = _words("have want need going like able how try wish used easy hard ability right decide decision ultimately")
QUALITY = re.compile(r"\w{2,}(?:al|ive|ous|ful|less|able|ible|ic)$")
NO_QUALITY = _words(  # Nouns and verbs that end like it: by Open English WordNet none of them is an adjective
    """
    acquittal acrylic admiral appeal appraisal approval archive arrival arrive arsenal beehive betrayal burial canal
    cannibal carnival cleric clinic coal conceal conceive contrive credential critic crystal cupful deal deceive denial
    deprive derive detective dial disable disapproval dismissal disposal drive enable fabric festival forgive frolic
    funeral garlic goal handful heal hospital incentive interval journal logic mammal marshal meal medal memorial
    mouthful music oatmeal ordeal outlive panic parable peal perceive perspective petal picnic portal portrayal
    proposal rascal receive recital referral refusal rehearsal relic relive removal renewal repeal republic retrieval
    reveal reversal revival revive sandal scandal seal skeptic spoonful squeal statistic steal strive survival survive
    syllable table cable tablespoonful tactic thrive timetable topic traffic trial tribunal vandal vegetable waive
    withdrawal zeal
    manual individual public relative executive representative plastic official professional criminal rival animal
    rental
    """
)
MONTHS = _words("january february march april may june july august september october november december")
WHEN = _words("in since by until till before after from on this last next early late mid during between through")
HAIL = _words("hi hello hey morning afternoon evening thanks you sorry welcome")
# "my manager rejoice", "our new colleague, hope"
WHOSE = _words("my our his her their mera meri mere hamara hamari hamare apna apni apne uska uski unka unki")
KIN = _words(  # "new team lead", "mother in law", "meri beti"
    """
    lead starter law mate beti beta bete bachcha bacche bachche bachchi behen behan bahen bhai bhaiya didi dost maa papa
    pita mata pati patni biwi chacha chachi mama mami nana nani dada dadi bhabhi saas sasur padosi padosan
    """
)
ONE = ROLES | ROLE | ROLE_TOO | KIN  # and not many, or "my customers hope" would be about somebody called Hope
SOMEBODY = ONE - {word + "s" for word in ONE} - LITTLE - _words("i me he she you we they who naam and or other new")
# "a message to hope", "a gift for hope", "lunch with hope"
WROTE = _words(
    "message messages email emails mail mails text texts reply letter letters note call calls gift present card"
)
MADE_FOR = _words("message messages text letter note gift present card")  # not "the weather calls for rain"
MET = WROTE | _words(
    """
    chat talk talked talking speak spoke spoken speaking write wrote written writing meeting lunch dinner coffee
    breakfast appointment married engaged live lives living lived moved work works worked working share shared sharing
    trip sessions session shift
    """
)
SAYS = _words(
    """
    says said told tells asks asked thinks thought knows knew wants wanted replied replies agreed agrees refuses refused
    insists insisted promised promises forgot forgets hates loves apologised texted messaged emailed phoned joined
    joins gave sent sends
    """
)
ASKED = _words(
    """
    ask asks asked asking tell told telling remind reminded inform informed notify notified invite invited hi hello hey
    dear uncle aunt aunty auntie cousin nephew niece mr mrs ms miss dr named
    """
)
# What only somebody has: "hope's birthday", "the birthday of hope", "hope ke ghar"
HAS = _words(
    """
    birthday number phone mobile email address contact wedding house flat parents mother father mom dad sister brother
    husband wife son daughter
    """
)
HAS_IN_HINDI = HAS | _words(
    "ghar janamdin shaadi shadi message messages text papa mummy maa bhai behen behan beta beti pati patni room bill"
)
OF_WHOM = _words("address birthday number email contact phone name wedding house age")
# "hope ko message karo", "hope ko ek mail bhejo"
TELL = _words(
    """
    message msg text call email mail phone bolo bol bole boliye bolna batao bata bataye bataiye batana kaho keh kehna
    puchho pucho puch puche puchiye poochho yaad milna mila mile milne bulao bulana invite reply notify remind wish
    baat jawab inform bhejo bhej bheje bhejna bhejiye
    """
)
FEASTS = _words("new birthday anniversary christmas easter diwali holi eid")
MEAL = _words("meeting lunch dinner appointment coffee call date breakfast")
ENDS = frozenset({"", ".", ",", "?", "!", "and"})
OF = _words("ka ki ke")
NOT_DONE = _words("doesn't didn't hasn't isn't wasn't doesnt didnt hasnt isnt wasnt")
STARTS = frozenset({"", ",", ".", "!", "?", ":", *"to and or please pls just i you we ll i'll then also".split()})
CLAUSE = _words(
    "but so if when that because bc since as while says said think thought why what where how yes no hope and"
)
HINDI_STARTS = _words("aur kya aap ap agar kal aaj abhi toh to lekin mujhe muje kripya zara phir")
HELPS = _words("will may")  # they stand before nearly every other verb, so here only a clear sign makes a person
SMALL = re.compile(r"(?<![\w'’@/.-])[a-z]{3,}(?![\w@/-])")
PIECE = re.compile(r"[^\W_]+(?:['’][^\W\d_]+)?|[^\w\s]|\n")
LONG = 150  # letters. A shorter line may be somebody's own, whose phone puts a capital at the start and nowhere else


class Around:
    """The words around places in one text. It is cut into words once and what is found out about its lines is kept, so
    a line of any length costs no more than its letters."""

    def __init__(self, text: str) -> None:
        self.text = text
        self._lines = [0, *(m.end() for m in re.finditer("\n", text)), len(text) + 1]
        self._with_care: dict[int, bool] = {}
        self._pieces: list[tuple[int, int]] = []
        self._words: list[str] = []
        self._near: dict[tuple[int, int], tuple[list[str], list[str]]] = {}
        self._known: dict[tuple[int, int], bool | None] = {}

    def is_person(self, start: int, end: int, surely: bool = True) -> bool:
        """Whether the word at this place, which somebody is called, is about somebody. Unless `surely` somebody is,
        only when it is clear."""
        signs = self._signs(start, end)
        return signs if signs is not None else surely and not self._careful(start)

    def is_word(self, start: int, end: int) -> bool:
        """Whether what stands around it says that this is only the word."""
        return self._signs(start, end) is False

    def clearly(self, start: int, end: int) -> bool:
        """Whether the words around it speak of somebody even if nothing else says that there is such a person. Fewer
        signs than in `is_person`, only those that hardly ever stand at a word: "a message to rejoice"."""
        if self._signs(start, end) is False:
            return False
        owns = self.text[end : end + 2].lower() in ("'s", "’s")
        return _clearly(self.text[start:end].lower(), *self._beside(start, end), owns)

    def _signs(self, start: int, end: int) -> bool | None:
        if (start, end) not in self._known:
            joined = "-" in (self.text[end : end + 1], self.text[max(0, start - 1) : start])  # "best-selling"
            owns = self.text[end : end + 2].lower() in ("'s", "’s")
            signs = False if joined else _signs(self.text[start:end].lower(), *self._beside(start, end), owns)
            self._known[start, end] = signs
        return self._known[start, end]

    def _beside(self, start: int, end: int) -> tuple[list[str], list[str]]:
        """The six words and marks of the same line before this place, and the four after it."""
        if (start, end) in self._near:
            return self._near[start, end]
        if not self._pieces:
            self._pieces = [m.span() for m in PIECE.finditer(self.text)]
            self._words = [self.text[a:b].lower().replace("’", "'") for a, b in self._pieces]
        at = bisect.bisect_left(self._pieces, (start, 0))
        first = max(0, at - 6)
        if at and self._pieces[at - 1][1] > start:
            at -= 1
        before = self._words[first:at]
        while at < len(self._pieces) and self._pieces[at][0] < end:  # with what is left of "hope's"
            at += 1
        after = self._words[at : at + 4]
        if "\n" in before:
            before = before[len(before) - before[::-1].index("\n") :]
        if "\n" in after:
            after = after[: after.index("\n")]
        self._near[start, end] = [""] * (6 - len(before)) + before, [*after, "", "", "", ""][:4]
        return self._near[start, end]

    def _careful(self, at: int) -> bool:
        line = bisect.bisect_right(self._lines, at) - 1
        if line not in self._with_care:
            self._with_care[line] = _with_care(self.text[self._lines[line] : self._lines[line + 1] - 1])
        return self._with_care[line]


def is_person(text: str, start: int, end: int, surely: bool = True) -> bool:
    return Around(text).is_person(start, end, surely)


def is_term(text: str, start: int, end: int) -> bool:
    """Whether a word with a capital is part of a term or a list of terms: "the Buddy Scheme", "Fire Warden",
    "Respect, Courage, Care and Honesty"."""
    then = re.match(r" ([A-Z][a-z]+)\b", text[end : end + 30])
    if then and (low := then[1].lower()) in NO_NAME and low not in PEOPLE and low not in LITTLE:
        return True
    if text[start:end].lower() in ROLE_TOO and (
        m := re.search(r"\b([A-Z][a-z]+)\s+$", text[max(0, start - 30) : start])
    ):
        return ((low := m[1].lower()) in NO_NAME or too(low)) and low not in LITTLE and low not in CALLED
    before = re.search(r"\b([A-Z][a-z]+)(?:,| and| or|, and|, or) $", text[max(0, start - 40) : start])
    after = re.match(r"(?:,| and| or|, and|, or) ([A-Z][a-z]+)\b", text[end : end + 40])
    beside = {m[1].lower() for m in (before, after) if m}
    return any(w in NOBODY and w not in ROLES for w in beside)


def spoken_of(text: str) -> list[tuple[int, int]]:
    """People in small letters who are called like a word, where the words around it are clear."""
    around = Around(text)
    return [m.span() for m in SMALL.finditer(text) if m[0] in CALLED and around.clearly(*m.span())]


def _clearly(word: str, before: list[str], after: list[str], owns: bool) -> bool:
    second, first = before[-2:]
    then = after[0]
    if (owns and then in HAS) or (then in OF and after[1] in HAS_IN_HINDI) or (then == "ko" and TELL & {*after[1:]}):
        return True
    if then in ENDS and first in ("of", "for") and second in OF_WHOM:
        return True
    if then in ENDS and first == "with" and MEAL & {*before}:  # "a meeting on friday with hope"
        return True
    if first == "," and word in SOMEBODY:  # "a friend, colleague, boss or other authority"
        return False
    if (first in ("ask", "asked") and then == "questions") or then in FEASTS:  # "ask key questions", "happy new year"
        return False
    if first in ("called", "named") and second in SOMEBODY:
        return True
    if then == "here" and first in STARTS and after[1] in (",", ".", "from", "again"):  # "hope here, from flat 9"
        return True
    if first in ("hi", "hey"):  # "aise hi" is Hindi
        return second in ("", ",", ".", "!", "?")
    if _is_introduced(before, then) or first in ASKED:
        return True
    if first in ("text", "message", "email", "call", "phone") and second in STARTS:
        return then not in ("of", "from", "for", "?")
    if (
        first in ("send", "give", "show", "owe", "lend", "pay", "wish") and then in ("a", "an", "the", "my", "this")
    ) or (first == "let" and then == "know"):
        return True
    if then in ("ko", "ne", "se") and (first in STARTS or first in HINDI_STARTS):  # "hope ne kaha", but "kal sham ko"
        return not of_nature(word)
    if then in SAYS or (then in NOT_DONE and first in ("", ",", ".", "and")):
        return first in STARTS or first in CLAUSE  # not "the architecture doc says"
    return (
        first in ("did", "has")
        and second in ("", ",", ".", "?", "and", "but", "when", "why", "what")
        and (then not in ("the", "a", "an", "of", "?", "") and not then.isdigit())
    )


def _is_introduced(before: list[str], then: str) -> bool:
    """ "my manager hope says", "a friend, hope, and", "an email to hope", "hope here, from the third floor"."""
    second, first = before[-2:]
    if first == "is" and second == "this" and before[-3] in HAIL:  # "hi this is hope i have a question"
        return True
    if then in AFTER_A_VERB:  # "my tenant found the"
        return False
    who, further = (second, before[:-2]) if first == "," else (first, before[:-1])
    if who in SOMEBODY and further[-1:] != ["the"]:
        near = further[-3:]
        if any(w in WHOSE for w in near):
            return True
        if first == "," and who not in CALLED and any(w in ("a", "an", "new") for w in near):  # not "a page, banner"
            return True
    if (
        (second in WROTE and first in ("to", "from"))
        or (second in MADE_FOR and first == "for")
        or (second in MET and first in ("to", "with"))
    ):
        return True
    return (first == "and" and second == "me") or (first == "," and second == "me" and then in (",", "and"))


def _signs(word: str, before: list[str], after: list[str], owns: bool) -> bool | None:
    """None when what stands around the word fits both."""
    third, second, first = before[-3:]
    then, later = after[:2]
    if first in BEFORE_A_WORD:
        return None if first == "this" and owns else False
    if first == "it" and second in ("was", "is", "isn't", "wasn't") and word not in HELPS:
        return True
    if (
        (first in ("does", "do") and then in ("mean", "stand"))
        or first in ("word", "term")
        or then in ("means", "meaning")
    ):
        return False
    if first in WHO_DOES or (first in MAY_DO and second in WHO_DOES):
        return False
    if first in ("called", "named") and second in SOMEBODY:
        return True
    if first == "its":  # or "it's"
        return True if then in ("again", "here") else None
    if then in OF and of_nature(word) and has_nature(later):
        return False  # "suraj ki roshni" is sunlight
    if first in OF and of_nature(second) and has_nature(word):
        return False
    if then in ("people", "children", "men", "women") or (
        then.endswith("s") and then[:-1] in SOMEBODY
    ):  # "young tenants"
        return False
    if owns or then in AFTER_A_NAME or (then == "and" and later in ("i", "me", "my")):
        return True
    if then == "here" and later in (",", ".", "!", "from", "again") and first in ("", ",", ".", "!", *HAIL):
        return True
    if word not in HELPS and _is_introduced(before, then):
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
    if then in AFTER_A_VERB and first not in GIVES and first not in BESIDE:
        return False
    if (first == "to" and second in TO_DO) or (first == "of" and second in HOW_MUCH):
        return False
    return None


def _with_care(line: str) -> bool:
    """Long, every sentence with a capital, and no "i" for "I"."""
    if len(line) < LONG or re.search(r"(?<![\w.])i(?![\w.])", line):
        return False
    begins = re.findall(r"(?:^|[.!?]\s{1,3})[^\w]{0,5}(\w)", line)
    return sum(c.isupper() or c.isdigit() for c in begins) >= 0.8 * len(begins) > 0
