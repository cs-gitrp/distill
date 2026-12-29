"""Finds people's names with GLiNER, the model that won the comparison in `tools/spikes/name_models.py`.

Needs `gliner==0.2.31 tiktoken protobuf` and torch, which nothing else in this package does. They are large, so only the
jobs that scrub install them.
"""

from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

MODEL = "urchade/gliner_multi_pii-v1"
THRESHOLD = 0.5
WINDOW, OVERLAP = 600, 100  # characters; the model reads a limited number of words at once
REMEMBERED = 20_000  # pieces
# The model calls every word for a person a name: "you", "user", "staff". Replacing those garbles an app's instructions
# and hides nobody, so a finding made only of these is dropped. Nothing that is also somebody's name belongs here.
ROLES = frozenset(
    """
    i me my mine myself we us our ours ourselves you your yours yourself yourselves he him his himself she her hers
    herself they them their theirs themselves who whom whose someone somebody anyone anybody everyone everybody nobody
    user users assistant assistants system human humans person persons people individual individuals customer customers
    client clients employee employees staff worker workers member members owner owners author authors reader readers
    applicant applicants candidate candidates tenant tenants landlord patient patients doctor doctors nurse nurses
    teacher teachers student students parent parents child children kid kids babies infant infants adult adults
    man men woman women boy boys girl girls mother father brother sister son daughter wife husband spouse family
    manager managers admin admins administrator administrators operator operators vendor vendors supplier suppliers
    contractor contractors professional professionals expert experts agent agents officer officers citizen citizens
    aap tum tumhara aapka mera meri mere mujhe hum hamara unka uska iska naam bhai bhaiya didi
    मैं मैंने मेरा मेरी मेरे मुझे हम हमने हमें हमारा हमारी हमारे आप आपने आपको आपका आपकी आपके तुम तुम्हें तुम्हारा तुम्हारी तुम्हारे
    वह वे यह ये इस उस इन उन इसका इसकी इसके उसका उसकी उसके उनका उनकी उनके अपना अपनी अपने कौन कोई सभी
    लोग लोगों व्यक्ति व्यक्तियों व्यक्तिगत ग्राहक ग्राहकों मरीज़ मरीज मरीज़ों मरीजों डॉक्टर डॉक्टरों नर्स बच्चे बच्चा बच्ची बच्चों
    कर्मचारी कर्मचारियों उपयोगकर्ता उपयोगकर्ताओं करदाता करदाताओं निवेशक निवेशकों छात्र छात्रों किशोरों वयस्क वयस्कों
    पति पत्नी जीवनसाथी रिश्तेदार रिश्तेदारों परिवार किराएदार किरायेदार सहायक
    अगर यदि और या कि जो जब तो भी का की के को से में पर एक दो अन्य अलग दूसरा दूसरी दूसरे पहला पहली पहले साल महीने उदाहरण नमस्ते
    a an the and or of for with this that these those any all each every other new
    """.split()
)
LITTLE = frozenset(
    """
    you i we he she it they there here the a an this that these those all any each every no not my your his her our
    their its in on by to of for from at with up down into over under as be if when where who what how
    van der den von de del bin ibn
    """.split()
)


def _lists(file: str) -> list[frozenset[str]]:
    text = (Path(__file__).parent / file).read_text(encoding="utf-8")
    return [frozenset(part.split()) for part in re.split(r"^\[.*\]$", text, flags=re.M)[1:]]


# Words by how many people are called that: how it was found out is in the tool of the same name in backend/tools, and
# in ADR-0015. English words that nobody is called, that few people are, and that many are ("sunshine")
NOBODY, RARELY, LESS_COMMON, MANY, FIRST_NAMES = _lists("ordinary_words.txt")
# What people do or are ("policyholder"), and such words that are names too ("mason")
ROLE, ROLE_TOO = _lists("role_words.txt")
# Hindi in Latin letters, in the spelling of `fold`: "subah"; "suraj" (sun), which is a name first; and "roshni"
# (light), which the sun has and a person hasn't
HINDI, HINDI_TOO, HINDI_HAS = _lists("hindi_words.txt")
NO_NAME = ROLES | LITTLE | NOBODY | ROLE
# Names that are ordinary words too
ALSO_WORDS = frozenset(
    """
    amber angel april art august autumn baker banks bean berry best bill bird bishop bond brook brooks brown buck butler
    carol carpenter carter case cash chance chase cherry chip christian church cliff colt constant cook cooper crane
    crystal dawn day dean dev das destiny dollar drake drew duke earl eve faith fields finch fisher flora ford forest
    fox frank gardener gardner gene ginger glen good grace grant gray green grey guy hall harmony hazel heath heather
    hill hills holly hope house hunter iris ivy jack jade jasmine jay jewel joy judge june justice king knight lake lal
    lamb lance lane law laws lily little long love major man mark marsh marshall martin mason max may melody mercy miles
    miller misty moss nick noble norm olive pace page pal park parks pat patience pearl penny pierce pope porter post
    potter power powers press price prince ram ray read reed rich rivers rob robin rock rose ruby rush sage sandy
    sharp shepherd singer skip sky small smith snow sona star sterling stone storm strong sue summer swan tanner taylor
    temple trace trinity turner victor violet wade walker ward weaver weeks wells west white will winter wise wolf wood
    woods wright young
    """.split()
)
ALSO_WORDS |= MANY - LITTLE - ROLES
AS_A_WORD = (ALSO_WORDS | RARELY | NOBODY) - LITTLE - ROLES
# No family names, but not on the lists above either: what stands behind "price" in "price kitna hai" and "price can"
NO_FAMILY = frozenset(
    """
    aaj aap aapka aapke aapki aapko ab abhi agar aise aisa apna apne apni aur baad baat bahut bana bas batao
    bhai bhi bina bola chahiye chal chala de dega degi dekh dekho dena denge di diya do dono fir gaya gaye gayi
    ghar ha hai hain haan ho hoga hogi hona hone hota hote hoti hua hue hui hum iska iske iski isme isko itna
    itni jab jaise jao jata jati jo kab kaam kaha kahan kaise kal kar karna karne karo karta karte karti karu
    karun kaun kaunsa kaunsi kaunse ke ki kis kisi kiska kiske kitna kitne kitni kiya ko koi kuch kya kyu kyun
    lagta lagega le lekin lena liya liye maine main matlab mein mera mere meri mil mila milega milegi milta
    mujhe na nahi nahin naya ne paisa paise pata phir raha rahe rahi rakh sab sabse sahi saath se sir sirf tak
    tarah tha thi the theek thik toh uska uske uski usko usme wahi wala wale wali woh wo yaar yaha yahan yeh ye
    zyada pls plz thx btw idk can more just even per much line date due chain didn doesn don isn wasn won out
    off only also here now then than
    """.split()
)
# Little words inside a description, as in "I am a renter" and "both spouses"
AROUND = frozenset("i'm am is are was were aren't isn't don't ex non yr yrs both else".split())
# Looked for in small letters even if the model sees nobody. Not "sang" or "found", which stand where "says" does
CALLED = FIRST_NAMES - LITTLE - ROLES - ROLE - NO_FAMILY - AROUND
# not "my": a mother may write "my divine is five"
BEFORE = re.compile(r"\b(?:an?|the|this|that|these|those|each|every|any|no|another|some|other)\s+$", re.I)
A_CODE = re.compile(r"(?=.*\d)[A-Z]{1,3}(?:[.-][A-Z0-9]{1,4})+")  # "PR.PS-02", a paragraph of a standard
# "Baby" is a first name in Kerala, but not in "the baby" or "my baby"
A_BABY = re.compile(r"\b(?:an?|the|this|that|every|each|new|newborn|my|your|his|her|our|their) baby(?:['’]s)?", re.I)

# People who say what they are called, mostly in small letters, which the model often misses
A_WORD = r"[^\W\d_]+(?:['’.-][^\W\d_]+)*"
WORDS = rf"({A_WORD}(?: {A_WORD}){{0,2}})"
SAID = [
    re.compile(p, re.I)
    for p in (
        rf"\b(?:my|his|her) (?:full |first |last )?name(?: is|['’]s) {WORDS}",
        rf"\b(?:mer[aie]|[iu]s?n?k[aie]) (?:poora |pura )?naam {WORDS} (?:hai|h|tha)\b",
        rf"\bmain {WORDS} (?:bol|baat kar) rah[ai]\b",
        rf"(?:^|[,.;:!?]\s)\s*{WORDS} ke naam\b",
        rf"(?:^|[,.;:!?]\s)\s*{WORDS} k[aie] (?:pan|aadhaa?r|number|phone|mobile|account|upi|email)\b",
    )
]
NOT_A_NAME = (
    ROLES | LITTLE | set("kya kaun kis galat sahi nahi nahin bhi toh to abhi yahan wahan pe par mein me aur".split())
)
# Two words in small letters, where a name often begins
TWO_SMALL = re.compile(
    r"(?:^|[.,;:!?\n] ?|\b(?i:of|for|by|with|from|to|is|and|about|against|ask|tell|call|hi|hello|hey|dear|mrs?|ms|miss"
    r"|dr|friend|brother|sister|son|daughter|wife|husband|mother|father|mom|mum|dad|cousin|uncle|aunt|neighbou?r|colleague"
    r"|flatmate|roommate|tenant|landlord|patient|customer|client|guest|member|named?|called|naam|main|mein"
    r"|beti|beta|bete|bhai|behen|didi|im|i['’]m|am|did|does|has) )"
    r"([a-z]{3,}) ([a-z]{3,})(?![\w@/'’-])"
)
FIRST_NAME = re.compile(r"(?<![\w'’-])([A-Z][a-z]{2,}) $")
DOES = re.compile(r"(?:['’]s| (?:is|was|has|had|says|said|asks|asked|wants|told|called|signed|sent|lives|works)\b)")
SAME_SOUND = [
    pair.split(":")
    for pair in "ei:e ai:e ay:e ey:e au:o ou:o ee:i oo:u eh:ah w:v ph:f chh:ch z:j q:k x:ksh iy:y ie:e".split()
]
DOUBLE = re.compile(r"(.)\1+")
HINDI_LITTLE = frozenset("ka ki ke ko ne se me mein mai par pe hi bhi to hai hain ho hoon tha thi ek do aur ya".split())
A_NAME_WORD = re.compile(r"(?:[^\W\d_]|[\u0900-\u0963])+")
ONE_OF = re.compile(r"\b(?:an?|the|each|every|any|no|another|this|that)\s+$", re.I)
GOES_ON = re.compile(
    r"\s*(?:$|[.,;:!?)\n]|['’]s\b)|\s+(?:is|are|was|were|has|had|of|in|on|at|to|for|and|or|by|as|from|with|who|that|shall"
    r"|will|must|may|can|could|should|would|does|did)\b"
)
INITIAL = re.compile(r"\b[A-Z]\.")
TITLED = re.compile(r"\b(?:mrs?|ms|miss|mx|dr|prof|shri|shree|smt|kumari)\.?\s+$", re.I)
SPLIT = re.compile(r"[\s.,;:!?()\[\]{}\"“”/|*_#-]+")


def fold(word: str) -> str:
    """One spelling for the many ways the same Hindi word is typed: "byaaj", "byaj"; "pehli", "pahlee"."""
    word = word.lower()
    for typed, one in SAME_SOUND:
        word = word.replace(typed, one)
    return DOUBLE.sub(r"\1", word)


def windows(text: str, size: int = WINDOW, overlap: int = OVERLAP) -> list[tuple[int, str]]:
    """Pieces that overlap, so a name on an edge is whole in one of them. Cut at spaces where there are any."""
    out, at = [], 0
    while True:
        end = min(at + size, len(text))
        if end < len(text) and (space := text.rfind(" ", at + overlap + 1, end)) != -1:
            end = space
        out.append((at, text[at:end]))
        if end == len(text):
            return out
        back = text.find(" ", end - overlap, end)
        at = back + 1 if back != -1 else end - overlap


def _bare(words: str) -> list[str]:
    return [w for part in SPLIT.split(words.casefold()) if (w := re.sub(r"['’](?:s|re|ll|ve|d|m)?$", "", part))]


def no_name(word: str) -> bool:
    """Whether hardly anybody is called this."""
    return word in NO_NAME


def in_hindi(text: str, start: int, end: int) -> bool:
    """Whether at least two words close by are Hindi. In an English sentence "Khans" are people and no cough."""
    around = [*A_NAME_WORD.findall(text[max(0, start - 60) : start]), *A_NAME_WORD.findall(text[end : end + 60])]
    return sum(w in HINDI_LITTLE or is_hindi(w) for w in map(str.casefold, around)) > 1


def is_hindi(word: str) -> bool:
    """Whether this is a Hindi word in Latin letters, no English one, that hardly anybody is called."""
    return len(word) > 2 and word.isascii() and fold(word) in HINDI and not (word in NOBODY or too(word))


def has_nature(word: str) -> bool:
    """Whether this is a Hindi word for what such a thing has, and no English one: not "pan", which is also a card."""
    english = word in NOBODY or word in LESS_COMMON or word in ALSO_WORDS or word in RARELY
    return word.isascii() and fold(word) in HINDI_HAS and not english


def of_nature(word: str) -> bool:
    """Whether this is a Hindi word for a thing in nature that people are called after."""
    return word.isascii() and fold(word) in HINDI_TOO


def too(word: str) -> bool:
    """Whether this is a word, and people are called that too."""
    return word in ALSO_WORDS or word in RARELY or word in ROLE_TOO or of_nature(word)


def is_nobody(text: str) -> bool:
    """Whether this has only words that nobody is called, or that mean people in general."""
    words = _bare(text)
    return bool(words) and all(map(no_name, words))


def is_description(text: str, start: int, end: int) -> bool:
    """Whether the model took a description for a name: "senior leadership", "my neighbor", "children under 6".

    Unlike in `is_nobody`, words count that few people are called, because of what is around them: they are in small
    letters, but for the first of several, and there are several or "a" or "the" stands before the one. A word alone is
    left to the model: "young called me" may be about somebody."""
    found = text[start:end]
    if A_CODE.fullmatch(found):
        return True
    words = [re.sub(r"'s?$", "", w) for w in re.split(r"[\s\u2010-\u2015]+", found.replace("’", "'"))]
    words = [w for part in words for w in ([part] if part.casefold() in AROUND else SPLIT.split(part)) if w]

    def ordinary(w: str, first: bool) -> bool:
        low = w.casefold()
        if w.isdigit() or low in NO_NAME or low in AROUND:
            return True
        return (w.islower() or (first and w[1:].islower())) and (low in RARELY or low in LESS_COMMON)

    several = len(words) > 1
    if not words or not all(ordinary(w, several and n == 0) for n, w in enumerate(words)):
        return False
    return several or bool(BEFORE.search(text[max(0, start - 12) : start]))


def is_role(text: str, start: int, end: int) -> bool:
    """ "the Fire Warden", "a mason": a word for people behind "a" or "the". If people are called that too, only where a
    sentence goes on as it does behind a noun: "the Mason lease" may be about somebody."""
    words = [w.casefold() for w in A_NAME_WORD.findall(text[start:end])]
    if not words or not ONE_OF.search(text[max(0, start - 12) : start]):
        return False
    if not all(no_name(w) or too(w) or w in LESS_COMMON for w in words) or words[-1] not in NO_NAME | ROLE_TOO:
        return False
    return no_name(words[-1]) or bool(GOES_ON.match(text, end))


def narrowed(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """What of a finding can be a name. Of "kamal ka phool" (lotus flower) that is at most "kamal": the other words are
    nobody's name, and all are words."""
    if TITLED.search(text[max(0, start - 12) : start]) or INITIAL.search(text[start:end]):  # "Mr Seller", "A. Seller"
        return [(start, end)]
    if is_nobody(text[start:end]) or is_description(text, start, end) or is_role(text, start, end):
        return []
    words = [(m.start(), m.end(), m[0].casefold()) for m in A_NAME_WORD.finditer(text, start, end)]
    names = [(a, b) for a, b, w in words if not no_name(w)]
    if in_hindi(text, start, end):
        names = [(a, b) for a, b in names if (w := text[a:b].casefold()) not in HINDI_LITTLE and not is_hindi(w)]
    if len(names) < len(words) and all(too(text[a:b].casefold()) for a, b in names):
        return names
    return [(start, end)]


def asked_again(text: str) -> tuple[str, list[tuple[int, int]]]:
    """ "the claim of gold banda": the model often misses people whose names are typed in small letters and are English
    words. Where such a word stands before one that isn't English, this gives the text with capitals on both, and where
    they are."""
    places = []
    for m in TWO_SMALL.finditer(text):
        one, two = m[1], m[2]
        word = one in AS_A_WORD or one in CALLED or of_nature(one)
        if not word or two in AS_A_WORD or two in LESS_COMMON or two in NO_NAME or two in NO_FAMILY:
            continue
        if not (is_hindi(two) and in_hindi(text, m.start(1), m.end(2))):  # "sona girvi", gold as a security
            places.append((m.start(1), m.end(2)))
    letters = list(text)
    for a, b in places:
        for i in (a, text.index(" ", a, b) + 1):
            letters[i] = letters[i].upper()
    return "".join(letters), places


def with_first_name(text: str, start: int, end: int) -> int:
    """Where a name begins of which the model saw only the last word: "Praise Joseph is my neighbour"."""
    if m := FIRST_NAME.search(text[max(0, start - 30) : start]):
        begins = re.search(r"(?:^|[.!?:|>\n•*\"“(\[])\s*$", text[: start - len(m[0])][-9:])
        known = m[1].lower() in (AS_A_WORD - NOBODY if begins else AS_A_WORD)  # not "Yesterday Joseph called"
        if known and (not begins or DOES.match(text, end)):  # nor "Call Joseph"
            return start - len(m[0])
    return start


def introduced(text: str) -> list[tuple[int, int]]:
    """Names by the words around them: "my name is lucky bisht", "mera naam ... hai", "... ke naam se"."""
    out = []
    for m in (m for pattern in SAID for m in pattern.finditer(text)):
        end = m.start(1)
        said = list(re.finditer(r"\S+", m[1]))
        for w, then in zip(said, [*said[1:], None], strict=True):
            if w[0].casefold() in NOT_A_NAME or (m[1][0].isupper() and w[0].islower()):
                break
            if no_name(w[0].casefold()) and not w[0].istitle():  # "wrong", but "evidence makoni"
                if not then or no_name(low := then[0].casefold()) or too(low) or low in LESS_COMMON:
                    break
            end = m.start(1) + w.end()
        if end > m.start(1):
            out.append((m.start(1), end))
    return out


class NameFinder:
    def __init__(self, model: Any = None) -> None:
        if model is None:
            from gliner import GLiNER  # type: ignore[import-not-found,unused-ignore]

            model = GLiNER.from_pretrained(MODEL)
        self._model = model
        self._seen: OrderedDict[bytes, list[tuple[int, int]]] = OrderedDict()  # hashes and positions, never text

    def __call__(self, text: str) -> list[tuple[int, int]]:
        if not re.search(r"[^\W\d_]{2}", text):
            return []
        found = self._ask(text)
        again, places = asked_again(text)
        if places:
            found |= {(a, b) for a, b in self._ask(again) if any(a <= x and y <= b for x, y in places)}
        found = {(with_first_name(text, a, b) if " " not in text[a:b] else a, b) for a, b in found}
        babies = [m.span() for m in A_BABY.finditer(text)]
        return sorted({*introduced(text), *((a, b) for a, b in found if not any(x <= a and b <= y for x, y in babies))})

    def _ask(self, text: str) -> set[tuple[int, int]]:
        return {(at + a, at + b) for at, piece in windows(text) for a, b in self._in_piece(piece)}

    def _in_piece(self, piece: str) -> list[tuple[int, int]]:
        """Remembered by piece: an app's prompt always begins the same way, and an agent repeats its history."""
        key = hashlib.sha256(piece.encode("utf-8", "surrogatepass")).digest()
        if key in self._seen:
            self._seen.move_to_end(key)
            return self._seen[key]
        found = self._model.predict_entities(piece, ["person"], threshold=THRESHOLD)
        places = [(e["start"], e["end"]) for e in found]
        spans = [part for a, b in places for part in narrowed(piece, a, b)]
        self._seen[key] = spans
        if len(self._seen) > REMEMBERED:
            self._seen.popitem(last=False)
        return spans
