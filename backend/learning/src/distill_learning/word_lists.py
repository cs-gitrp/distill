"""Which words are ordinary ones, and which of them people are called: the lists the scrubber decides with.

How the files were made is told in the tools of the same names in `backend/tools`, and why in ADR-0015.
"""

from __future__ import annotations

import re
from pathlib import Path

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
# What people do or are ("policyholder"), such words that are names too ("mason"), and names that only look made from
# another word ("hicks" from "hick", "weaver" from "weave")
ROLE, ROLE_TOO, LOOKS_MADE = _lists("role_words.txt")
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
SAME_SOUND = [
    pair.split(":")
    for pair in "ei:e ai:e ay:e ey:e au:o ou:o ee:i oo:u eh:ah w:v ph:f chh:ch z:j q:k x:ksh iy:y ie:e".split()
]
DOUBLE = re.compile(r"(.)\1+")
HINDI_LITTLE = frozenset("ka ki ke ko ne se me mein mai par pe hi bhi to hai hain ho hoon tha thi ek do aur ya".split())
A_NAME_WORD = re.compile(r"(?:[^\W\d_]|[\u0900-\u0963])+")


def fold(word: str) -> str:
    """One spelling for the many ways the same Hindi word is typed: "byaaj", "byaj"; "pehli", "pahlee"."""
    word = word.lower()
    for typed, one in SAME_SOUND:
        word = word.replace(typed, one)
    return DOUBLE.sub(r"\1", word)


def no_name(word: str) -> bool:
    """Whether hardly anybody is called this: "provider", "lenders", "preparer"."""
    if word in NO_NAME or word in LOOKS_MADE or too(word):
        return word in NO_NAME
    return (one := word.removesuffix("s")) in ROLE or (one.endswith("er") and one[:-1] in NOBODY)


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
