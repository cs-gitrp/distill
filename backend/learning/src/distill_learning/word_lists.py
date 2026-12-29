"""Which words are ordinary ones, and which of them people are called: the lists the scrubber decides with.

How the files were made is told in the tools of the same names in `backend/tools`, and why in ADR-0015.
"""

from __future__ import annotations

import re
from pathlib import Path

from distill_learning.spelling import fold, made_from

# The model calls every word for a person a name: "you", "user", "staff". Replacing those garbles an app's instructions
# and hides nobody, so a finding made only of these is dropped. What a source of names has too is taken out below.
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
# in ADR-0015. English words that nobody is called, hardly anybody, few people, and many. What any source has as a name
# is never left alone for being a word, a role or Hindi, but only if the words around it say that it's nobody
NOBODY, HARDLY, RARELY, LESS_COMMON, MANY, FIRST_NAMES = _lists("ordinary_words.txt")
RARELY |= HARDLY
# What people do or are ("policyholder"), such words that hardly anybody is called ("huntsman") and that are names too
# ("mason"), those that are a first name more than a word ("donna"), and names that only look made from another word
# ("hicks" from "hick")
ROLE, ROLE_HARDLY, ROLE_TOO, ROLE_NAMES, LOOKS_MADE = _lists("role_words.txt")
ROLE |= {word + "s" for word in ROLE | ROLE_HARDLY} - LOOKS_MADE - ROLE_HARDLY - RARELY - MANY
ROLE_TOO |= ROLE_HARDLY
# Of the words for people above, those that somebody is called: "parent", "doctor", "man"
ALSO_ROLES = ROLES & (ROLE_TOO | {"man"})
ROLES -= ALSO_ROLES
ROLE_TOO |= ALSO_ROLES
# Hindi in Latin letters, in the spelling of `fold`: "byaj"; "subah", which hardly anybody is called; "suraj" (sun),
# which is a name first; and "roshni" (light), which the sun has and a person hasn't. That a word is Hindi only shows
# that the sentence is. Then the words that sentences are built with, "maine", adverbs, those of both that somebody is
# called, and names that only sound like one: "kinsey" is not "kinse"
HINDI, HINDI_HARDLY, HINDI_TOO, HINDI_HAS, *_LITTLE = _lists("hindi_words.txt")
HINDI_BUILDS, HINDI_ADVERBS, HINDI_CALLED, SOUNDS_HINDI = _LITTLE
IN_HINDI = HINDI | HINDI_HARDLY
# Names that are more a name than a word in such a sentence, from India in the spelling of `fold`, from elsewhere as
# they are written: "suman", but not "umar", which is also "age"
NAMES_BY_SOUND, NAMES_AS_WRITTEN = _lists("mostly_names.txt")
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
ALSO_WORDS |= MANY - LITTLE - ROLES - ALSO_ROLES
# Nobody is called one of these: "provider", and "preparer" or "mitigator", which are on no list
MADE = made_from(NOBODY) - LOOKS_MADE - ROLE_HARDLY - ALSO_WORDS - RARELY
NO_NAME = ROLES | LITTLE | NOBODY | ROLE | MADE
AS_A_WORD = (ALSO_WORDS | RARELY | NOBODY) - LITTLE - ROLES - ALSO_ROLES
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
# What people do or are, whether or not somebody is also called that; and the words that mean nobody and no role
PEOPLE = ROLES | ROLE | ALSO_ROLES
ROLE_OR_NOBODY = NO_NAME | ROLE_TOO
NO_ROLE = NOBODY - PEOPLE
# Little words inside a description, as in "I am a renter" and "both spouses"
AROUND = frozenset("i'm am is are was were aren't isn't don't ex non yr yrs both else co".split())
NUMBERS = frozenset("one two three four five six seven eight nine ten eleven twelve zero".split())
# Looked for in small letters even if the model sees nobody. Not "sang" or "found", which stand where "says" does
CALLED = (FIRST_NAMES | ROLE_NAMES) - LITTLE - PEOPLE - NO_FAMILY - AROUND - NUMBERS
HINDI_LITTLE = frozenset("ka ki ke ko ne se me mein mai par pe hi bhi to hai hain ho hoon tha thi ek do aur ya".split())
ONLY_HINDI = frozenset("ka ki ke ko ne".split())
CASE = ONLY_HINDI | {"se"}  # they stand behind whoever does something, has it or gets it
ENGLISH_LITTLE = frozenset("me main par to ho do ya hi pe".split())
PREFIXED = re.compile(r"(?:non|anti|multi|semi|bio)([a-z]{4,})|(?:co|pre|post|inter|sub|un|mis)([a-z]{5,})")
A_NAME_WORD = re.compile(r"(?:[^\W\d_]|[\u0900-\u0963])+")


def in_hindi(text: str, start: int, end: int) -> bool:
    """Whether the words close by are Hindi: one that is nothing else, "ka", or two of which one is no English word. In
    "to me the Khans" they are people and no cough."""
    around = [*A_NAME_WORD.findall(text[max(0, start - 60) : start]), *A_NAME_WORD.findall(text[end : end + 60])]
    lows = [*map(str.casefold, around)]
    clear = any(w in ONLY_HINDI or (len(w) > 2 and builds(w) and not is_english(w)) for w in lows)
    hindi = [w for w in lows if w in HINDI_LITTLE or is_hindi(w, IN_HINDI)]
    return clear or (len(hindi) > 1 and any(w not in ENGLISH_LITTLE for w in hindi))


def is_english(word: str) -> bool:
    return word in NOBODY or word in LESS_COMMON or word in ALSO_WORDS or word in RARELY or word in LITTLE


def is_prefixed(word: str) -> bool:
    """Whether this is a common word with something before it: "noncustodial", "unregistered"."""
    m = PREFIXED.fullmatch(word)
    return m is not None and (is_english(m[1]) if m[1] else m[2] in NOBODY or m[2] in ROLE)


def builds(word: str) -> bool:
    """Whether Hindi sentences are built with this word: "maine", "kya", "sab"."""
    return word.isascii() and word not in SOUNDS_HINDI and fold(word) in HINDI_BUILDS


def is_little_hindi(word: str, then: str) -> bool:
    """Whether this is such a word or an adverb that nobody is called, and not somebody as in "zyada ko bolo"."""
    if word in HINDI_LITTLE:
        return True
    if not word.isascii() or word in SOUNDS_HINDI or (one := fold(word)) in HINDI_CALLED:
        return False
    return one in HINDI_BUILDS or (one in HINDI_ADVERBS and then not in CASE)


def is_hindi(word: str, among: frozenset[str] = HINDI) -> bool:
    """Whether this is a Hindi word in Latin letters, no English one, that nobody is called."""
    return len(word) > 2 and word.isascii() and fold(word) in among and not (word in NOBODY or too(word))


def is_mostly_name(word: str) -> bool:
    """Whether a word in small letters in a Hindi sentence is more likely somebody than the word."""
    if builds(word) or word in HINDI_LITTLE or word in NO_FAMILY:
        return False
    if (is_english(word) or word in PEOPLE) and word not in CALLED:
        return False
    return word in NAMES_AS_WRITTEN or (word.isascii() and fold(word) in NAMES_BY_SOUND)


def has_nature(word: str) -> bool:
    """Whether this is a Hindi word for what such a thing has, and no English one: not "pan", which is also a card."""
    return word.isascii() and fold(word) in HINDI_HAS and not is_english(word)


def of_nature(word: str) -> bool:
    """Whether this is a Hindi word for a thing in nature that people are called after."""
    return word.isascii() and fold(word) in HINDI_TOO


def too(word: str) -> bool:
    """Whether this is a word, and people are called that too."""
    return word in ALSO_WORDS or word in RARELY or word in ROLE_TOO or of_nature(word)
