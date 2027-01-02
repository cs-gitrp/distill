"""Where somebody lives or works, and when they were born, in ordinary writing: English, Hinglish and Hindi.

An address has no shape. It is put together from pieces that say what they are: a flat and its number, "... Road",
"Sector 21", "behind the old post office", "... ke paas", a postcode. Pieces that stand next to each other, with only
commas and names between them, are one address. What speaks for a person ("I live at", "deliver to", "ghar", "में रहती
हूँ") and how much of an address is there decide together: a lot of it is hidden, a little is hidden and is a doubt, and
a place nobody lives at ("our branch on MG Road") is left alone. Town, state and country may be hidden with the rest.

A date is a birth date if the words around it, or the question before it, say so. A day in a year in which people now
alive were born, with nothing that says what it is, is a doubt. A year alone and an age are left.

Every pattern reads a bounded number of characters, and the pieces are joined in one walk from left to right, so the
time grows with the length of the text only.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Iterator
from dataclasses import dataclass

from distill_learning.pii_rules import SAME, Span, is_everyday_number
from distill_learning.word_lists import HINDI_LITTLE, LITTLE, NO_FAMILY, NOBODY, builds, is_hindi


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


LETTER = r"[\w\u0900-\u0963\u0970-\u097f]"
TOKEN = re.compile(rf"{LETTER}{{1,40}}(?:['’]{LETTER}{{1,3}}(?!{LETTER}))?|\n|[^\w\s]")

# A place to live with its number: "flat 302", "H.No. 12-3-45", "makaan number 7"
HOME = _words(
    """
    flat flats house apartment apartments apt appt bungalow villa kothi door qtr quarter quarters hno h d
    makaan makan ghar फ्लैट फ़्लैट मकान घर कोठी क्वार्टर क्वॉर्टर हाउस अपार्टमेंट
    """
)
ROOM = _words("room unit shop office plot suite ste cabin desk khasra kamra dukaan dukan कमरा कमरे दुकान प्लॉट ऑफिस")
# "block C", "gali number 4", "14th cross"
PART = _words(
    """
    sector sec phase ward block tower wing gate lane gali galli cross main stage pocket zone building bldg
    सेक्टर फेज फेज़ वार्ड ब्लॉक टावर विंग गली लेन पॉकेट क्रॉस बिल्डिंग
    """
)
NUMBER = _words("no nos number num nambar numbar nr नंबर नम्बर नं संख्या न")
BUILDING = _words(
    """
    apartment apartments residency residence residences heights tower towers enclave society chs chsl complex villa
    villas bhavan bhawan niwas nivas sadan kunj mansion manor chambers arcade plaza homes habitat hostel building
    bldg court wing chawl haveli cottage palms greens
    अपार्टमेंट अपार्टमेंट्स रेजीडेंसी रेसीडेंसी रेजिडेंसी सोसाइटी सोसायटी टावर टावर्स निवास भवन सदन कुंज बिल्डिंग एन्क्लेव
    एनक्लेव हाइट्स कॉम्प्लेक्स हॉस्टल विला चॉल हवेली
    """
)
STREET = _words(
    """
    road rd street st lane ln marg avenue ave cross main salai path gali galli drive close crescent boulevard blvd
    terrace row highway bypass sarani रोड मार्ग गली स्ट्रीट लेन पथ सड़क
    """
)
AREA = _words(
    """
    nagar colony vihar puram pura layout sector extension extn mohalla muhalla peth bagh chowk ganj bazaar bazar tola
    basti village gaon estate township puri wadi palayam circle garden gardens park gram tehsil taluka
    नगर कॉलोनी कालोनी विहार पुरम पुरा मोहल्ला मुहल्ला मोहल्ले बाग चौक गंज बाज़ार बाजार टोला बस्ती गाँव गांव पेठ लेआउट पार्क ग्राम
    """
)
FLOOR = _words("floor flr manzil manjil मंज़िल मंजिल फ्लोर माला")
WHICH_FLOOR = re.compile(
    r"\d{1,2}(?:st|nd|rd|th|वीं|वी|री|ली)?|ground|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|top"
    r"|upper|lower|pehli|pahli|dusri|doosri|teesri|tisri|chauthi|paanchvi|पहली|दूसरी|तीसरी|चौथी|पांचवीं|पाँचवीं|छठी|सातवीं|ग्राउंड|ऊपरी",
    re.I,
)
# What stands before such a word and is no name: "the main road", "your street"
NO_NAME_OF_A_PLACE = _words(
    """
    same next other this that which every each main service inner outer side busy long whole wrong right left cross one
    way whose some another housing residential commercial gated our your my his her their new old big small local public
    private nearby nearest high low apna apni apne mera mere meri hamara hamare hamari aapka aapke aapki us is wo woh
    मेरा मेरे मेरी हमारा हमारे हमारी आपका आपके आपकी उस इस वह यह अपना अपने अपनी मुख्य पूरे पूरी सारे
    """
)
STOP = (
    LITTLE
    | HINDI_LITTLE
    | NO_FAMILY
    | _words(
        """
    am was were been being do does did have has had will would shall should could may might must but so because
    live lives lived living stay stays stayed staying reside resides residing located address moved shifted deliver send
    ship come reach visit take walk drive go turn cross call please kindly thanks thank regards sir madam hello hi hey
    near opposite opp behind beside above below between across along around off next about after before during until
    till since then than also only just very much many number no name phone mobile email pan
    rehta rehti rehte rahta rahti rahte rehna paas pass peeche piche saamne samne bagal upar neeche bhejo bhejna
    bhej dijiye karna karo batao chahiye hoon hu hun tha thi the hai hain naam pata
    में से को का की के पर और या है हैं हूँ हूं था थी थे ने भी तो ही यह वह ये वे जो कि मैं हम आप मेरा मेरी मेरे हमारा हमारी
    हमारे आपका आपकी आपके उनका उनकी उनके पास पीछे सामने बगल ऊपर नीचे रहता रहती रहते पता नाम फोन फ़ोन नंबर भेज भेजें
    भेजिए दीजिए करें कृपया लिए लिखें कहाँ क्या कैसे कौन जी नहीं साथ बाद पहले तक
    """
    )
)
BY = re.compile(  # a landmark, with the words that lead to it
    r"(?<![^\W_])(?:near(?:by)?|opp(?:osite)?\b\.?|behind|beside|besides|next to|in front of|adjacent to|adjoining"
    r"|across from|diagonally opposite|just off|close to|above|below|off)(?![^\W_])",
    re.I,
)
NO_LANDMARK = _words(
    "me you us him her them it future end beginning start each other another schedule scenes that this which what all "
    "limit average table section mentioned point mark zero normal"
)
BY_IN_HINDI = re.compile(
    r"(?<![^\W_])(?:(?:ke|k)\s(?:bilkul |theek |thik )?(?:paas|pas|peeche|piche|pichhe|saamne|samne|saamney|bagal|upar"
    r"|oopar|neeche|niche|nazdeek|nazdik|kareeb|karib|baju)"
    r"|(?:के|की)\s(?:बिल्कुल |ठीक )?(?:पास|पीछे|सामने|बगल|ऊपर|नीचे|नज़दीक|नजदीक|करीब|क़रीब|बाजू))(?![\w\u0900-\u0963])",
    re.I,
)
# Who has something in Hindi: "aap ke paas", "bank ke paas paise"
HAS_IT = _words("aap tum hum un in us is kis jis ap sab logon आप तुम हम उन इन उस इस किस जिस सब लोगों")

SAYS_HOME = re.compile(
    r"(?<![^\W_])(?:(?:i|we|he|she|they|who|and|also|now|currently|still|family|parents)(?:['’](?:m|re|s))?\s"
    r"(?:\w{1,12}\s){0,2}?(?:live[sd]?|living|stay(?:s|ed|ing)?|reside[sd]?|residing)"
    r"|(?:living|staying|residing|resident|lives|resides|r/o)\s(?:at|in|on|of|near|behind|with)|r/o"
    r"|(?:home|house|flat|residential|residence|permanent|present|current|correspondence|postal|mailing|delivery"
    r"|shipping|billing|communication|my|his|her|our|new|full|complete|old|parents['’]?|customer|patient|tenant|employee"
    r"|nominee)\s(?:\w{1,12}\s)?address(?:es)?"
    r"|address\s?(?:is|:|-|=|hai)|address\b"
    r"|(?:my|his|her|our|their)\s(?:\w{1,12}\s)?(?:house|home|flat|place|apartment|room|office|building)"
    r"|(?:deliver(?:y|ed)?|ship(?:ped)?|courier(?:ed)?|send|sent|parcel|dispatch(?:ed)?|post(?:ed)?)\s(?:\S{1,15}\s){0,4}?(?:to|at)"
    r"|(?:moved|moving|shifted|shifting|relocated|come|came|pick\s?up|drop|drop(?:ped)?\soff|picked\sup)\s(?:\w{1,12}\s){0,2}?(?:to|at|from|near)"
    r"|(?:mer[aie]|hamar[aie]|apn[aie]|unk[aie]|uns?k[aie]|usk[aie]|aapk[aie]|naya|purana|naye)\s(?:\w{1,12}\s)?(?:ghar|makaan|makan|flat|pata|address|office|room|kamra)"
    r"|ghar|pata(?=\s?[:\-]|\s(?:hai|likh|ye|yeh|note|h)\b)|rah?[ea]?h?t[aei]|reht[aei]|rah?t[aei]|niwasi|nivasi)(?![^\W_])"
    r"|(?:पता|निवासी|निवास|घर|मकान|रहता|रहती|रहते|रहने|रह रहे|रह रही|रह रहा|पते)(?![\u0900-\u0963])",
    re.I,
)
SAYS_PUBLIC = re.compile(
    r"(?<![^\W_])(?:branch|branches|store|stores|showroom|hospital|hotel|clinic|school|college|university|museum|restaurant"
    r"|cafe|venue|event|seminar|workshop|conference|pvt|ltd|limited|llp|inc|gmbh|corporation|ministry|department|kendra"
    r"|headquarters|headquartered|registered office|corporate office|head office|regional office|outlet|warehouse"
    r"|customer care|service cent(?:re|er)|station|airport|metro|court|embassy|consulate|temple|library|stadium|theatre"
    r"|shakha|karyalay|aspatal|dukaan|mandir)(?![^\W_])"
    r"|(?:शाखा|कार्यालय|अस्पताल|होटल|स्कूल|कॉलेज|विश्वविद्यालय|दुकान|स्टेशन|मंत्रालय|विभाग|केंद्र|लिमिटेड|मंदिर|शोरूम|क्लिनिक)(?![\u0900-\u0963])",
    re.I,
)
POSTCODE = re.compile(
    r"(?<![\w.,/\-₹$€£#])(?<!\d )[1-9]\d{2}[ \-]?\d{3}(?![\w/%]|[.,\-]\d| \d)"
    r"|(?<!\w)(?:[A-PR-UWYZ][A-HK-Y]?\d[A-Z\d]? ?\d[ABD-HJLNP-UW-Z]{2})(?!\w)"  # the UK
    r"|(?<=[A-Z]{2} )\d{5}(?:-\d{4})?(?![\w\-])"  # the USA: "IL 62704"
)
PIN = re.compile(
    r"(?<![^\W_])(?:pin\s?(?:code)?|zip\s?(?:code)?|postcode|postal code|पिन\s?(?:कोड)?|पिनकोड)\W{0,4}(?:is |hai |है )?$",
    re.I,
)
NO_HOUSE = re.compile(
    r"\s?(?:%|percent|off\b|rs\b|rupees|rupaye|discount|cashback|feet|ft\b|sq|degrees?|hours|days|pm\b|am\b)", re.I
)
GAP, CHAIN = 5, 60  # words between two pieces of one address, and pieces in it


@dataclass(frozen=True, slots=True)
class Piece:
    first: int  # tokens, the last one not included
    last: int
    points: int
    kind: str


@dataclass(frozen=True, slots=True)
class Place:
    start: int
    end: int
    sure: bool


class _Text:
    def __init__(self, text: str) -> None:
        self.text = text
        found = list(TOKEN.finditer(text))
        self.spans = [m.span() for m in found]
        self.words = [m[0] for m in found]
        self.lows = [w.lower() for w in self.words]
        self.starts = [a for a, _ in self.spans]

    def __len__(self) -> int:
        return len(self.words)

    def at(self, place: int) -> int:
        """The token that begins at this place or after it."""
        return bisect.bisect_left(self.starts, place)

    def is_word(self, n: int) -> bool:
        return 0 <= n < len(self.words) and (self.words[n][0].isalnum() or "\u0900" <= self.words[n][0] <= "\u097f")

    def touches(self, n: int) -> bool:
        """Whether only a space, or nothing, stands between this token and the one before."""
        return self.spans[n][0] - self.spans[n - 1][1] <= 1

    def is_name_like(self, n: int) -> bool:
        """A word a place can be called: with a capital or a digit, or one no dictionary has."""
        if not self.is_word(n) or self.lows[n] in STOP:
            return False
        w, low = self.words[n], self.lows[n]
        if w[0].isupper() or any(c.isdigit() for c in w):
            return True
        return not (low in NOBODY or is_hindi(low) or builds(low))


def _numbered(t: _Text, n: int) -> int | None:
    """Behind "flat", "house no." or "sector": where its number ends, if it has one."""
    at = n
    for _ in range(4):
        if at < len(t) and (t.lows[at] in NUMBER or t.words[at] in ".:#-"):
            at += 1
    return _number(t, at)


def _number(t: _Text, at: int) -> int | None:
    """ "302", "B-204", "12-3-45/A", "4 B", "C": where it ends."""
    if at >= len(t) or not t.is_word(at):
        return None
    w = t.words[at]
    if not (re.fullmatch(r"[^\W\d_]{0,3}\d{1,5}[^\W\d_]{0,2}|[A-Z]{1,2}|[a-z](?=$)|[०-९]{1,5}", w)):
        return None
    end, digits = at + 1, any(c.isdigit() for c in w)
    for _ in range(4):
        dash = end < len(t) and t.words[end] in "/-" and t.spans[end][0] == t.spans[end - 1][1]
        if dash and t.is_word(end + 1) and len(t.words[end + 1]) <= 5 and t.touches(end + 1):
            digits |= any(c.isdigit() for c in t.words[end + 1])
            end += 2
        else:
            break
    if digits or w.isupper():
        if digits and end < len(t) and re.fullmatch(r"[A-Z]", t.words[end]) and t.touches(end):
            end += 1  # "4 B"
        return end
    return None


def _pieces(t: _Text) -> Iterator[Piece]:
    text = t.text
    for n, low in enumerate(t.lows):
        if not t.is_word(n):
            if low == "#" and (end := _number(t, n + 1)) and t.spans[n + 1][0] == t.spans[n][1]:
                yield Piece(n, end, 1, "number")
            continue
        if low in HOME or low in ROOM or low in PART:
            spelled = low in ("h", "d") and not re.match(r"\.?\s?no\b", text[t.spans[n][1] : t.spans[n][1] + 5], re.I)
            end = None if spelled else _numbered(t, n + 1)
            if end and not NO_HOUSE.match(text, t.spans[end - 1][1]):
                points = 3 if low in HOME else 1
                yield Piece(n, end, points, "home" if low in HOME else "room" if low in ROOM else "part")
        if low in FLOOR and n and WHICH_FLOOR.fullmatch(t.words[n - 1]):
            yield Piece(n - 1, n + 1, 1, "floor")
        if low in PART and n and re.fullmatch(r"\d{1,3}(?:st|nd|rd|th)", t.lows[n - 1]):
            yield Piece(n - 1, n + 1, 1, "part")
        if low in BUILDING or low in STREET or low in AREA:
            first = _name_before(t, n)
            if first < n:
                called = any(t.is_name_like(i) for i in range(first, n))
                kind = "street" if low in STREET else "building" if low in BUILDING else "area"
                yield Piece(first, n + 1, 2 if called else 1, kind)
    for m in BY.finditer(text):
        n = end = t.at(m.end())
        while end < len(t) and end - n < 7 and (t.is_word(end) or t.words[end] in "'’.") and t.touches(end):
            if t.lows[end] in STOP and t.lows[end] not in ("the", "of", "old", "new", "no", "number"):
                break
            end += 1
        while end > n and not t.is_word(end - 1):
            end -= 1
        if end > n and t.lows[n] not in NO_LANDMARK and t.lows[end - 1] not in ("the", "of"):
            yield Piece(t.at(m.start()), end, 1, "landmark")
    for m in BY_IN_HINDI.finditer(text):
        n = first = t.at(m.start())
        while first and n - first < 4 and t.is_word(first - 1) and t.lows[first - 1] not in STOP and t.touches(first):
            first -= 1
        if first < n and t.lows[n - 1] not in HAS_IT:
            yield Piece(first, t.at(m.end()), 1, "landmark")
    for m in POSTCODE.finditer(text):
        if is_everyday_number(text, *m.span()):
            continue
        before = text[max(0, m.start() - 24) : m.start()]
        said = PIN.search(before)
        beside = re.search(rf"{LETTER}{{3,}}\s?[,\-–]?\s?$", before)
        if said or beside or not m[0][0].isdigit():
            yield Piece(t.at(m.start()), t.at(m.end()), 2 if said or not m[0].isdigit() else 1, "postcode")


def _name_before(t: _Text, n: int) -> int:
    """Where the name of "... Road" begins: up to three words that can be one."""
    first = n
    while first and n - first < 4:
        w = first - 1
        if t.words[w] == "." and w and len(t.words[w - 1]) <= 3 and t.touches(first) and t.words[w - 1][0].isupper():
            first -= 2  # "M.G. Road", "Dr. Ambedkar Marg"
            continue
        if not t.is_word(w) or not t.touches(first) or t.lows[w] in STOP:
            break
        if t.words[n][0].isupper() and not (t.words[w][0].isupper() or t.words[w][0].isdigit()):
            break
        first = w
    while first < n and t.lows[first] in NO_NAME_OF_A_PLACE:
        first += 1
    return max(first, 0)


def _joined(t: _Text) -> Iterator[list[Piece]]:
    """Pieces with only commas and names between them belong together."""
    pieces = sorted(_pieces(t), key=lambda p: (p.first, -p.last))
    chain = list[Piece]()
    end = 0
    for p in pieces:
        if chain and (p.first <= end or _goes_on(t, end, p.first)) and len(chain) < CHAIN:
            chain.append(p)
        else:
            if chain:
                yield chain
            chain = [p]
            end = 0
        end = max(end, p.last)
    if chain:
        yield chain


def _goes_on(t: _Text, end: int, start: int) -> bool:
    words = 0
    for n in range(end, start):
        if t.is_word(n):
            words += 1
            if words > GAP or (t.lows[n] in STOP and t.lows[n] not in ("the", "no", "number")):
                return False
        elif t.words[n] not in ",-/().:\n–;|" or (t.words[n] == "." and not _short(t, n)):
            return False
    return True


def _short(t: _Text, n: int) -> bool:
    """A point that ends no sentence: "Rd.", "Opp."."""
    return n > 0 and len(t.words[n - 1]) <= 4 and not t.words[n - 1].isdigit()


def _widened(t: _Text, first: int, last: int) -> tuple[int, int]:
    """With the parts beside it that only have a name: "302, Sunrise, [Baner Road], Baner, Pune"."""
    for _ in range(4):
        n = last
        if n >= len(t) or t.words[n] not in ",-–\n(":
            break
        n += 1
        if n < len(t) and t.words[n] == "\n":
            n += 1
        begin = n
        while n < len(t) and n - begin < 4 and t.is_name_like(n):
            n += 1
        if n == begin or (n < len(t) and t.is_word(n)) or (n < len(t) and t.words[n] in ":=@"):
            break
        last = n
    for _ in range(3):
        n = first - 1
        if n < 0 or (t.words[n] not in ",-–\n" and not (t.is_name_like(n) and any(c.isdigit() for c in t.words[n]))):
            break
        if not t.is_word(n):
            n -= 1
        begin = n
        while n >= 0 and begin - n < 4 and (t.is_name_like(n) or t.words[n] in "/-#"):
            n -= 1
        if n == begin or (n >= 0 and t.words[n] not in ",\n:-–(.;") or not t.is_word(begin):
            break
        first = n + 1
    return first, last


def addresses(text: str, asked: str = "") -> list[Place]:
    """`asked` is what the other side said right before: an answer to "your address?" is one."""
    plain = text.translate(SAME)
    t = _Text(plain)
    out = []
    asked_for = bool(SAYS_HOME.search(asked[-200:]))
    for chain in _joined(t):
        start, end = t.spans[chain[0].first][0], t.spans[max(p.last for p in chain) - 1][1]
        before = re.split(r"[.!?।]\s|\n\n", plain[max(0, start - 90) : start])[-1]
        after = re.split(r"[.!?।]\s|\n", plain[end : end + 60])[0]
        home = bool(SAYS_HOME.search(before) or SAYS_HOME.search(after)) or asked_for
        public = bool(SAYS_PUBLIC.search(before[-60:]) or SAYS_PUBLIC.search(after[:30]))
        kinds = {p.kind: p.points for p in sorted(chain, key=lambda p: p.points)}
        points = sum(kinds.values())
        if kinds.keys() <= {"landmark", "floor", "room"} and not home:
            continue
        points += 3 * home - 2 * public
        if points < 2:
            continue
        first, last = _widened(t, chain[0].first, max(p.last for p in chain))
        out.append(Place(t.spans[first][0], t.spans[last - 1][1], points >= 4))
    return out


def spans_of(places: list[Place]) -> list[Span]:
    return [Span(p.start, p.end, "ADDRESS") for p in places]
