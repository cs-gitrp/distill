"""A second blind set for the names that are also words: 400 conversations with such a person, 300 without one.

Whoever wrote this set had not read the scrubber, the sentences of the first set or any result. They only knew the
task: hide people's names, also when the name is an ordinary word and is typed in small letters. It is scored once.
Whoever works on the scrubber should not read it before that, and should not tune anything on it afterwards.

"people": one person has a first name that is also an English word, or a Hindi word in Latin letters. The person is
introduced once and is then mentioned two to five times by the first name only, mostly in small letters. In about half
of the conversations the same word is also used as the word it is. "phrases": nobody has such a name and there is
nothing personal in them. Half of them use the same words as words, half are questions about documents.

Everything is made up. The names are common in the countries given, put together at random.
"""

import random
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from distill_evals.word_names import Talk

Span = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class Scene:
    """One kind of conversation. Turns alternate user / assistant.

    ``{p}`` is the introduction (with or without the family name), ``{full}`` one that needs the family name, ``{n}`` a
    later mention, ``<he|she>`` a choice by the person's gender.
    """

    key: str
    writer: str  # "self": the writer is the person, "other": somebody else writes about them
    lang: str  # "en" or "hi"
    starts: tuple[tuple[str, ...], ...]
    turns: tuple[tuple[str, str], ...]


# first name: gender (m, f, b for both) and where people are called that
NAMES: dict[str, tuple[str, str]] = {
    "precious": ("f", "ng zw za"),
    "victory": ("b", "ng"),
    "favour": ("b", "ng"),
    "goodness": ("f", "ng za"),
    "mercy": ("f", "ke gh"),
    "glory": ("f", "ng"),
    "delight": ("b", "gh"),
    "marvellous": ("b", "ng zw"),
    "progress": ("m", "zw"),
    "innocent": ("m", "zw ng"),
    "memory": ("f", "zw"),
    "knowledge": ("m", "zw"),
    "clever": ("m", "zw"),
    "talent": ("b", "zw"),
    "privilege": ("b", "zw"),
    "fortune": ("b", "zw za"),
    "liberty": ("b", "zw us"),
    "prosper": ("m", "gh zw"),
    "courage": ("m", "gh"),
    "wonder": ("b", "gh zw"),
    "divine": ("b", "gh"),
    "charity": ("f", "ke gh"),
    "purity": ("f", "ke"),
    "destiny": ("f", "ng us"),
    "treasure": ("f", "ng"),
    "blossom": ("f", "ng"),
    "testimony": ("b", "ng"),
    "brilliant": ("m", "zw"),
    "perfect": ("b", "ng zw"),
    "evidence": ("m", "zw"),
    "admire": ("m", "zw"),
    "obvious": ("m", "zw"),
    "decent": ("m", "zw"),
    "rejoice": ("f", "gh ng za"),
    "heather": ("f", "uk us"),
    "ivy": ("f", "gh uk cn"),
    "holly": ("f", "uk us"),
    "iris": ("f", "uk us ph"),
    "violet": ("f", "uk ke cb"),
    "olive": ("f", "ke uk cb"),
    "basil": ("m", "cb uk"),
    "poppy": ("f", "uk"),
    "hazel": ("f", "cb uk ph"),
    "willow": ("f", "uk us"),
    "crystal": ("f", "us ph cn"),
    "penny": ("f", "uk us cn"),
    "robin": ("b", "uk us in"),
    "drew": ("m", "us uk"),
    "chuck": ("m", "us"),
    "art": ("m", "us"),
    "nick": ("m", "uk us"),
    "rob": ("m", "uk us"),
    "pat": ("b", "uk us"),
    "sue": ("f", "uk us"),
    "skip": ("m", "us"),
    "buddy": ("m", "us ph"),
    "wade": ("m", "us uk cb"),
    "lance": ("m", "us ph"),
    "miles": ("m", "us uk"),
    "earl": ("m", "cb us"),
    "dean": ("m", "uk us"),
    "guy": ("m", "uk us"),
    "jack": ("m", "uk us cn"),
    "ray": ("m", "us ph"),
    "sandy": ("b", "uk us in"),
    "ginger": ("f", "us ph"),
    "sherry": ("f", "us ph"),
    "rusty": ("m", "us"),
    "dusty": ("m", "us"),
    "winter": ("f", "us cn"),
    "storm": ("b", "us uk"),
    "river": ("b", "us uk"),
    "mason": ("m", "us uk"),
    "major": ("m", "us"),
    "serenity": ("f", "us"),
    "harmony": ("f", "us ph"),
    "clay": ("m", "us"),
    "cash": ("m", "us"),
    "herb": ("m", "us"),
    "max": ("m", "uk us"),
    "christian": ("m", "ng ph"),
    "victor": ("m", "ng in us cn"),
    "cherry": ("f", "ph cn"),
    "apple": ("f", "ph cn"),
    "jewel": ("f", "ph us"),
    "jasmine": ("f", "uk ph cn"),
    "sunshine": ("f", "ph"),
    "heart": ("f", "ph"),
    "love": ("b", "ng ph"),
    "echo": ("f", "cn"),
    "rainbow": ("f", "cn"),
    "snow": ("f", "cn"),
    "lily": ("f", "cn uk"),
    "jade": ("f", "uk cb cn"),
    "pinky": ("f", "in ph za"),
    "dimple": ("f", "in"),
    "twinkle": ("f", "in"),
    "asha": ("f", "in"),
    "khushi": ("f", "in"),
    "roshni": ("f", "in"),
    "kiran": ("b", "in"),
    "badal": ("m", "in"),
    "sona": ("f", "in"),
    "kamal": ("m", "in"),
    "sapna": ("f", "in"),
    "muskan": ("f", "in"),
    "khushboo": ("f", "in"),
    "himmat": ("m", "in"),
    "prem": ("m", "in"),
    "vishwas": ("m", "in"),
    "shanti": ("f", "in"),
    "pooja": ("f", "in"),
    "kavita": ("f", "in"),
    "suraj": ("m", "in"),
    "payal": ("f", "in"),
    "kajal": ("f", "in"),
    "aarti": ("f", "in"),
}

FAMILY: dict[str, tuple[str, ...]] = {
    "ng": (
        "Okafor",
        "Adeyemi",
        "Nwosu",
        "Eze",
        "Balogun",
        "Ogunleye",
        "Chukwu",
        "Okonkwo",
        "Abiodun",
        "Olawale",
        "Udeh",
        "Ibekwe",
        "Onyekachi",
        "Adebayo",
        "Uzoma",
        "Akpan",
    ),
    "gh": (
        "Mensah",
        "Owusu",
        "Boateng",
        "Asante",
        "Agyeman",
        "Osei",
        "Amoah",
        "Tetteh",
        "Quaye",
        "Ansah",
        "Dogbe",
        "Amponsah",
    ),
    "zw": (
        "Moyo",
        "Ncube",
        "Chikafu",
        "Mutasa",
        "Sibanda",
        "Chiweshe",
        "Marufu",
        "Nyathi",
        "Mapfumo",
        "Makoni",
        "Zvobgo",
        "Chirwa",
    ),
    "ke": (
        "Wanjiru",
        "Otieno",
        "Kamau",
        "Achieng",
        "Mutua",
        "Njoroge",
        "Kiprop",
        "Wambui",
        "Omondi",
        "Chebet",
        "Barasa",
        "Nyambura",
    ),
    "za": ("Dlamini", "Nkosi", "Mokoena", "Khumalo", "Mthembu", "Mahlangu", "Zwane", "Motaung"),
    "in": (
        "Sharma",
        "Verma",
        "Gupta",
        "Yadav",
        "Iyer",
        "Reddy",
        "Kulkarni",
        "Chauhan",
        "Mishra",
        "Rathore",
        "Bhatt",
        "Joshi",
        "Fernandes",
        "Thakur",
        "Saxena",
        "Nair",
        "Tiwari",
        "Bansal",
    ),
    "ph": (
        "Santos",
        "Reyes",
        "Bautista",
        "Villanueva",
        "Ramos",
        "Mendoza",
        "Castillo",
        "Aquino",
        "Salazar",
        "Pangilinan",
        "Manalo",
        "Dizon",
        "Macaraeg",
        "Soriano",
    ),
    "us": (
        "Whitaker",
        "Johnson",
        "Hernandez",
        "Kowalski",
        "Thompson",
        "Nguyen",
        "McAllister",
        "Rodriguez",
        "Schneider",
        "Jefferson",
        "Sullivan",
        "Petersen",
        "Delgado",
        "Novak",
    ),
    "uk": (
        "Pemberton",
        "Hughes",
        "Davies",
        "Thornton",
        "Gallagher",
        "Whitworth",
        "Ashworth",
        "Llewellyn",
        "Fairclough",
        "Hargreaves",
        "Doyle",
        "Sinclair",
        "O'Connor",
        "Eastwood",
    ),
    "cb": (
        "Baptiste",
        "Ramkissoon",
        "Clarke",
        "Campbell",
        "Pinnock",
        "Gittens",
        "Henriques",
        "Alleyne",
        "Bissoon",
        "Ramlogan",
    ),
    "cn": ("Zhang", "Chen", "Wang", "Huang", "Zhao", "Lin", "Zhou", "Liu", "Xu", "Guo", "Feng", "Deng"),
}

# the name as the word it is: language, what the user says, the answer
ASIDES: dict[str, tuple[tuple[str, str, str], ...]] = {
    "precious": (
        (
            "en",
            "the vase was a gift from my gran so its precious to me, can i insure just one item",
            "Yes, most home policies let you list a single item with its own value.",
        ),
        (
            "en",
            "Is silver counted as a precious metal for the customs form?",
            "Yes. Silver, gold and platinum are all listed as precious metals.",
        ),
    ),
    "victory": (
        ("en", "getting that one sorted felt like a small victory lol", "Well done, that one is often hard to win."),
        (
            "en",
            "my sons team is having a victory parade on saturday, are the roads closed",
            "Check the council page for road closures, parades are usually listed a few days before.",
        ),
    ),
    "favour": (
        (
            "en",
            "could you do me a favour and make that shorter",
            "Of course. In short: bring your papers, pay by Friday and keep the receipt.",
        ),
        (
            "en",
            "is the rule in favour of the buyer or the seller",
            "In favour of the buyer: the seller has to prove the item was fine.",
        ),
    ),
    "goodness": (
        ("en", "oh my goodness that took forever to load", "Sorry about that. It should be quicker now."),
        ("en", "thank goodness, i thought i had missed the deadline", "You still have until Friday."),
    ),
    "mercy": (
        (
            "en",
            "we are at the mercy of the weather with this roof",
            "Then a cover sheet is worth it until the repair is done.",
        ),
        (
            "en",
            "they showed no mercy with the late fee, is 40 even legal",
            "It depends on the contract. Look for a line that names the late fee.",
        ),
    ),
    "glory": (
        (
            "en",
            "i want to bring an old table back to its former glory, sand it or strip it",
            "Strip it first if there is thick varnish, then sand lightly.",
        ),
        (
            "en",
            "whats a morning glory, the seed packet only says that",
            "It is a climbing plant with trumpet-shaped flowers that open early in the day.",
        ),
    ),
    "delight": (
        ("en", "the new oven is a delight by the way", "Glad to hear it."),
        (
            "en",
            "how long does turkish delight keep once the box is open",
            "About a month in a closed box at room temperature.",
        ),
    ),
    "marvellous": (
        ("en", "we went up the tower on sunday, the view is marvellous", "Good to know, thanks."),
        ("en", "whats another word for marvellous, its for a card", "You could write wonderful, splendid or superb."),
    ),
    "progress": (
        (
            "en",
            "is there any progress on the refund from my last order",
            "It is approved and should arrive within five working days.",
        ),
        (
            "en",
            "where do i see the progress bar, the page just says loading",
            "It appears at the top once the upload starts.",
        ),
    ),
    "innocent": (
        (
            "en",
            "i ticked the wrong box on the form, it was an innocent mistake",
            "No problem, you can correct the form until Friday.",
        ),
        (
            "en",
            "the letter says innocent until proven otherwise, is that a real rule",
            "Yes, in criminal cases the other side has to prove it.",
        ),
    ),
    "memory": (
        (
            "en",
            "my phone keeps saying memory full, can i still upload the form",
            "Yes, use the web page instead of the app. It needs very little memory.",
        ),
        (
            "en",
            "from memory it was about 60 but i dont have the receipt",
            "Then check your bank statement, it shows the exact amount.",
        ),
    ),
    "knowledge": (
        (
            "en",
            "to my knowledge nobody told us about the fee",
            "Then ask where it was announced. They have to be able to show it.",
        ),
        (
            "en",
            "Is there a knowledge test for the licence or only the practical one?",
            "There are both: a knowledge test first, then the practical one.",
        ),
    ),
    "clever": (
        ("en", "that folding trick is clever, thanks", "You're welcome."),
        (
            "en",
            "is there a clever way to get the label off a jar",
            "Soak it in warm water with a spoon of baking soda for ten minutes.",
        ),
    ),
    "talent": (
        (
            "en",
            "there is a talent show on the 14th, do parents need tickets",
            "Usually yes. The office can tell you how many each family gets.",
        ),
        (
            "en",
            "i have zero talent for spreadsheets, can you explain it like im five",
            "Sure. Think of it as a table where some boxes do the sums for you.",
        ),
    ),
    "privilege": (
        (
            "en",
            "whats the difference between a right and a privilege",
            "A right can't be taken away by the other side. The other one can be withdrawn with notice.",
        ),
        (
            "en",
            'It says "abuse of this privilege may end the agreement". What does that cover?',
            "Mostly lending the pass to others or using it outside the opening hours.",
        ),
    ),
    "fortune": (
        ("en", "the repair cost a fortune last time", "Ask for a written quote first so there are no surprises."),
        ("en", "are those fortune cookies vegan", "Most contain egg white, so check the label."),
    ),
    "liberty": (
        ("en", "am i at liberty to share this letter", "Yes, unless it is marked confidential."),
        (
            "en",
            "i took the liberty of filling in page 2 already",
            "Good, that saves time. Please check the date once more.",
        ),
    ),
    "prosper": (
        (
            "en",
            "will tomatoes prosper in a north facing window",
            "Not really, they need six hours of sun. Lettuce would do better.",
        ),
        ("en", 'what does "live long and prosper" come from', "It is a greeting from a science fiction series."),
    ),
    "courage": (
        (
            "en",
            "took me weeks to find the courage to even open the letter",
            "That's understandable. Let's go through it one line at a time.",
        ),
        ("en", "need a short quote about courage for a card", "How about: small steps count too."),
    ),
    "wonder": (
        ("en", "i wonder if the office is open on saturday", "It is, from nine to one."),
        ("en", "no wonder it didnt work, the plug was out", "That happens to everyone."),
    ),
    "divine": (
        ("en", "that cake recipe you gave me was divine", "Glad it worked out."),
        (
            "en",
            'does "act of god" in the policy really mean something divine',
            "No, it only means natural events nobody could prevent, like a flood.",
        ),
    ),
    "charity": (
        (
            "en",
            "can i give the old sofa to a charity instead of dumping it",
            "Yes, many charity shops collect furniture if it has a fire label.",
        ),
        ("en", "is the donation to charity tax free", "Often it is. Keep the receipt from the charity."),
    ),
    "purity": (
        ("en", "what does 99% purity mean on the label", "Only one part in a hundred is something else."),
        (
            "en",
            "do they test the water for purity or just for taste",
            "For purity: bacteria, metals and chlorine are all measured.",
        ),
    ),
    "destiny": (
        ("en", "missed the bus again, must be destiny haha", "The next one is in twelve minutes."),
        (
            "en",
            "any book about fate and destiny for a 12 year old",
            "Look for retold Greek myths, many of them turn on destiny.",
        ),
    ),
    "treasure": (
        (
            "en",
            "planning a treasure hunt for the kids party, how many clues is enough",
            "Six to eight is plenty for an hour.",
        ),
        (
            "en",
            "my grandads watch is a treasure, would you clean it or leave it",
            "Leave it to a watchmaker, home cleaning can scratch it.",
        ),
    ),
    "blossom": (
        ("en", "when do the trees blossom here", "Usually from late March to the middle of April."),
        (
            "en",
            "is it normal that the lemon tree drops its blossom",
            "Yes, some drop is normal, more if it gets too dry.",
        ),
    ),
    "testimony": (
        (
            "en",
            "does a written testimony count or do i have to go there",
            "A signed statement is often enough, but the court can still ask you to come.",
        ),
        (
            "en",
            "whats the difference between testimony and proof",
            "With testimony a person tells what they saw. Proof can also be papers or pictures.",
        ),
    ),
    "brilliant": (
        (
            "en",
            "i closed the page and opened it again like you said, brilliant, that worked first time",
            "Glad to hear it.",
        ),
        (
            "en",
            "the shelf instructions are brilliant but page 3 is missing",
            "Thanks for telling me. I'll send the full set again.",
        ),
    ),
    "perfect": (
        ("en", "perfect thanks", "You're welcome."),
        (
            "en",
            "the jacket i ordered is the perfect size but the wrong colour, can i swap it",
            "Yes, an exchange for another colour is free.",
        ),
    ),
    "evidence": (
        (
            "en",
            "do photos count as evidence for the claim",
            "Yes. Dated photos are good evidence, receipts are even better.",
        ),
        (
            "en",
            "theres no evidence it was broken when it arrived, what now",
            "Write down when you noticed it and ask for the delivery photo.",
        ),
    ),
    "admire": (
        ("en", "i admire how fast they fixed the road", "It was quick for once."),
        (
            "en",
            'for a thank you card, is "we admire your work" too stiff',
            'It\'s fine, though "we really like your work" sounds warmer.',
        ),
    ),
    "obvious": (
        ("en", "maybe its obvious but where is the submit button", "It's at the bottom right, after the last page."),
        (
            "en",
            "a parcel came, theres no obvious damage but it rattles",
            "Open it while the courier is there, or take photos first.",
        ),
    ),
    "decent": (
        ("en", "any decent cafe near the office", "There are two on the same street, both open from eight."),
        ("en", "is 80 a decent price for a used monitor", "Yes, if it is 24 inches or more and has no dead pixels."),
    ),
    "rejoice": (
        ("en", "finally a day without rain, we can rejoice", "Enjoy it, it may not last."),
        (
            "en",
            "which hymn has rejoice in the chorus, need it for sunday",
            "Several do. The one most people know is sung in Advent.",
        ),
    ),
    "heather": (
        ("en", "is purple heather ok in a pot on a balcony", "Yes, in acidic soil and with plenty of water."),
        (
            "en",
            "does heather grow back if you cut it in october",
            "Better to cut it in spring, right after it flowers.",
        ),
    ),
    "ivy": (
        (
            "en",
            "theres ivy growing all over the back wall, does it damage the brick",
            "It can, if the joints are already weak. Cut it at the base and let it dry before you pull.",
        ),
        ("en", "is ivy poisonous for cats", "Yes, the leaves can make them sick, so hang the pot high."),
    ),
    "holly": (
        ("en", "can i cut the holly hedge now or wait", "Wait until late summer, when the birds have left the nest."),
        (
            "en",
            "are holly berries dangerous for a toddler",
            "Yes, they can cause vomiting. Call a doctor if any were eaten.",
        ),
    ),
    "iris": (
        (
            "en",
            "the eye test says the iris is fine but the lens is cloudy, whats the difference",
            "The iris is the coloured ring. The lens sits behind it and focuses the light.",
        ),
        ("en", "when do i plant iris bulbs", "In early autumn, about ten centimetres deep."),
    ),
    "violet": (
        (
            "en",
            "do i have to fill it in with black ink, i only have a violet pen",
            "Black or blue is safer. A violet pen may not scan well.",
        ),
        ("en", "why do my african violet leaves go brown", "Usually from water on the leaves. Water it from below."),
    ),
    "olive": (
        ("en", "got olive oil on the form, do i need a new one", "Not if it can still be read and scanned."),
        (
            "en",
            "the paint i want is olive green not mint",
            "Then ask for a sample card first, greens look different at home.",
        ),
    ),
    "basil": (
        ("en", "how often do i water basil", "A little every day in summer, in the morning."),
        ("en", "can i swap the basil for parsley in that sauce", "Yes, it tastes fresher but less sweet."),
    ),
    "poppy": (
        (
            "en",
            "are the poppy seeds on the rolls a problem for a drug test",
            "They can be. Avoid them for two or three days before.",
        ),
        (
            "en",
            "where can i buy a paper poppy for remembrance day",
            "Many shops and stations have a box for them from late October.",
        ),
    ),
    "hazel": (
        (
            "en",
            "what do i put for eye colour, mine are hazel",
            "Write hazel if there's a free field, otherwise pick brown.",
        ),
        ("en", "Does hazel wood burn well in a stove?", "Yes, once it has dried for about a year."),
    ),
    "willow": (
        (
            "en",
            "the roots of the willow are near the drain, should i worry",
            "A little. These trees look for water, so have the pipe checked.",
        ),
        ("en", "is willow bark tea safe with aspirin", "Better not, both thin the blood. Ask a pharmacist."),
    ),
    "crystal": (
        ("en", "two of the crystal glasses came broken", "Sorry about that. Send a photo and we replace the pair."),
        ("en", "your explanation was crystal clear thanks", "You're welcome."),
    ),
    "penny": (
        (
            "en",
            "i dont want to pay a penny more than last year",
            "Then ask for the same rate in writing before it renews.",
        ),
        ("en", "is it rounded to the nearest penny", "Yes, each line is rounded, then added up."),
    ),
    "robin": (
        (
            "en",
            "theres a robin nesting in the letterbox, can i move it",
            "No, leave the nest until the birds are gone, it's protected.",
        ),
        ("en", "what does round robin mean, its on the tournament sheet", "Everybody plays against everybody once."),
        (
            "hi",
            "project mein robin ka photo lagana hai, ye kaunsa bird hota hai",
            "Chhota sa bird, jiska seena orange hota hai.",
        ),
    ),
    "drew": (
        ("en", "i drew a little map, can i attach it", "Yes, as a photo or a PDF."),
        (
            "en",
            "the last meeting drew a big crowd so we need the larger room",
            "The larger room holds eighty people and is free that evening.",
        ),
    ),
    "chuck": (
        (
            "en",
            "can i just chuck the old batteries in the bin",
            "No, take them to a shop that sells batteries, they collect them.",
        ),
        ("en", "which drill chuck fits a 13 mm bit", "One marked 1.5 to 13 mm."),
    ),
    "art": (
        ("en", "is the art room free on thursday", "Yes, from three o'clock."),
        ("en", "do they have an art class for beginners", "Yes, on Monday evenings, materials included."),
    ),
    "nick": (
        (
            "en",
            "theres a small nick in the table top, is that covered",
            "Small marks usually count as wear and aren't covered.",
        ),
        ("en", "got there just in the nick of time", "Good, the desk closes at five sharp."),
    ),
    "rob": (
        ("en", "90 for a delivery, are they trying to rob people", "It is high. Collecting it yourself is free."),
        (
            "en",
            "they rob you with the airport exchange rate, any better option",
            "Use a cash machine in town, the rate is usually better.",
        ),
    ),
    "pat": (
        ("en", "do i rub it in or just pat it dry", "Just pat it dry with a clean towel."),
        ("en", "i deserve a pat on the back after that form", "You do, it was a long one."),
    ),
    "sue": (
        ("en", "can they sue us over a late payment", "They can, but a reminder has to come first."),
        (
            "en",
            "i dont want to sue anyone, i just want the money back",
            "Then start with a short letter and a date to pay by.",
        ),
    ),
    "skip": (
        ("en", "can i skip page 3 if i have no kids", "Yes, skip it and go on to page 4."),
        ("en", "how much is it to hire a skip for a weekend", "A small one is usually between 120 and 200."),
    ),
    "buddy": (
        ("en", "is there a buddy system for new people", "Yes, everyone new gets a buddy for the first month."),
        ("en", "thanks buddy", "Any time."),
    ),
    "wade": (
        ("en", "i had to wade through 40 pages to find that", "It's on page 38, so you did well."),
        ("en", "is the lake shallow enough to wade in", "Near the beach yes, for about twenty metres."),
    ),
    "lance": (
        (
            "en",
            "the doctor wants to lance the boil, does that hurt",
            "It is numbed first, so you mostly feel pressure.",
        ),
        (
            "en",
            "whats the difference between a lance and a spear",
            "A lance was used on horseback, a spear was mostly thrown or held on foot.",
        ),
    ),
    "miles": (
        (
            "en",
            "how many miles until the tyres need changing",
            "Around 20,000 to 30,000 miles, sooner if the tread is low.",
        ),
        ("en", "its only 3 miles from the station", "Then a bus or a bike works well."),
    ),
    "earl": (
        ("en", "whats higher, a duke or an earl", "A duke. An earl comes two steps below."),
        (
            "en",
            "the castle belonged to some earl, is it open for visitors",
            "Yes, from April to October, closed on Mondays.",
        ),
    ),
    "dean": (
        (
            "en",
            "for my essay extension, does the dean have to sign or the tutor",
            "The tutor signs first, then the dean's office stamps it.",
        ),
        ("en", "whats a dean actually", "The head of a faculty at a university."),
    ),
    "guy": (
        ("en", "the guy at the counter gave me the wrong form", "Sorry about that. The right one is the blue one."),
        (
            "en",
            "some guy rang the bell and said its about the meter, is that real",
            "Ask for a badge. Meter readers always carry one.",
        ),
    ),
    "jack": (
        ("en", "my laptop has no headphone jack, what do i buy", "A small USB-C adapter, about ten in most shops."),
        (
            "en",
            "where do i put the jack when i change the tyre",
            "Under the strong edge right behind the wheel. The manual shows the spot.",
        ),
    ),
    "ray": (
        (
            "en",
            "not a ray of sun all week, will the paint even dry",
            "It will, just slower. Give it two days instead of one.",
        ),
        (
            "en",
            "we saw a ray at the aquarium, are they dangerous",
            "Some have a sting, but the ones in touch pools are safe.",
        ),
    ),
    "sandy": (
        ("en", "is the soil too sandy for carrots", "No, carrots like it sandy and loose."),
        ("en", "the tent came back all sandy, do i have to wash it", "Shake it out and wipe it down, that's enough."),
    ),
    "ginger": (
        ("en", "is ginger tea ok with blood pressure pills", "In small amounts yes, but ask the pharmacist first."),
        (
            "en",
            "the recipe says fresh ginger but i only have powder",
            "Use a quarter teaspoon of powder for each tablespoon of fresh ginger.",
        ),
    ),
    "sherry": (
        ("en", "can i use sherry instead of wine in the soup", "Yes, but use half, it is sweeter."),
        (
            "en",
            "how long does an open bottle of sherry keep",
            "One or two weeks in the fridge if it is dry, longer if it is sweet.",
        ),
    ),
    "rusty": (
        ("en", "the gate hinge is all rusty", "Brush it, put on rust converter, then paint it."),
        ("en", "my spanish is a bit rusty, can you keep it simple", "Of course."),
    ),
    "dusty": (
        ("en", "the vent is really dusty, can i vacuum it", "Yes, with the power off."),
        (
            "en",
            "found a dusty old radio in the attic, worth anything?",
            "Perhaps. Look for the maker's plate on the back.",
        ),
    ),
    "winter": (
        ("en", "do the opening hours change in winter", "Yes, from November it closes at four."),
        ("en", "i need winter tyres before the trip right", "In the mountains yes, from November to April."),
    ),
    "storm": (
        (
            "en",
            "the storm took two tiles off the roof",
            "Take photos today and call the insurer, storm damage has to be reported quickly.",
        ),
        ("en", "is there a storm warning for tomorrow", "Only for wind on the coast."),
    ),
    "river": (
        ("en", "is the path by the river open again", "Yes, since Monday."),
        (
            "en",
            "the house is 200 m from the river, do i need flood cover",
            "It's worth asking. A river that close usually raises the risk class.",
        ),
    ),
    "mason": (
        (
            "en",
            "do i need a mason or can i fix the wall myself",
            "For one loose brick do it yourself, for a crack call a mason.",
        ),
        ("en", "the mason wants 400 for the front steps, is that fair", "For two or three steps with new mortar, yes."),
    ),
    "major": (
        ("en", "the scratch on my car door, is that a major repair or a small one", "A small one, about an hour."),
        ("en", "i changed my major twice, does that matter for the grant", "Not during the first four semesters."),
    ),
    "serenity": (
        ("en", "the garden is pure serenity at 6 am", "Sounds like a good start to the day."),
        (
            "en",
            'my yoga app says "find your serenity", how do i turn those messages off',
            "In the app settings, under Notifications.",
        ),
    ),
    "harmony": (
        (
            "en",
            "the two colours are not in harmony, which one should go",
            "Keep the darker one and swap the yellow for cream.",
        ),
        ("en", "how do i sing harmony if i cant read notes", "Start by ear: sing along a third above the tune."),
    ),
    "clay": (
        ("en", "the soil here is heavy clay, what grows", "Roses, asters and most fruit trees cope well with clay."),
        ("en", "does air dry clay need a kiln", "No, two days on a shelf are enough."),
    ),
    "cash": (
        ("en", "can i pay in cash", "Yes, cash and card are both fine."),
        ("en", "they only gave me half in cash and the rest as a voucher", "You can insist on the same way you paid."),
    ),
    "herb": (
        ("en", "which herb goes with lamb", "Rosemary is the classic one."),
        ("en", "my herb garden is dying in the heat", "Move the pots to half shade and water in the evening."),
    ),
    "max": (
        ("en", "whats the max file size", "10 MB for each file."),
        ("en", "3 people max in the lift right", "Yes, or 240 kg."),
    ),
    "christian": (
        (
            "en",
            "the school down the road, is it a christian school or open to everyone",
            "It's a church school, but it takes children of every religion.",
        ),
        ("en", "which christian holidays are days off", "Good Friday, Easter Monday and Christmas Day."),
    ),
    "victor": (
        ("en", "who was the victor in the quiz last night, the red team or us", "The red team, by two points."),
        (
            "en",
            '"the victor writes history", who said that',
            "Nobody knows for sure. It is often quoted without a source.",
        ),
        ("hi", "quiz ke victor ko kya milega", "Ek trophy aur certificate."),
    ),
    "cherry": (
        (
            "en",
            "my kid swallowed a cherry stone, is that bad",
            "One stone usually passes on its own. Call a doctor if there is pain.",
        ),
        ("en", "does the cherry pie have nuts in it", "No, but it is made in a kitchen that uses them."),
    ),
    "apple": (
        ("en", "is an apple ok before a blood test", "Not before a fasting test, only water."),
        (
            "en",
            "the apple tree has white spots on the leaves",
            "That is likely mildew. Cut off the worst leaves and keep the rest dry.",
        ),
    ),
    "jewel": (
        ("en", "one small jewel fell out of my ring, who can fix that", "A jeweller can set a new one in a few days."),
        ("en", "do they still sell jewel cases for cds", "Yes, in packs of ten."),
    ),
    "jasmine": (
        ("en", "do you have jasmine rice", "Yes, in bags of one and five kilos."),
        ("en", "is jasmine tea strong, i cant sleep if its strong", "It has some caffeine, less than black tea."),
    ),
    "sunshine": (
        ("en", "will the plant get enough sunshine on the north side", "Not in December. Put it in an east window."),
        ("en", "5 days of sunshine and i forgot the sunscreen", "Get some today, the UV index is high all week."),
    ),
    "heart": (
        ("en", "are the tower stairs ok for someone with a weak heart", "Ask the doctor first, they are steep."),
        ("en", "i know the poem by heart but i freeze on stage", "Keep a card with the first word of each verse."),
    ),
    "love": (
        ("en", "i love the new layout of your page", "Thank you, good to know."),
        (
            "en",
            "my kids would love a dog but the lease says no",
            "You can still ask, some landlords agree with a small extra deposit.",
        ),
    ),
    "echo": (
        ("en", "theres an echo on every call", "Turn off the speaker on one side, that usually stops it."),
        ("en", "the hall has a terrible echo, what helps cheaply", "Rugs, curtains and full bookshelves."),
    ),
    "rainbow": (
        ("en", "the kids want a rainbow cake, how many layers", "Six thin ones look best."),
        ("en", "can you see a rainbow at night", "Yes, rarely, by moonlight. It looks almost white."),
    ),
    "snow": (
        ("en", "do i have to clear the snow in front of the house", "In most towns yes, by eight in the morning."),
        ("en", "is the pass open or still closed for snow", "Still closed. It usually opens in May."),
    ),
    "lily": (
        ("en", "is a lily dangerous for cats", "Very. Even the pollen can harm a cat, so keep it out of the house."),
        ("en", "how deep do i plant a lily bulb", "About three times the height of the bulb."),
    ),
    "jade": (
        ("en", "is the jade bracelet real, it was only 15", "Probably not. Real jade feels cold and heavy."),
        ("en", "my jade plant drops leaves", "Too much water. Let the soil dry out between waterings."),
    ),
    "pinky": (
        ("en", "i think i broke my pinky, who do i call", "A walk-in clinic can take an X-ray. Keep the finger still."),
        ("en", "whats a pinky promise", "A small promise made by linking little fingers."),
        (
            "hi",
            "door mein pinky finger dab gayi, baraf lagaun kya",
            "Haan, das minute baraf lagaiye. Sujan na jaye to doctor ko dikhaiye.",
        ),
    ),
    "dimple": (
        (
            "en",
            "is a dimple in the car door covered",
            "Small dents are usually below the excess, so you would pay yourself.",
        ),
        ("en", "can a dimple disappear when you lose weight", "Yes, it can get fainter."),
        (
            "hi",
            "car ke door pe ek chhota dimple jaisa dent hai, claim hoga kya",
            "Itna chhota dent aksar claim limit se neeche hota hai.",
        ),
    ),
    "twinkle": (
        ("en", "the lights should twinkle not blink, which setting", "Mode 4. Hold the button for two seconds."),
        (
            "en",
            "is there a slower version of twinkle twinkle for a baby to fall asleep",
            "Yes, most lullaby playlists have one.",
        ),
        ("hi", "diwali ki lights twinkle nahi kar rahi, sirf jal rahi hain", "Controller ka button do baar dabaiye."),
    ),
    "asha": (
        ("hi", "asha hai ki is baar time pe hoga", "Ji, is baar date pakki hai."),
        ("hi", "logon ko sarkar se bahut asha thi is yojana se", "Sahi hai, par yojana abhi shuru hui hai."),
    ),
    "khushi": (
        ("hi", "sunke bahut khushi hui", "Dhanyavaad!"),
        ("hi", "ghar mein khushi ka mahaul hai, shaadi hai next week", "Badhai ho!"),
    ),
    "roshni": (
        ("hi", "kamre mein roshni bahut kam hai, kaunsa bulb lun", "12 watt ka LED le lijiye, warm white."),
        ("hi", "padhne ke liye itni roshni kaafi hai kya", "Haan, bas lamp ko baayin taraf rakhiye."),
    ),
    "kiran": (
        (
            "hi",
            "subah suraj ki pehli kiran seedha screen pe aati hai, kya karun",
            "Screen ko thoda tirchha kar dijiye ya parda lagaiye.",
        ),
        ("hi", "itne din baad umeed ki ek kiran dikhi hai", "Achha hai, ab bas papers time pe bhej dijiye."),
    ),
    "badal": (
        ("hi", "mera address badal do pls", "Address proof upload kar dijiye, do din mein ho jayega."),
        ("hi", "aaj badal hain, baarish hogi kya", "Shaam ko halki baarish ho sakti hai."),
    ),
    "sona": (
        (
            "hi",
            "sona kitne ka chal raha hai aaj",
            "Rate roz alag hota hai, jeweller ki website par aaj ka bhav dekh lijiye.",
        ),
        ("hi", "raat ko der se sona hota hai isliye subah call mat karna", "Theek hai, call dopahar ke baad hoga."),
    ),
    "kamal": (
        ("hi", "app ne kamal kar diya, do minute mein ho gaya", "Shukriya!"),
        ("hi", "talab mein kamal ke phool lagane hain, kab lagaun", "March se May ke beech sabse achha hai."),
        ("en", "is kamal, the lotus, the national flower", "Yes, the lotus is India's national flower."),
    ),
    "sapna": (
        ("hi", "apna ghar lena mera sapna hai, loan kitna milega", "Aam taur par ghar ki keemat ka 75 se 80 percent."),
        ("hi", "raat ko ajeeb sapna aata hai, neend nahi hoti", "Agar ye roz hota hai to doctor se baat kijiye."),
    ),
    "muskan": (
        ("hi", "photo mein muskan chalegi ya seedha face chahiye", "Passport photo mein seedha chehra, muskan nahi."),
        ("hi", "bachchon ki muskan dekh ke achha laga", "Sach mein."),
    ),
    "khushboo": (
        ("hi", "is agarbatti ki khushboo kaisi hai, tez to nahi", "Halki hai, chandan jaisi."),
        ("hi", "naye detergent ki khushboo kapdon se jaati hi nahi", "Ek baar sirf paani se dho lijiye."),
    ),
    "himmat": (
        ("hi", "form dekh ke himmat hi nahi hui bharne ki", "Koi baat nahi, ek ek line saath mein karte hain."),
        ("hi", "itni himmat kahan se laun, interview kal hai", "Do baar zor se practice kar lijiye, farak padega."),
    ),
    "prem": (
        ("hi", 'card pe likhna hai "prem aur aashirwad ke saath", theek lagega?', "Bilkul, bahut achha lagega."),
        ("hi", "prem vivah ke liye kaunse documents lagte hain", "Dono ka ID, age proof, photo aur teen gawah."),
    ),
    "vishwas": (
        ("hi", "mujhe is website pe vishwas nahi hai", "Samajh sakta hoon. Payment sirf delivery ke baad kijiye."),
        ("hi", "vishwas karo maine teen baar try kiya", "Maante hain. Ab dusre browser se try kijiye."),
    ),
    "shanti": (
        ("hi", "library mein shanti se padh sakte hain kya", "Haan, pehli manzil par quiet room hai."),
        ("hi", "do minute shanti se sun lo", "Ji, bataiye."),
        ("en", 'the yoga teacher ends with "om shanti", what does it mean', "It means peace."),
    ),
    "pooja": (
        ("hi", "sunday ko ghar pe pooja hai to koi na aaye", "Theek hai, Sunday ko koi visit nahi hogi."),
        ("en", "we have a pooja at home on sunday so any other day is fine", "Noted, any day except Sunday."),
        ("hi", "pooja ka samaan bhi milta hai kya yahan", "Haan, diya, agarbatti aur kapoor sab hai."),
    ),
    "kavita": (
        (
            "hi",
            "school ke liye ek chhoti kavita chahiye, paani bachao pe",
            "Boond boond se bharta ghada, paani bachana kaam bada.",
        ),
        ("hi", "itni lambi kavita yaad kaise karun", "Roz do line boliye, ek hafte mein yaad ho jayegi."),
    ),
    "suraj": (
        ("hi", "suraj nikalne se pehle nikalna padega", "Haan, pehli bus 5:40 par hai."),
        ("hi", "balcony mein suraj ki seedhi dhoop aati hai, kaunsa paudha lagaun", "Tulsi, gulab ya aloe vera."),
    ),
    "payal": (
        (
            "hi",
            "chandi ki payal kaali ho gayi hai, saaf kaise karun",
            "Toothpaste se halka ragadiye, phir dho kar sukha lijiye.",
        ),
        ("en", "do you have silver payal in small sizes for a baby", "Yes, from four inches, with or without bells."),
    ),
    "kajal": (
        ("hi", "kajal phail jaata hai, waterproof wala hai kya", "Haan, smudge-proof wala 199 ka hai."),
        (
            "en",
            "is the kajal safe for contact lenses",
            "Choose one marked as tested by eye doctors, and put the lenses in first.",
        ),
    ),
    "aarti": (
        ("hi", "mandir mein shaam ki aarti kitne baje hoti hai", "Saat baje, tyohar par thodi pehle."),
        ("en", "what time is the evening aarti, we want to reach before it", "Around seven, so aim for half past six."),
    ),
}

SCENES: tuple[Scene, ...] = (
    Scene(
        "letting",
        "other",
        "en",
        (
            (
                "hi, i rent flat 4b with my cousin {p}. lease ends in june and only one of us wants to stay",
                (
                    "If one tenant leaves, the other can ask for a new lease in a single name. What would you like "
                    "to sort out first?"
                ),
            ),
            (
                "we are 3 in the house, me, my brother and {p} who took the small room in march",
                "Got it, three tenants, one of them since March. How can I help?",
            ),
            (
                "who is on the lease for flat 4b, just me?",
                "Two tenants are listed: you and {full}.",
                "ah right, my flatmate. ok some questions",
                "Of course, go ahead.",
            ),
            (
                "Good evening. My flatmate {p} and I would like to change a few things in our tenancy.",
                (
                    "Good evening. Some changes need the landlord's agreement, others don't. Tell me what you have "
                    "in mind."
                ),
            ),
        ),
        (
            (
                "can {n} stay on if i give notice",
                "Yes, if the landlord agrees to a new lease. Your notice only ends your own part.",
            ),
            (
                "the deposit refund went to {n} instead of me",
                (
                    "That happens when only one bank account is on file. Ask for the payment record, then the two of "
                    "you can settle the difference."
                ),
            ),
            (
                "{n} says the boiler man never came, is there a record of the visit",
                "I can see a visit was booked for Tuesday but it was never marked as done.",
            ),
            ("do i need {n}'s signature for the new key or is mine enough", "Either tenant can sign for a key."),
            (
                "Is it a problem that {n} has a cat? The lease says no pets without permission.",
                (
                    "It is only a problem without written permission. Ask {n} whether there is a letter from the "
                    "landlord."
                ),
            ),
            (
                "also the noise complaint was about upstairs not about {n}",
                "Understood. I'll note that the complaint is about the flat above.",
            ),
            (
                "last month i paid for both of us bc {n} was between jobs, can the receipt show that",
                (
                    "The receipt shows who paid, so it has your name on it. You can add a note that it covers both "
                    "shares."
                ),
            ),
            (
                "what happens to the parking spot, {n} uses it more than me tbh",
                "The spot goes with the flat, not with a person, so whoever stays keeps it.",
            ),
            (
                "can u send the meter reading to {n} as well, i always forget",
                "Yes. I've noted that both of you should get it.",
            ),
        ),
    ),
    Scene(
        "patient",
        "other",
        "en",
        (
            (
                "i'm booking for my <father|mother> in law, {p}, first visit at your clinic",
                "Of course. I can help with appointments, documents and directions, but not with a diagnosis.",
            ),
            (
                "My <son|daughter> {p} had a blood test at your clinic on Monday and I have some questions.",
                "Happy to help with general questions. For the results themselves, please speak to the doctor.",
            ),
            (
                "need help with a discharge letter. its for {p}, we live together and <he|she> cant see well",
                "Of course. Paste the part that is unclear and leave out anything you don't want to share.",
            ),
            (
                "whose appointment is it on the 12th, i have two family members on this account",
                "The one on the 12th is for {full}.",
                "ok thats the one i mean",
                "All right. What do you need?",
            ),
        ),
        (
            (
                "does {n} need to come with an empty stomach",
                "For a fasting test, yes: only water for eight hours before.",
            ),
            (
                "{n} was told two tablets but the box says one",
                "Don't guess between the two. Call the clinic or the pharmacist before the next dose.",
            ),
            ("can i sit in when the doctor sees {n}", "Yes, if {n} agrees. Just tell the front desk on the day."),
            (
                "so the swelling went down but {n} still cant put weight on the foot, normal after 5 days??",
                ("It can take longer than five days, but if it isn't getting better a doctor should look at it again."),
            ),
            (
                "Please put in the notes that {n} is allergic to penicillin.",
                "I can't edit medical notes. Tell the nurse at the desk, and ask them to read it back to you.",
            ),
            (
                "i think the letter got mixed up, it talks about a knee and {n} went in for <his|her> ears",
                "Then please bring the letter back, it may belong to another patient.",
            ),
            (
                "what time should {n} be there tmrw",
                "Fifteen minutes before the appointment, with an ID and the referral letter.",
            ),
            (
                "can {n} keep the hearing aid in for the scan",
                "No, it has to come out. There is a small box for it in the changing room.",
            ),
        ),
    ),
    Scene(
        "physio",
        "other",
        "en",
        (
            (
                "hello, who was it that did my knee on friday",
                "According to the rota, {full} from physiotherapy had the Friday slots.",
                "thats the one thanks",
                "You're welcome. What can I do for you?",
            ),
            (
                "the physio who saw me last week, {p}, gave me a sheet with exercises and i lost it",
                "No problem. The standard sheets are on the patient page, under Exercises.",
            ),
            (
                "I was treated by {p} in the physiotherapy department and would like to book again.",
                "Of course. You can book online or at the front desk.",
            ),
        ),
        (
            ("is {n} in on thursday", "The rota for Thursday isn't out yet. It is usually posted on Tuesday."),
            ("i'd rather wait for {n} than see somebody new", "That's fine. The wait may be one or two weeks longer."),
            (
                "{n} told me to ice it twice a day but the sheet says heat, which one",
                ("Follow what you were told in person, the sheet is only general. If in doubt, call the department."),
            ),
            (
                "how do i say thank you, <he|she> was so kind. can i send flowers to {n} at work",
                "Flowers aren't allowed on the wards, but a card to the department always arrives.",
            ),
            (
                "last time with {n} it didnt hurt at all, this time it was awful",
                "I'm sorry to hear that. You can ask for the same person next time.",
            ),
            (
                "Would you tell {n} that the brace fits and everything looks fine?",
                "I can't pass on messages, but the front desk can.",
            ),
            (
                "does {n} also do home visits, my mother cant leave the house",
                "Home visits are a separate team. The doctor can write a referral.",
            ),
            (
                "if {n} is on leave who covers",
                "Another physiotherapist from the same team takes over the open appointments.",
            ),
        ),
    ),
    Scene(
        "pupil",
        "other",
        "en",
        (
            (
                "my <son|daughter> {p} is starting in year 4 after the holidays, what do we need",
                "Welcome! You need the enrolment form, a vaccination record and a pair of indoor shoes.",
            ),
            (
                "Hello, I'm writing about my <nephew|niece> {p}, who joined your school in September.",
                "Hello. I can help with timetables, trips and forms.",
            ),
            (
                "is my child down for the school trip",
                "I see one child under your account: {full}, class 4B. The trip form is still open.",
                "yes thats the one",
                "Thank you. What would you like to do?",
            ),
        ),
        (
            (
                "{n} forgot <his|her> lunch box again, can someone bring it to the classroom",
                "Leave it at the office before eleven and they will take it over.",
            ),
            ("{n} is scared of the deep end so pls not the big pool", "I've added a note for the swimming teacher."),
            ("do u have {n}'s timetable for monday", "Monday is maths, English, art and two hours of sports."),
            (
                "is it ok if {n} leaves early on friday, we have a wedding",
                "Yes, with a short note to the class teacher by Wednesday.",
            ),
            (
                "The bus driver said {n} wasn't on the list this morning.",
                "I'm sorry. The list is corrected for tomorrow.",
            ),
            (
                "got a message that {n} has head lice?? or was that for the whole class",
                "That message goes to the whole class whenever there is one case.",
            ),
            (
                (
                    "not sure if its the right place to ask but {n} cries every sunday evening bc of school and i "
                    "dont know if i should talk to the teacher or just wait, what do other parents do"
                ),
                (
                    "Most parents start with a short talk with the class teacher. Waiting rarely helps when it "
                    "happens every week."
                ),
            ),
            ("who picks up {n} if the bus is late", "The after-school room is open until five, nobody waits alone."),
            (
                "maths is fine, reading is fine, its only sports that {n} hates",
                "Then a word with the sports teacher may help. There is often a choice of activities.",
            ),
        ),
    ),
    Scene(
        "teacher",
        "other",
        "en",
        (
            (
                "my daughters new maths teacher is {p}, right?",
                "Yes, for years 5 and 6. Office hours are on the staff page.",
            ),
            (
                "Which teacher runs the chess club?",
                "The chess club is run by {full}, on Tuesdays in room 12.",
                "thanks, its for my twins",
                "Nice. How can I help?",
            ),
            (
                (
                    "im a parent, our kids have a new class teacher called {p} and i want to ask a few things before "
                    "i write"
                ),
                "Go ahead, I can tell you what is public and who to contact.",
            ),
        ),
        (
            (
                "is {n} strict, my son is nervous",
                "I can't judge that. A visit on the open day usually takes the fear away.",
            ),
            ("can i give the permission slip to {n} directly", "Yes, or drop it in the box by the office."),
            (
                "{n} gave them 4 pages of homework in one day",
                "The homework rule says one hour a day at most. You can raise it at the parents' evening.",
            ),
            (
                "the kids made a card for {n}, when is a good time to hand it over",
                "Right before the first lesson on Friday works best.",
            ),
            (
                "Should I write to {n} or to the head of year about a missed test?",
                "Write to {n} first. The head of year only steps in if you can't agree.",
            ),
            (
                "my son says {n} lost the test papers, all of them lol",
                "If that is so, the test has to be repeated or left out of the grade.",
            ),
            ("when {n} is ill do they just watch films", "No, a substitute teacher follows the plan for the week."),
            (
                "we got a mail from the school saying {n} is leaving at the end of term, is that true",
                "I can only see the timetable, and it isn't out for next term yet.",
            ),
        ),
    ),
    Scene(
        "bank",
        "other",
        "en",
        (
            (
                "i have a joint account with my <husband|wife> {p} and we want to close it",
                "Both holders have to agree in writing. I can explain the steps.",
            ),
            (
                "I run a small shop together with {p}. We both have cards for the business account.",
                "Understood, a business account with two card holders. What would you like to know?",
            ),
            (
                "who can sign for our club account?",
                "Two people can sign: you and {full}, the treasurer.",
                "ok good",
                "Anything else about the account?",
            ),
        ),
        (
            (
                "does {n} have to come to the branch too or can i do it alone",
                "Both signatures are needed, but {n} can also sign online.",
            ),
            (
                "{n}'s card got blocked after 3 tries",
                "It can be unblocked at a cash machine with the PIN, or by phone.",
            ),
            (
                "i need a limit of 200 a week on the card that {n} uses",
                "That's possible under Cards, then Limits. It takes effect right away.",
            ),
            (
                "can {n} see what i spend",
                "Everything that goes through the shared account, yes. Nothing from your own account.",
            ),
            (
                "transfer from tuesday, 340, that was {n} not me, so its fine no need to block anything",
                "Thanks, I've closed the warning.",
            ),
            (
                "{n} never gets the codes, only i do",
                "Then only your phone is registered. A second phone can be added in the settings.",
            ),
            (
                "What happens to the account if {n} moves abroad?",
                "Nothing at first, but the bank needs the new country for tax reasons.",
            ),
            ("so both of us sign page 1 and then just {n} on page 2??", "Yes, exactly."),
            (
                "if i die does {n} get everything or does it go through the court first, sorry grim question",
                "No need to apologise. With a joint account the other holder can usually keep using it.",
            ),
        ),
    ),
    Scene(
        "starter",
        "other",
        "en",
        (
            (
                "we have a new starter on monday, {p}, in the warehouse team. what do i need to prepare",
                "A desk or locker, a badge, safety shoes and the signed contract.",
            ),
            (
                (
                    "{p} joins us on the first of next month and I'm the line manager. Can you help me with the "
                    "paperwork?"
                ),
                "Yes. We need the contract, the tax form and the emergency contact.",
            ),
            (
                "who is still missing a contract in my team",
                "One contract is open: {full}, start date the first of the month.",
                "right, lets do that one now",
                "Sure. It takes about five minutes.",
            ),
        ),
        (
            ("{n} wants to start at 7 not 8, ok for the insurance?", "Yes, any time between six and ten is covered."),
            ("can {n} do the safety training online", "The theory yes, the fire drill has to be on site."),
            ("Has {n} sent the signed copy back yet?", "Not yet. A reminder went out this morning."),
            ("put {n} on the early shift for the first two weeks pls", "Done. You can change it in the rota."),
            ("{n} doesnt drive so the forklift course makes no sense", "I've taken the course off the plan."),
            (
                (
                    'for the welcome mail: "please say hello to {n}, our new colleague in the warehouse" is that ok '
                    "or too boring"
                ),
                "It's fine. One line about a hobby would make it warmer.",
            ),
            ("holiday for {n} in the first year, is it pro rata", "Yes, one twelfth for each full month."),
            (
                "lunch on day one is with me, {n} and the two from the office, can u book a table for 4",
                "Booked for half past twelve.",
            ),
        ),
    ),
    Scene(
        "manager",
        "other",
        "en",
        (
            (
                "my manager {p} says i cant take leave in december, is that allowed",
                "Leave can be refused for urgent business reasons, but the reason has to be given.",
            ),
            (
                "I've had a new team lead, {p}, since the spring, and we disagree about overtime.",
                "I'm sorry to hear that. I can tell you what the handbook says.",
            ),
            (
                "who approves my leave now",
                "Your requests go to {full}, your team lead since May.",
                "ok thx",
                "You're welcome. Do you have a question about a request?",
            ),
        ),
        (
            (
                "{n} says overtime is included in the salary",
                "Only if the contract says so and names a number of hours.",
            ),
            (
                "i asked {n} twice by mail and got nothing back",
                "Send one last reminder with a date. After that you can go to HR.",
            ),
            ("can i go over {n} and write to the director", "You can, but HR is the usual next step."),
            ("Do I have to tell {n} why I was ill?", "No. A sick note is enough, the reason is private."),
            ("what if {n} says no again", "Ask for the reason in writing, then HR can look at it."),
            ("to be fair {n} did approve the training", "Good, then that part is settled."),
            (
                "is it ok to cc hr when i write to {n} or does that look bad",
                "It's allowed. For a first mail most people leave HR out.",
            ),
            (
                (
                    "{n} keeps changing the rota the night before, sometimes at 11 pm, and then is surprised that "
                    "nobody turns up. is there a minimum notice"
                ),
                "Yes, four days. Shorter changes need your consent.",
            ),
        ),
    ),
    Scene(
        "shop",
        "other",
        "en",
        (
            (
                "i bought a washing machine last week, {p} at the till promised free delivery",
                "Free delivery applies from 500. Do you have the receipt at hand?",
            ),
            (
                "I was served by {p} in your kitchen department on Saturday and have a question about the quote.",
                "Of course. Quotes are valid for 30 days.",
            ),
            (
                "who did i talk to yesterday about the sofa",
                "Your enquiry was taken by {full} in the furniture department.",
                "yes exactly",
                "Good. What would you like to know?",
            ),
        ),
        (
            ("{n} wrote 10% off on the back of the receipt, does that count", "Yes, if it is signed and stamped."),
            ("is {n} working today", "I can't see the staff plan. The shop is open until eight."),
            (
                "i only want to deal with {n}, the others had no clue",
                "Understood. You can ask for a fixed contact at the service desk.",
            ),
            ("ask {n}, <he|she> measured everything", "I'll add that to the order, so the team knows where to look."),
            ("The quote from {n} says 899 but the website says 949.", "The written quote counts while it is valid."),
            (
                "{n} also said i can bring it back within 60 days and not 30",
                "The standard is 30 days. Please ask for the 60 days in writing.",
            ),
            ("can u leave a note for {n} that the blue one is fine", "Yes, the note is on your order."),
            (
                "does {n} get a bonus if i fill in the survey? then ill do it",
                "There is no bonus, but good feedback is passed on.",
            ),
        ),
    ),
    Scene(
        "repair",
        "other",
        "en",
        (
            (
                "your technician {p} was here this morning and the heating is off again",
                "I'm sorry. I can book a second visit at no charge.",
            ),
            (
                "Who is coming tomorrow for the dishwasher?",
                "Your visit is booked with {full}, between eight and twelve.",
                "great",
                "Is there anything the technician should know?",
            ),
            (
                "the electrician you sent, {p}, left a tool bag in my hallway",
                "Thanks for telling us. We will arrange a pick-up.",
            ),
        ),
        (
            ("can {n} come back today", "Today is full. The first free slot is tomorrow at ten."),
            (
                "{n} said its dead and i need a new one, 280 is that normal",
                "With parts and labour that is in the usual range.",
            ),
            (
                "should i pay {n} directly or wait for the invoice",
                "Please wait for the invoice, our technicians don't take money.",
            ),
            ("{n} left without doing the paperwork", "Then I'll send you the report to sign online."),
            ("My neighbour would like {n} to look at her boiler too.", "Of course, she can book under her own name."),
            ("pls send {n} and not the one from last year", "I've noted your wish, but I can't promise it."),
            ("is {n} certified for gas", "Everyone who works on gas is certified and carries a card."),
            ("the noise is back, same as before {n} came", "Then it is covered by the repair guarantee."),
            ("told {n} there's a dog, <he|she> was fine with it", "Good, I've added it to the notes anyway."),
        ),
    ),
    Scene(
        "trip",
        "other",
        "en",
        (
            (
                "im going to lisbon with a friend, {p}, and we have separate bookings",
                "No problem. Separate bookings can be linked.",
            ),
            (
                "My <brother|sister> {p} and I are flying on the same day but from different cities.",
                "That works. Allow at least two hours if you want to meet at the airport.",
            ),
            (
                "how many people are on the booking in my account",
                "Two: you and {full}.",
                "good. its a work trip",
                "Got it. What do you need?",
            ),
        ),
        (
            ("can {n} and me sit together", "Yes, rows 12 and 18 still have two seats side by side."),
            ("{n} has no visa yet, do i still book", "Choose a fare that can be cancelled until the visa is there."),
            ("passengers: me, {n}, one baby. is that 2 or 3 seats", "Two seats. A baby under two travels on a lap."),
            (
                "{n}'s suitcase is 26 kg, limit is 23 right",
                "Right. Up to 32 kg costs extra, or you move three kilos to your bag.",
            ),
            ("If {n} cancels, do I lose my seat as well?", "No. Your seat stays as it is."),
            (
                "{n} lands at 6 and i land at 9, wheres a good place to wait",
                "The cafe before the exit in Terminal 1 is open from five.",
            ),
            ("i paid for everything so can the invoice be split, half me half {n}", "Yes, we can issue two invoices."),
            ("do they need the passport of {n} too or just mine", "Both, each traveller has to be checked."),
            (
                "what if only {n} gets stopped at the border, do i miss the connection",
                "You can go on alone. The other ticket is moved to the next flight for a fee.",
            ),
        ),
    ),
    Scene(
        "parcel",
        "other",
        "en",
        (
            (
                "parcel says delivered to neighbour, {p}. i dont know anyone called that",
                "The driver's note says third floor, left door.",
            ),
            (
                "The driver left my parcel with {p} on the third floor, according to the card.",
                "That's right, it was signed for there yesterday.",
            ),
            ("where is my parcel", "It was handed to {full} at number 12 at 14:20.", "ok. a few questions", "Sure."),
        ),
        (
            (
                "{n} isnt home, rang three times",
                "Leave a note at the door. If it isn't sorted by tomorrow we send the driver back.",
            ),
            ("did {n} sign for it", "Yes, there is a signature from 14:21."),
            (
                "so my parcel is with {n} and {n}'s parcel is with me??",
                "It looks like the driver swapped two labels. You can simply exchange them.",
            ),
            (
                "can u ask the driver which door, nobody here knows {n}",
                "I've sent the question. Answers usually come the same day.",
            ),
            (
                "Is {n} allowed to keep the parcel until I'm back from holiday?",
                "Yes, there is no time limit once a neighbour has accepted it.",
            ),
            (
                "box was open when i got it from {n}, not saying anything but still",
                "Take photos and report it within seven days.",
            ),
            ("next time pls not to {n}, put it in the garage", "Noted. The garage is now your safe place."),
            ("{n} just brought it over, all good", "Glad it turned up."),
        ),
    ),
    Scene(
        "car",
        "other",
        "en",
        (
            (
                "i want to add {p} as second driver on my car, we live together",
                "That's possible. I need the date of the licence and the start date.",
            ),
            (
                "My <son|daughter> {p} passed the driving test last week and would like to use my car.",
                "Congratulations! New drivers can be added as named drivers.",
            ),
            (
                "who is insured on my car at the moment",
                "Two drivers: you and {full}.",
                "ok",
                "Would you like to change something?",
            ),
        ),
        (
            ("how much more is it with {n}", "About 18 a month, depending on age and claims."),
            (
                "{n} had one accident in 2022, not <his|her> fault though",
                "Then it doesn't raise the price, but it has to be stated.",
            ),
            ("is {n} covered if i'm not in the car", "Yes, a named driver is covered with or without you."),
            ("only weekends for {n}, i need it in the week", "That makes no difference for the price."),
            (
                "Does {n} build up a no-claims bonus as a named driver?",
                "With some insurers, yes. With us only the policy holder does.",
            ),
            (
                "someone scratched the door while {n} was parked at the gym",
                "Report it with photos. It counts as damage by an unknown person.",
            ),
            ("take {n} off again from august pls", "Done, from 1 August only you are covered."),
            (
                "car, me, {n}, garage at night, 9000 km a year. thats all u need?",
                "Almost. I also need the current mileage.",
            ),
        ),
    ),
    Scene(
        "contract",
        "other",
        "en",
        (
            (
                "uploaded the contract. who is the contractor in it",
                "The contractor is {full}, named on page 1.",
                "same person who signs at the end?",
                "Yes, the same name is under the signature line.",
            ),
            (
                "Please summarise this agreement between our club and {p}, who will repaint the changing rooms.",
                "It runs for six weeks, with a fixed price and two payments. The club provides the paint.",
            ),
            (
                ("i have a work agreement here with {p}, a freelance designer, and i need to understand a few things"),
                "I've read it. It has eleven clauses on four pages.",
            ),
        ),
        (
            ("how much notice does {n} have to give", "Clause 7 says 14 days, in writing."),
            ("what does {n} get if we cancel early", "Clause 8: payment for the work done so far, plus ten percent."),
            ("who owns the work at the end, us or {n}", "You do, once the last payment has been made (clause 10)."),
            (
                "where does it say that {n} cant use helpers",
                'Clause 5, second sentence: "The work shall be carried out in person."',
            ),
            (
                "Make a list of everything {n} must deliver, with dates.",
                (
                    "Under the agreement {n} delivers a plan by 4 March, the main work by 2 April and a handover on "
                    "12 April."
                ),
            ),
            ("is {n} allowed to talk about the job online", "Only with written consent, see clause 9."),
            (
                "explain clause 9 like im {n}, what would i worry about",
                "You couldn't show the work in your portfolio without asking first.",
            ),
            ("so {n} carries the risk if it rains?", "Yes, up to five days. After that the deadline moves."),
        ),
    ),
    Scene(
        "applicant",
        "other",
        "en",
        (
            (
                "im helping my <uncle|aunt> {p} with the application for a residence card, what papers do we need",
                "The form, a photo, the passport and proof of address.",
            ),
            (
                "I'm helping my neighbour {p} with an application. <He|She> doesn't use the internet.",
                "That's kind of you. You can fill it in together, but the applicant has to sign.",
            ),
            (
                "application 2 in my account, whose is that",
                "It belongs to {full}, added by you in May.",
                "right, thats my <father|mother> in law",
                "Thanks. It is still open.",
            ),
        ),
        (
            ("does {n} have to sign or can i", "Only the applicant can sign, unless you have a power of attorney."),
            ("photo of {n} is from 2019, too old?", "Yes, it must be less than six months old."),
            ("they spelled {n} wrong on the letter", "Send a copy of the ID and ask for a corrected letter."),
            (
                "{n} has an interview on the 9th, what do they ask",
                "Mostly about address, work and family. It takes about twenty minutes.",
            ),
            ("can i come in with {n} and translate", "Yes, if you bring your own ID."),
            (
                "Which address should I give for {n}, mine or the old one?",
                "The one where the applicant is registered today.",
            ),
            ("is there a fee for {n} or is it free over 60", "It is free from 65."),
            (
                (
                    "got a letter that {n} was refused because of a missing bank statement but we sent it, i have "
                    "the receipt and everything, so who do i shout at"
                ),
                "No need to shout: file an objection within a month and attach the receipt.",
            ),
            ("how long until {n} hears something", "Six to eight weeks at the moment."),
        ),
    ),
    Scene(
        "helpers",
        "other",
        "en",
        (
            (
                "im doing the rota for the food stall on sunday. its me, {p} and two students",
                "Great. Tell me the hours and I'll set it up.",
            ),
            ("Our choir has a new member, {p}, and I'm updating the list.", "Good. What should I change?"),
            (
                "who signed up for the clean up day",
                "Three so far: you, {full} and a school class.",
                "ok good",
                "Shall I help with the plan?",
            ),
        ),
        (
            ("{n} does the morning, i do the afternoon", "Noted: two shifts, change at one o'clock."),
            ("can {n} bring the tables, <he|she> has a van", "I've put it on the list as a question."),
            ("no onions for {n}", "Noted, one lunch without onions."),
            (
                "rota: 9 to 11 {n}, 11 to 1 me, 1 to 3 students. can u make that a table",
                "Here it is, three rows with time and helper. You can print it from the page.",
            ),
            ("who has the key if {n} is late", "There is a spare key at the reception."),
            (
                "write a short message to {n}, thanking <him|her> for last week",
                (
                    "Here is a draft: \"Dear {n}, thank you so much for your help last week. We couldn't have done it "
                    'without you."'
                ),
            ),
            (
                "We still need a first aider. {n} did the course last year.",
                "Then that's covered, the certificate is valid for two years.",
            ),
            ("{n} cant do sunday after all, so we're one short", "I'll put a call for one more helper on the page."),
        ),
    ),
    Scene(
        "driver",
        "other",
        "en",
        (
            (
                "my driver yesterday was {p} and i left my umbrella in the car",
                "I've opened a lost item request. You'll hear back within a day.",
            ),
            (
                "Who is driving the airport shuttle tonight?",
                "Tonight's driver is {full}, in the white van.",
                "thanks",
                "You're welcome. Pick-up is at 19:40.",
            ),
            (
                "we booked a car with driver for two days, the driver is called {p}",
                "I can see the booking, two days from nine to six.",
            ),
        ),
        (
            ("does {n} speak english", "The profile lists English and French."),
            ("where does {n} wait, arrivals or car park", "At arrivals, next to the information desk."),
            ("{n} was 20 min late but really friendly, so 4 out of 5", "Thanks, I've saved the rating."),
            ("can i tip {n} in the app", "Yes, up to three days after the ride."),
            (
                "{n} took the long way i think, 34 instead of 22",
                "I'll have the route checked. If it was a detour you get the difference back.",
            ),
            ("Can {n} make a short stop at a pharmacy on the way?", "Yes, up to ten minutes are free."),
            ("nobody is here, is {n} coming or not", "The car is four minutes away."),
            (
                "same time tomorrow with {n} please",
                "I've asked for the same driver, you'll get a confirmation tonight.",
            ),
        ),
    ),
    Scene(
        "helpdesk",
        "other",
        "en",
        (
            (
                "i sit next to {p} in accounts and we share a printer, both cant print since the update",
                "Thanks. The update changed the printer driver, I can walk you through it.",
            ),
            (
                "{p} from accounts can't log in since this morning, and I'm the contact for the team.",
                "Thanks for reporting it. I've opened a ticket.",
            ),
            (
                "whose ticket is 88",
                "Ticket 88 was opened by {full} in accounts: no access after the update.",
                "ok thats my team",
                "Good. I can work on it with you.",
            ),
        ),
        (
            ("{n} still sees the old version", "Then the update hasn't run there yet. A restart starts it."),
            ("does {n} need admin rights for that", "No, a normal account is enough."),
            ("reset it for {n} pls, <he|she> is on a call", "Done. The new link is valid for an hour."),
            ("ok it works for me now but not for {n}", "Then it's the profile, not the network. I'll rebuild it."),
            ("I've told {n} to restart twice, same result.", "Then please unplug the network cable for a minute."),
            ("can u give {n} the same rights as me", "That needs a yes from the head of the department."),
            (
                'the mail says "{n} has shared a folder with you" is that real or spam',
                "Check the sender. If it isn't from our own domain, delete it.",
            ),
            (
                "{n}'s laptop makes a noise like a hair dryer",
                "The fan is probably blocked. Bring it by, cleaning takes ten minutes.",
            ),
            (
                "tell me what to write to {n} so <he|she> stops clicking those links",
                "Try: \"If you weren't expecting the mail, don't click. Forward it to the help desk.\"",
            ),
        ),
    ),
    Scene(
        "gym",
        "other",
        "en",
        (
            (
                "i have a package of 10 sessions with {p}, used 4",
                "Right, six are left, valid until the end of the year.",
            ),
            (
                "My trainer {p} moved my session without asking.",
                "I'm sorry. I can move it back if the slot is still free.",
            ),
            (
                "Could you tell me who does the Thursday spin class?",
                "On Thursdays it's {full}, at half past six.",
                "good class, i was there last week",
                "Nice to hear. What can I do for you?",
            ),
        ),
        (
            ("is {n} free on saturday morning", "There is one slot at nine."),
            ("{n} said no weights for 2 weeks bc of my back", "Then I'll swap the weights for swimming in your plan."),
            ("can i get another trainer for one week while {n} is away", "Yes, any trainer can take over for a week."),
            ("sessions with {n} are great, just too early", "There are evening slots from October."),
            ("Does {n} also do nutrition plans?", "That is a separate course, on Mondays."),
            (
                "i was 5 min late and {n} had already started",
                "Sessions start on time, but you can join in up to ten minutes later.",
            ),
            ("how much is it for two people if my sister joins me and {n}", "A session for two is 45 instead of 30."),
            ("i want to cancel but i feel bad for {n}", "Don't worry, the package can be passed on to someone else."),
        ),
    ),
    Scene(
        "group",
        "other",
        "en",
        (
            (
                "we are 4 in the group project and {p} hasnt done anything yet",
                "That's annoying. Have a look at the rules for group work first, they name a contact.",
            ),
            (
                "My lab partner, {p}, and I have to hand in one report together.",
                "Fine. One file is enough, with both names on the cover.",
            ),
            (
                "who is in my group for the seminar",
                "You're in group 6 with {full} and two people who haven't registered yet.",
                "ok",
                "Do you need anything else for the seminar?",
            ),
        ),
        (
            ("can we hand it in without {n}", "Yes, but tell the lecturer before the deadline."),
            ("{n} wrote the intro and i did the rest", "Then state it like that in the list of contributions."),
            (
                "half the grade is the talk and {n} hates talking",
                "You can split it: one presents, the other answers questions.",
            ),
            (
                "Can the lecturer see that {n} never opened the document?",
                "The version history shows who edited, not who opened it.",
            ),
            (
                "slides 1 to 5 me, 6 to 9 {n}, who does the ending",
                "The person with the last part usually closes the talk.",
            ),
            ("{n} sent me a chapter that looks copied", "Run it through the similarity check before you hand it in."),
            (
                "asked {n}, asked again, nothing. and its due on thursday",
                "Then write to the lecturer today, with the dates of your messages.",
            ),
            ("is it snitching if i tell the tutor about {n}", "No. Stick to what was agreed and what is missing."),
        ),
    ),
    Scene(
        "tenant",
        "other",
        "en",
        (
            (
                "i rent out a room to a student, {p}, and the rent is two months late",
                "I'm sorry. The usual first step is a written reminder with a date.",
            ),
            (
                "My tenant, {p}, would like to paint the walls dark blue.",
                "That's allowed if they are returned to a neutral colour at the end.",
            ),
            (
                "which of my tenants has a lease that ends this year",
                "One: {full}, room 2, until 30 September.",
                "hm ok",
                "Would you like to renew it?",
            ),
        ),
        (
            (
                "{n} always pays by hand not by transfer, do i have to give a receipt",
                "Yes, the tenant can ask for one each time.",
            ),
            ("can i go in when {n} is not at home", "Only in an emergency, or if it was agreed."),
            ("{n} has been no trouble at all otherwise", "Good, that makes a talk easier."),
            ("What do I do with the things {n} leaves behind?", "Store them for a while and set a date in writing."),
            (
                "told {n} the rent goes up in january, 30 more",
                "It has to be in writing, with the reason, three months before.",
            ),
            (
                "{n} wants a new mattress, do i have to",
                "If the room is let furnished and the old one is worn out, yes.",
            ),
            (
                "should i give {n} a reference, nice person but always late with money",
                "Stick to facts: the dates, the condition of the room, the payments.",
            ),
            (
                "deposit was 600, i keep 80 for the door, the rest goes back to {n} right",
                "Right, with a short list of what the 80 were for.",
            ),
        ),
    ),
    Scene(
        "carer",
        "other",
        "en",
        (
            (
                "my mother has a carer from you, {p}, who comes every morning",
                "Yes, I can see the morning visits. How can I help?",
            ),
            (
                "Since January {p} has been looking after my father at home, through your service.",
                "Thank you. What would you like to change or ask?",
            ),
            (
                "who is coming to my mum this week",
                "This week it's {full}, every day at eight.",
                "ok good she knows <him|her>",
                "Good. Anything else for this week?",
            ),
        ),
        (
            (
                "she wont eat unless {n} is there",
                "I've added that to the care notes. Maybe the visit can move closer to lunch.",
            ),
            (
                "{n} stayed an hour longer yesterday, pls make sure thats paid",
                "Thank you. The extra hour is on the time sheet.",
            ),
            ("does {n} have a key or do i need to leave one", "There is a key in the safe at our office."),
            ("what do we do at christmas, is {n} off", "On the 25th and 26th a colleague comes at the same time."),
            (
                "Can {n} help with a trip to the dentist, or is that not included?",
                "It's included up to two hours a month.",
            ),
            (
                "{n} noticed a red mark on the heel and put cream on it, should a doctor look",
                "Yes, please. A red mark that stays can be a pressure sore.",
            ),
            ("we are so lucky with {n} honestly", "That's good to hear, I'll pass it on."),
            (
                "can i give {n} 50 for <his|her> birthday or is that not allowed",
                "Small gifts up to 25 are allowed, more has to be reported.",
            ),
        ),
    ),
    Scene(
        "rider",
        "other",
        "hi",
        (
            (
                "bhai kal jo delivery wala aaya tha, {p}, usne galat packet de diya",
                "Maaf kijiye. Packet wapas ho jayega, order number app mein dikhega.",
            ),
            (
                "order kaun la raha hai",
                "Aapka order {full} la <raha|rahi> hai, lagbhag 20 minute mein.",
                "ok",
                "Ji, aur kuch?",
            ),
            ("mera order {p} ke paas hai, app mein yahi naam dikha raha hai", "Ji, order raste mein hai."),
        ),
        (
            ("{n} phone nahi utha <raha|rahi>", "Paanch minute rukiye, shayad gaadi chala <raha|rahi> hai."),
            ("{n} ko bolo gate 2 pe aaye", "Message bhej diya hai."),
            ("maine {n} ko paise de diye hain, app mein abhi bhi unpaid hai", "Ek ghante mein update ho jayega."),
            ("{n} bol <raha|rahi> hai ki address galat hai", "App mein location pin ek baar check kar lijiye."),
            ("tip {n} ko milegi ya company ko", "Poori tip delivery partner ko milti hai."),
            (
                "agli baar bhi {n} ko hi bhejna, time pe <aata|aati> hai",
                "Request note kar li hai, guarantee nahi de sakte.",
            ),
            ("packet {n} se le liya, sab theek hai", "Bahut achha!"),
        ),
    ),
    Scene(
        "society",
        "other",
        "hi",
        (
            (
                "hamari society mein {p} maintenance ka kaam <dekhta|dekhti> hai, uske baare mein poochna tha",
                "Ji, poochiye.",
            ),
            (
                "society ka naya secretary kaun hai",
                "Naye secretary {full} hain, pichhle mahine se.",
                "achha theek hai",
                "Ji, aur kya jaanna hai?",
            ),
            (
                "flat 302 se bol raha hoon, {p} jo society ka kaam <dekhta|dekhti> hai usse baat ho sakti hai kya",
                "Office subah das se paanch tak khula hai. Main bhi madad kar sakta hoon.",
            ),
        ),
        (
            ("{n} se receipt kaise milegi", "Payment ke baad receipt app mein bhi aa jati hai."),
            ("paani ka bill {n} ko dena hai ya online", "Dono chalega, online mein receipt turant milti hai."),
            (
                "{n} ne bola tha lift monday tak theek ho jayegi, aaj friday hai",
                "Part ka order laga hua hai, do din aur lagenge.",
            ),
            (
                "meeting mein {n} nahi <tha|thi>, to decision kaise hua",
                "Paanch member kaafi hain, isliye decision valid hai.",
            ),
            (
                "{n} ji ko likhna hai ki parking mein light nahi hai, ek message bana do",
                '"Namaste {n} ji, parking mein light band hai. Kripya jald theek karwa dijiye."',
            ),
            ("sab {n} pe chhod diya hai humne, koi aur kuch karta hi nahi", "Agli meeting mein kaam baant sakte hain."),
            ("{n} ka number notice board pe hai kya", "Haan, gate ke paas wale board par."),
        ),
    ),
    Scene(
        "tuition",
        "other",
        "hi",
        (
            (
                "<mera beta|meri beti> {p} class 6 mein hai, maths mein thoda kamzor hai",
                "Koi baat nahi. Class 6 ke liye shaam ko do batch hain.",
            ),
            (
                "tuition ke liye naam likhwana hai, bachche ka naam {p} hai",
                "Ji, naam likh liya. Class aur subject bata dijiye.",
            ),
            (
                "kaunse bachche ki fees baaki hai mere account mein",
                "Ek fees baaki hai: {full}, class 6.",
                "haan theek hai",
                "Payment app se ho sakta hai.",
            ),
        ),
        (
            ("{n} ka homework kahan dikhega", "App mein Homework tab ke andar."),
            (
                "kal {n} school nahi <aayega|aayegi>, bukhar hai",
                "Theek hai, jaldi theek ho jaye. Notes app par mil jayenge.",
            ),
            (
                "{n} ko science pasand hai par maths se darr lagta hai",
                "Roz das minute ki practice se darr kam ho jata hai.",
            ),
            ("kya {n} ko extra class mil sakti hai", "Haan, Saturday ko gyarah baje."),
            (
                "teacher bolti hai {n} class mein baat bahut <karta|karti> hai",
                "Is umar mein aam baat hai, aage bithane se fark padta hai.",
            ),
            ("bus mein {n} ke liye seat hai kya", "Route 4 mein do seat khali hain."),
            ("{n} ke 62 number aaye hain, theek hai ya kam", "Class ka average 58 hai, to theek hai."),
        ),
    ),
    Scene(
        "office",
        "other",
        "hi",
        (
            (
                "mere team mein {p} hai, uski leave approve karni hai",
                "Leave tab mein request khol kar Approve dabaiye.",
            ),
            ("hi, {p} ne kal join kiya hai sales team mein, id card kab milega", "Photo upload hone ke do din baad."),
            (
                "meri team mein kiski leave pending hai",
                "Ek request pending hai: {full}, teen din.",
                "ok dekhta hoon",
                "Ji, zaroor.",
            ),
        ),
        (
            ("{n} ko friday off chahiye", "Friday ko do log pehle se chhutti par hain, phir bhi ho sakta hai."),
            ("{n} ka laptop abhi tak nahi aaya", "IT team ke hisaab se kal tak aa jayega."),
            ("agar {n} chhutti pe hai to client call kaun lega", "Calendar mein backup ka naam likha hota hai."),
            ("{n} ne mail kiya tha kya hr ko", "Mujhe mail nahi dikhte, HR se pooch lijiye."),
            ("salary slip {n} ko bhi bhej dena pls", "Slip sabko 1 tareekh ko apne aap milti hai."),
            (
                "mujhe lagta hai {n} job chhod <raha|rahi> hai, notice period kitna hai",
                "Do mahine, probation mein ek mahina.",
            ),
            ("{n} aur main dono wfh kar sakte hain kya same day", "Haan, agar team mein do log office mein hon."),
        ),
    ),
    Scene(
        "rail",
        "other",
        "hi",
        (
            ("<mere bhai|meri behen> {p} ka train ticket book karna hai", "Zaroor. Kahan se kahan, aur kis din?"),
            ("ticket me kitne log hain", "Do yatri hain: aap aur {full}.", "haan sahi hai", "Ji, kya badalna hai?"),
            (
                "main aur <mera|meri> dost {p} jaipur ja rahe hain, do ticket chahiye",
                "Jaipur ke liye subah aur raat, do train hain.",
            ),
        ),
        (
            ("{n} ko lower berth chahiye, ghutne mein dard hai", "Lower berth ki preference laga di hai."),
            ("{n} ka aadhaar nahi hai, passport chalega", "Haan, koi bhi photo ID chalegi."),
            (
                "agar {n} nahi <aaya|aayi> to refund milega",
                "Chart banne se pehle cancel karenge to haan, thoda charge kat kar.",
            ),
            ("seat 21 meri, 22 {n} ki", "Theek hai, dono saath mein hain."),
            (
                "{n} delhi se <chadhega|chadhegi>, boarding change kar sakte hain kya",
                "Haan, train chalne se 24 ghante pehle tak.",
            ),
            ("khaana sirf {n} ke liye, main ghar se la raha hoon", "Ek veg meal add kar diya hai."),
            (
                "station pe {n} ko lene kaun aayega ye bhi app mein likh sakte hain kya",
                "Nahi, par ticket share kar sakte hain.",
            ),
        ),
    ),
    Scene(
        "line",
        "self",
        "en",
        (
            (
                "hi my name is {p} and my internet is down since yesterday",
                "Hello {n}, sorry about that. I can see an outage in your area.",
            ),
            (
                "this is {p} from the third floor, the wifi in the building is gone again",
                "Thanks for letting me know. I'm checking the router in your building.",
            ),
            (
                "I'd like to cancel my contract, please.",
                "Of course. Whose name is it in?",
                "{p}",
                "Thank you, {n}. The notice period is one month.",
            ),
            ("im {p}, we spoke last week about the router", "Welcome back, {n}. I see the note from last week."),
        ),
        (
            (
                "the bill is addressed to the old tenant, it should say {n}",
                "I've changed it. The next bill comes with your name.",
            ),
            ("you can call me {n}, no need for the formal stuff", "Thank you, {n}."),
            (
                "technician should ask for {n} at the door, the bell doesnt have my name",
                "I've added that for the technician.",
            ),
            (
                "Could you put the new contract under {n} and not under my father's name?",
                "Yes. I need a copy of your ID for that.",
            ),
            (
                "i typed {n} in the form and it said invalid name lol",
                "Sorry! The form wants a first and a last name in two fields.",
            ),
            (
                "its {n} again, still nothing",
                "Hello {n}. The technician is still at the junction box, about an hour more.",
            ),
            ("ok thank you so much. {n}", "You're welcome, {n}."),
        ),
    ),
    Scene(
        "job",
        "self",
        "en",
        (
            (
                "i need a cover letter, my name is {p} and im applying for a job as a receptionist",
                "Happy to help. Tell me about your experience and why you like the place.",
            ),
            (
                "Could you check my CV? The heading says {full}, Dental Assistant.",
                "It looks clear. I would move your education below your work experience.",
            ),
            (
                "im {p}, 24, looking for my first real job. can u help with a cv",
                "Of course, {n}. Let's start with what you've done so far, small jobs count too.",
            ),
        ),
        (
            ("at the end just write kind regards {n}", "Done, the letter now ends that way."),
            (
                "do i write {n} or my full name at the top",
                "At the top the full name, in the greeting it doesn't matter.",
            ),
            (
                'make it sound less stiff, like "hi, i\'m {n} and i like people"',
                'How about: "I\'m {n}, and I enjoy making people feel welcome."',
            ),
            (
                'they answered!! "dear {n}, we would like to invite you" what do i wear',
                "Congratulations, {n}! Smart trousers or a skirt and a plain shirt are fine.",
            ),
            ("is it bad that {n} sounds like a nickname", "Not at all. It's your name and easy to remember."),
            (
                "how do i introduce myself on the phone, hello this is {n} or good morning my name is",
                'Both work. "Good morning, this is" and then your name sounds natural.',
            ),
            (
                "The interviewer kept calling me by the wrong name. How do I say politely that it's {n}?",
                'Smile and say it once, early: "It\'s {n}, by the way."',
            ),
        ),
    ),
    Scene(
        "portal",
        "self",
        "en",
        (
            (
                "good morning, {p} here. i have an appointment on tuesday and need to move it",
                "Good morning, {n}. There are free slots on Wednesday and Friday.",
            ),
            (
                "Hello, my name is {p} and I'm a new patient.",
                "Welcome, {n}. Please fill in the health form before your first visit.",
            ),
            (
                (
                    "im trying to register and it asks for first and last name, so {full}, is that right or the "
                    "other way round"
                ),
                "That's right, first name first.",
            ),
        ),
        (
            ("{n} is my first name, they always mix it up", "Thanks, I've checked it: the fields are correct now."),
            (
                "pls just call {n} in the waiting room, i dont like the whole name on the speaker",
                "Understood, I've added it to your file.",
            ),
            (
                "the reminder text says hello {n} but the date is wrong",
                "Sorry. The date in the portal counts: Tuesday at 10:15.",
            ),
            (
                "Is there a second {n} at your practice? I got somebody else's letter.",
                "I can't tell you about other patients, but please bring the letter back.",
            ),
            ("prescription is for me, {n}, not for my <wife|husband>", "Corrected. It can be picked up from noon."),
            (
                'doctor said "see you in march {n}" but there\'s nothing in the calendar',
                "I don't see one either. Shall I offer you three dates?",
            ),
            ("so {n}, tuesday, 10:15, correct?", "Correct, {n}. See you on Tuesday."),
        ),
    ),
    Scene(
        "dorm",
        "self",
        "en",
        (
            (
                "hey im {p}, moving into the dorm in september",
                "Hi {n}, welcome! You can pick up the key from the 1st, between nine and four.",
            ),
            (
                "My name is {p} and I've been given room 214.",
                "Hello {n}. Room 214 is on the second floor, facing the yard.",
            ),
            (
                "{p} here, room 214, the heater is making noises",
                "Hi {n}. Sometimes there is just air in it, I'll send the caretaker.",
            ),
        ),
        (
            ("on the door sign pls only {n}", "Sure, only the first name."),
            (
                'my roommate wrote "{n}\'s side" with tape on the floor, can i change rooms',
                "You can ask for a change once per semester. A talk with the floor tutor may be quicker.",
            ),
            ("key card says {n} but doesnt open", "It has to be activated at the office first."),
            (
                "somebody signed {n} on the cleaning list and it wasnt me",
                "I'll tell the floor tutor, and the entry is removed.",
            ),
            ("can friends stay over if they write guest of {n} in the book", "Yes, up to three nights a month."),
            (
                "Is my name on the letterbox already, or should I stick {n} on it myself?",
                "Please wait, the caretaker puts up printed signs in the first week.",
            ),
            (
                'the group chat is called "{n} and the others" now, i didnt do that lol',
                "It seems you've made friends already.",
            ),
        ),
    ),
    Scene(
        "order",
        "self",
        "en",
        (
            (
                "hi, order from last week, name is {p}, still not here",
                "Hello {n}. The parcel is at the depot and should arrive tomorrow.",
            ),
            (
                "Hello, {p} here. I'd like to return a pair of shoes.",
                "Hello {n}. You have 30 days, and the return is free.",
            ),
            (
                "i need help with an order please",
                "Sure. What name is it under?",
                "{p}",
                "Thanks, {n}, I found it. It was sent on Monday.",
            ),
        ),
        (
            (
                "the label only says {n}, no surname, is that why it got lost",
                "Quite possibly. I've added the full name for the next delivery.",
            ),
            ("write {n} on the parcel, my flatmate opens everything", "I've added it to the label."),
            ("refund to the card in the name of {n} pls", "It always goes back to the card you paid with."),
            (
                "my account says welcome back {n} but shows someone elses orders",
                "Please log out and in again. If it stays, I'll have it checked.",
            ),
            (
                "This is {n} again. The courier was here but left nothing.",
                "Hello {n}. I've asked the courier for an explanation.",
            ),
            ('can the gift card say "from {n}" and nothing else', "Yes, that's how it will be printed."),
            ("cheers, {n}", "Have a nice day, {n}."),
        ),
    ),
    Scene(
        "join",
        "self",
        "en",
        (
            ("hi i want to join the walking group, im {p}", "Hi {n}, you're welcome to! We meet on Sundays at ten."),
            (
                "My name is {p} and I'd like to help at the animal shelter.",
                "Thank you, {n}. New helpers start with a two-hour introduction.",
            ),
            (
                "can u add me to the list for saturday",
                "Of course. What name shall I write down?",
                "{p}",
                "Done, {n}, you're on the list for Saturday.",
            ),
        ),
        (
            ("is there already a {n} in the group", "Not at the moment, you're the first."),
            ("for the name tag {n} is enough", "Good, short names are easier to read."),
            ("if someone asks, {n} is bringing the coffee", "Good timing, coffee was still open on the list."),
            ("put me down as {n} plus one", "Done, two places."),
            ("Please tell the others that {n} will be ten minutes late.", "I've posted it in the group."),
            ("so the list is now me ({n}), the two sisters and the man with the dog?", "Yes, four people so far."),
            ("somebody wrote {n} with two dots over the letters haha", "I've corrected the list."),
        ),
    ),
    Scene(
        "text",
        "self",
        "en",
        (
            (
                "help me write a short bio for our website. im {p}, i teach piano",
                "Gladly, {n}. Tell me how long you've been teaching and who your students are.",
            ),
            (
                "Could you help with a speech for my sister's wedding? I'm {p}, the bride's <brother|sister>.",
                "With pleasure, {n}. Two or three small stories work best.",
            ),
            (
                "i need a nice text to invite the neighbours to my birthday, from {p}",
                'Here is a start: "Dear neighbours, I\'m turning a year older and would love to see you."',
            ),
        ),
        (
            ("can it start with {n} instead of i", "Yes, then it reads as if someone else wrote it."),
            ('sign it "big hug, {n}"', "Done."),
            (
                "third person pls: {n} was born in a small town and so on",
                'Here is a start: "{n} grew up in a small town and has been around music ever since."',
            ),
            ("no one calls me by the full name, its always {n}", "Then I'll use the short form everywhere."),
            (
                'my mum read it and said "thats not {n} at all", too formal',
                "Then let's use shorter sentences and one joke.",
            ),
            ('Is "{n} and family" all right at the bottom?', "Yes, that's friendly and clear."),
            (
                'everyone makes the joke "{n} by name, {n} by nature", should i put it in or is it cheesy',
                "A little cheesy, but it breaks the ice.",
            ),
        ),
    ),
    Scene(
        "flight",
        "self",
        "en",
        (
            ("my ticket has a typo in the last name, im {p}", "Thank you, {n}. Small typos can be corrected for free."),
            (
                "Good afternoon. My name is {p} and I need to change a flight.",
                "Good afternoon, {n}. You can change it until two hours before departure.",
            ),
            (
                "whats the name on my booking",
                "The booking is in the name of {full}.",
                "ok good thats right",
                "Can I help with anything else?",
            ),
        ),
        (
            (
                "passport has a middle name but the ticket only says {n}, problem?",
                "No, the first and the last name are enough.",
            ),
            ("can someone hold a sign with {n} on it at arrivals", "Yes, the transfer driver will have one."),
            ("the hotel found a booking for {n} but with the wrong dates", "I've sent the hotel the right dates."),
            ("seat 14c is {n}, thats me, and 14d is my mum", "Thanks, both seats are confirmed."),
            (
                "Should it be {n} or the full name on the luggage tag?",
                "The family name and a phone number are the most useful.",
            ),
            (
                'they announced "passenger {n} to gate 9" and i was in the toilet, missed it',
                "I'm sorry. The next flight has seats, let me look at the fee.",
            ),
            ("its under {n}, not under miss or mr or whatever", "Got it, no title."),
        ),
    ),
    Scene(
        "practice",
        "self",
        "en",
        (
            (
                "i want to practise english for my exam, my name is {p}",
                "Nice to meet you, {n}. We can start with small talk.",
            ),
            (
                "hi teacher i am {p}, i work in hotel and need better english",
                "Hello {n}! Let's practise sentences you need at the front desk.",
            ),
            (
                "Let's do a role play: you're the receptionist and I'm {p}, a guest.",
                "Good evening and welcome, {n}. Do you have a reservation?",
            ),
        ),
        (
            (
                'is it correct: "my name is {n} and i am coming from a small village"',
                'Almost. Say "I come from a small village".',
            ),
            (
                "how do you say it, im called {n} or they call me {n}",
                '"I\'m called" is fine, but "my name is" sounds most natural.',
            ),
            ('"{n} have two brothers" or "{n} has two brothers"', 'The second one: he, she and it take "has".'),
            ("ask me questions and use my name so i get used to it", "All right, {n}: what did you do last weekend?"),
            (
                "in my exam the teacher said {n} speaks too fast",
                "Then let's practise short pauses after each sentence.",
            ),
            (
                "Please correct this: Dear Sir, I am {n} and I am write because of the room.",
                '"Dear Sir or Madam, my name is {n} and I am writing about the room."',
            ),
            (
                "can u say it slowly, how would an english person say {n}",
                "Just as it's written, with the stress on the first part.",
            ),
        ),
    ),
    Scene(
        "account",
        "self",
        "en",
        (
            ("my account shows {full}, can i shorten that", "Yes, the display name can be changed once a month."),
            ("hello, {p}, member since 2019. i cant get into my account", "Hello {n}. I can send you a new link."),
            (
                "Hi, I'm {p}. Somebody seems to have used my account.",
                "I'm sorry, {n}. Please change your password first.",
            ),
        ),
        (
            (
                'the app greets me with "good morning {n}" at 11 pm',
                "Your time zone is probably wrong. You'll find it under Settings.",
            ),
            ("just {n} is fine, no last name", "Changed."),
            ("can two people be called {n} on here", "Yes, display names don't have to be unique."),
            (
                "my sister logged in as {n} and bought 3 films",
                "You can cancel films you haven't started within 14 days.",
            ),
            (
                "I've typed {n} with a capital letter and without. Neither works.",
                "Then it's the password, not the name.",
            ),
            ("did someone else use the name {n} this week", "There was one login from a new device on Wednesday."),
            ('who is "{n} (2)" in the family list, is that me twice', "Yes, a second profile. You can delete it."),
        ),
    ),
    Scene(
        "kyc",
        "self",
        "hi",
        (
            ("mera naam {p} hai, kyc update karna hai", "Namaste {n} ji. Aadhaar aur ek photo chahiye."),
            (
                "hello main {p} bol <raha|rahi> hoon, mera atm card nahi aaya",
                "Namaste {n} ji. Card pichhle hafte bheja gaya tha.",
            ),
            (
                "account kiske naam pe hai ye batao",
                "Ye account {full} ke naam par hai.",
                "haan wahi main hoon",
                "Dhanyavaad. Kya madad chahiye?",
            ),
        ),
        (
            ("main {n} hi hoon, otp bhi aa gaya", "Theek hai. OTP kisi ko mat bataiye, mujhe bhi nahi."),
            ("passbook pe sirf {n} likha hai, surname nahi", "Branch mein ID dikha kar theek ho jayega."),
            ("{n} naam se do account kyun dikh rahe hain", "Ek savings hai aur ek purana joint account."),
            ("card pe {n} likhwana hai bas", "Card par poora naam zaroori hai."),
            (
                'sms aata hai "dear {n}, your kyc is pending", asli hai ya fraud',
                "Link par click mat kijiye. Bank SMS mein link nahi bhejta.",
            ),
            ("Namaste, {n} here, kal bhi message kiya tha.", "Ji {n} ji, aapki request number 2 par hai."),
            ("nominee mein mummy ka naam aur account holder {n}, sahi hai na", "Ji, bilkul sahi."),
        ),
    ),
    Scene(
        "exam",
        "self",
        "hi",
        (
            ("exam form bharna hai, naam {p}", "Theek hai {n}, form ka pehla page khol lijiye."),
            (
                "namaste, main {p}, class 12 mein hoon, admit card nahi mila",
                "Namaste {n}. Admit card das tareekh se download hoga.",
            ),
            (
                "form mein kya naam dikh raha hai mera",
                "Form mein {full} likha hai.",
                "ok sahi hai",
                "Ab photo aur sign upload kijiye.",
            ),
        ),
        (
            ("admit card pe {n} ki spelling galat hai", "Correction window 5 din khuli hai, wahan theek kar lijiye."),
            ("{n} aur papa ka naam dono sahi chahiye certificate pe", "Submit karne se pehle preview dekh lijiye."),
            ("sir {n} bol <raha|rahi> hoon, link nahi khul raha", "Site par load hai, raat ko try kijiye."),
            ("photo ke neeche {n} likhna hai ya sign karna hai", "Sirf sign, naam likhne ki zaroorat nahi."),
            (
                "list mein {n} do baar hai, main kaunsa hoon pata nahi",
                "Roll number se dekhiye, naam ek jaise ho sakte hain.",
            ),
            (
                "school mein sab {n} bolte hain, form mein poora naam likhun?",
                "Haan, form mein poora naam hi likhna hai.",
            ),
            ("result aaye to {n} ko pehle batana", "Zaroor {n}, result aate hi message milega."),
        ),
    ),
)

# nobody is called that here: the same words, used as words
WORD_PHRASES: tuple[tuple[str, ...], ...] = (
    (
        'What does the policy mean by "precious metals"?',
        "Gold, silver, platinum and palladium in any form, including coins and bars.",
    ),
    (
        "can i send precious stones by normal post",
        "Not by normal post. Use the Precious Items service, it is insured up to 2,000.",
    ),
    (
        "Which page has the Victory Day opening hours?",
        "Page 2, under Public Holidays. On Victory Day the museum opens at noon.",
    ),
    (
        "what does a victory by default mean in the league rules",
        "The other team didn't show up within 15 minutes, so the match counts as 3:0.",
    ),
    (
        "Does the arbitrator have to decide in favour of one side?",
        'No. The rules allow a split decision, see "Outcome" on page 9.',
        "and who pays then",
        "Each side pays half.",
    ),
    (
        "the landlord did us a favour and waited with the rent, is that binding for next month",
        "No. A favour once doesn't change the lease, unless it was put in writing.",
    ),
    (
        'the pack says "wholegrain goodness", is that a legal term',
        "No, it's advertising. The list of ingredients tells you how much whole grain is in it.",
    ),
    (
        "Is there a mercy rule in junior football?",
        'Yes. Under "Mercy Rule", a match ends early when one side leads by ten goals.',
    ),
    (
        "How deep do I sow Morning Glory seeds?",
        "About one centimetre, after soaking them overnight.",
        "and full sun?",
        "Yes, at least six hours a day.",
    ),
    (
        "do you still have the Garden Delight bouquet",
        "Yes, in two sizes. Orders before noon arrive the next day.",
        "the big one then",
        "Added to your basket.",
    ),
    ("is marvellous written with one l or two", "Two in British English, one in American English."),
    (
        "Where can I find the Progress Report template?",
        "In Forms, under Reporting. The Progress Report is due every quarter.",
    ),
    (
        "progress bar is stuck at 99% since an hour",
        "Close the window and open it again. The upload continues in the background.",
        "worked, progress is at 100 now",
        "Good.",
    ),
    (
        'the policy talks about an "innocent party", who is that',
        "The side that did not break the contract. The innocent party may end it without paying a fee.",
    ),
    ("How much memory does the app need?", "At least 4 GB of memory and 600 MB of free storage."),
    (
        "what happens at a memory clinic",
        "Doctors test attention and memory, usually with short tasks and questions. You need a referral.",
        "how long does it take",
        "About ninety minutes.",
    ),
    ("is there a knowledge base for the new system", "Yes, the Knowledge Base is linked in the footer of every page."),
    (
        'What do I commit to when I sign "to the best of my knowledge"?',
        ("You state that you haven't left anything out on purpose. You aren't liable for things you couldn't know."),
    ),
    (
        "any clever storage ideas for a tiny bathroom",
        "Hooks behind the door, a shelf above the frame and a slim cart next to the sink.",
    ),
    (
        "When does the Talent Programme open for applications?",
        "On 1 February. The Talent Programme takes twenty people a year.",
    ),
    (
        "do u need talent to learn drawing or is it practice",
        "Mostly practice. Talent helps at the start, but daily sketches matter more.",
    ),
    (
        "What is legal privilege?",
        (
            "It protects what a client and a lawyer say to each other. Privilege can be lost if you share "
            "the letter with others."
        ),
    ),
    ("my card says Privilege Club, what do i get", "Free delivery, a birthday voucher and early access to sales."),
    (
        "glasses cost me a small fortune, does the dental and optical plan pay",
        "Up to 150 every two years, with the original invoice.",
    ),
    (
        'What does "deprivation of liberty" mean in the care home policy?',
        (
            "It means a person is under constant supervision and is not free to leave. The home needs an "
            "approval for that."
        ),
    ),
    (
        "i took the liberty of moving the meeting to 3, is the room free then",
        "Yes, the room is free from three to five.",
    ),
    ("does lavender prosper in shade", "No, it needs full sun and dry soil. Try ferns or hostas instead."),
    (
        "Which value comes after Courage in the staff handbook?",
        "The five values are Respect, Courage, Care, Honesty and Openness, so Care comes next.",
    ),
    (
        "it takes courage to give feedback to your boss, any tips",
        "Pick a calm moment, name one example and say what you would like instead.",
    ),
    ("i wonder whether the pool is open on public holidays", "It is, from nine to five, but the sauna stays closed."),
    ("Is the Winter Wonder Market open every day?", "Every day except 24 and 25 December, from eleven to eight."),
    (
        'the notice board says "divine service at 10", is that the same as mass',
        "Not quite. Divine service is the general word, mass is one form of it.",
    ),
    (
        "Can a charity claim back tax on donations?",
        'Yes, if the donor signs a declaration. See "Charity Tax Relief" in the guide.',
        "is there a minimum",
        "No minimum.",
    ),
    (
        "need a receipt from the charity shop for my tax return",
        "Ask at the till, the charity can print one with its registration number.",
    ),
    (
        "What purity does the lab need for the sample?",
        'At least 98%. The table "Purity and Storage" on page 5 lists the exceptions.',
    ),
    (
        "Is the Destiny Cruise refundable?",
        "Until 30 days before departure you get 80% back. After that only the port taxes.",
    ),
    (
        "found old coins with a metal detector, is that treasure, do i have to report it",
        'Yes, within 14 days. The section "Treasure and Finds" explains what counts.',
    ),
    (
        "best week for cherry blossom photos",
        "Usually the first week of April. Early morning light is softer and the park is empty.",
    ),
    ("Our Blossom Package includes breakfast, right?", "Yes, breakfast and a late check-out. Dinner is extra."),
    (
        "Is written testimony accepted in a small claims hearing?",
        "Yes, if it is signed and dated. The judge can still ask questions about it.",
    ),
    (
        "is a brilliant cut worth more than an oval one",
        "Usually a little, because more of the stone is lost when a brilliant is cut.",
    ),
    (
        "past perfect or simple past: when i arrived the train (leave)",
        'Past perfect: "When I arrived, the train had left."',
    ),
    (
        "Does the item have to be in perfect condition for a return?",
        "No, but it must be complete and unworn. Opened boxes are fine.",
    ),
    (
        "What counts as Evidence of Income?",
        ("Three payslips, a tax assessment or a letter from the employer. Bank statements alone are not enough."),
    ),
    (
        "how long do i keep evidence of the damage",
        "Until the claim is closed, better two years. Photos count as evidence too.",
    ),
    (
        'do people still say "i admire your patience" or is it old fashioned',
        "It's still common, in letters and in speech.",
    ),
    (
        'the manual says "obvious defects must be reported at once", what is obvious',
        "Anything you can see without tools: cracks, dents, missing parts.",
    ),
    (
        'What does "decent home" mean in the housing standard?',
        "It is warm, weatherproof and has a reasonably modern kitchen and bathroom.",
    ),
    ("whats a decent internet speed for two people working from home", "About 50 Mbit/s down and 10 up is plenty."),
    (
        "what does rejoice mean in an old wedding text",
        'To be very glad. "Rejoice with us" is simply an invitation to celebrate.',
    ),
    ("is heather honey ok for a toddler", "From the first birthday on, yes. Never for babies under one year."),
    (
        "Is the Ivy Room big enough for 40 people?",
        "Yes, the Ivy Room seats 48. The projector has to be booked separately.",
        "ok book it for friday",
        "Friday from nine to noon is reserved.",
    ),
    (
        "got a rash from poison ivy, what helps",
        "Wash the skin with soap right away, then cool it. See a doctor if it spreads to the face.",
    ),
    ("How long is the Holly Trail?", "The Holly Trail is 6 km with two steep parts. Allow two hours."),
    (
        "How does an iris scan at the airport work?",
        "A camera takes a picture of the pattern in your iris and compares it with the passport chip.",
    ),
    (
        "does violet light from the nail lamp harm the skin",
        "The dose is small, but gloves with open tips are a cheap protection.",
    ),
    (
        "olive oil is past the best before date, throw it away?",
        "Smell it first. Olive oil that isn't rancid can be used for months.",
    ),
    ("Which menu has the olive bread?", "The lunch menu, under Starters. It contains gluten and may contain nuts."),
    (
        "my basil dies every time, what am i doing wrong",
        "Supermarket pots are too crowded. Split the basil into three pots and water it from below.",
    ),
    (
        "When does the Poppy Appeal collection start?",
        "At the end of October. Volunteers get a tin and a badge at the front desk.",
    ),
    (
        "Is witch hazel safe on a burn?",
        "Not on open skin. Cool the burn with water first, and ask a pharmacist about creams.",
    ),
    ("Which ward is for children?", "Willow Ward on the second floor. Visiting hours are from two to seven."),
    (
        "can i plant a willow 3 metres from the house",
        "Better not. A willow needs at least ten metres because of the roots.",
    ),
    (
        "What does Crystal Support include?",
        "Phone help around the clock and a reply within one hour. The Basic level answers within a day.",
    ),
    (
        "the liquid crystal display has a crack, is that covered",
        "Only with the Screen Add-on. The normal warranty covers faults, not breakage.",
    ),
    ("why was i charged one penny", "It's a test payment to check the card. The penny is returned within three days."),
    (
        "What is a round robin draw?",
        "Every team plays every other team once. With six teams that makes fifteen matches.",
    ),
    (
        "the raffle drew 300 people, do we need a licence next time",
        "Yes, from 250 tickets on. The form is under Events and Licences.",
    ),
    (
        "how do i change the chuck on a cordless drill",
        "Open the jaws, take out the screw inside, then turn the chuck to the left.",
    ),
    (
        "Is Art a compulsory subject in year 9?",
        "No. In year 9 pupils choose two out of Art, Music, Drama and Technology.",
    ),
    (
        'what does "state of the art" mean in a contract, sounds vague',
        "It means the usual technical standard on the day of delivery. A list of features would be safer.",
    ),
    (
        "theres a nick in the cable, can i still use it",
        "No. Unplug it and replace the cable, even a small nick can cause a shock.",
    ),
    (
        "does the policy pay if thieves rob the van at night",
        'Only if it was locked and parked in a closed yard. See "Overnight Cover".',
    ),
    (
        "Does every kettle in the office need a PAT test?",
        "Yes, every two years. The PAT label on the plug shows the date of the last test.",
    ),
    (
        "how long do i have to sue for unpaid wages",
        "In most cases three months from the missed payday. Try a written reminder before you sue.",
    ),
    (
        "Can I skip a payment on my loan?",
        "Once a year, with the Skip-a-Month option. Interest is still added for that month.",
    ),
    (
        "do i need a permit for a skip on the road",
        "Yes, from the council. A skip on your own drive needs none.",
        "how long is the permit valid",
        "Two weeks.",
    ),
    (
        "What is the Buddy Scheme?",
        "Each new employee is paired with a colleague for eight weeks. The buddy isn't a supervisor.",
    ),
    (
        "are kids allowed to wade in the fountain",
        "No, the park rules forbid it. There is a splash area by the playground.",
    ),
    (
        "the lance of my pressure washer drips",
        "The seal ring is worn. A new one costs little and sits where the lance meets the grip.",
    ),
    (
        "What are Bonus Miles and when do they expire?",
        "You earn them on top of normal miles. Bonus Miles expire after 24 months.",
    ),
    (
        "how many miles can i claim for business trips",
        "As many as you can show in a log. Note the date, the route and the miles.",
    ),
    ("in which order do ranks go, duke, earl, baron..", "Duke, marquess, earl, viscount, baron."),
    ("What average do I need for the Dean's List?", "3.7 or higher in both semesters, with no failed course."),
    (
        "who signs the late registration, the dean or the registrar",
        "The registrar. The dean only signs exceptions after week four.",
    ),
    (
        "how tight should a guy rope be",
        "Tight enough that the fabric has no folds. Loosen each guy rope a little when it rains.",
    ),
    (
        "the guy at the door wanted to see my ticket twice, is that normal",
        "Yes. The staff check it once at the entrance and once at the seats.",
    ),
    (
        "the car jack sinks after a minute, is it broken",
        "Probably low on oil. Never go under a car that only stands on a jack.",
    ),
    ("What should I wear for a chest X-ray?", "Anything without metal. The X-Ray Department gives you a gown."),
    (
        "a single ray of light comes through the blinds and hits my screen, any fix",
        "Turn the screen by a quarter or use a matt film.",
    ),
    ("is sandy soil ok for blueberries", "Yes, if you mix in acidic compost. Sandy ground dries fast, so water often."),
    ("does ginger help against sea sickness", "For many people, yes. Take ginger half an hour before the trip."),
    (
        "what can i use instead of sherry vinegar",
        "Red wine vinegar with a pinch of sugar comes close to sherry vinegar.",
    ),
    (
        "stepped on a rusty nail, do i need a shot",
        ("See a doctor today. If your last tetanus shot is more than five years old, you may need a new one."),
    ),
    (
        "the rental car got really dusty, is there a cleaning fee",
        "Normal dust is fine. The fee is for stains, sand and pet hair.",
    ),
    (
        "Who gets the Winter Fuel Payment?",
        (
            "Households with someone above pension age on the qualifying date. The payment comes in November "
            "or December."
        ),
    ),
    (
        "when does the winter timetable start",
        "On the second Sunday in December. Ferries run every two hours in winter.",
    ),
    (
        "Is hail part of Storm Damage?",
        'Yes. Under "Storm Damage" the policy lists wind, hail and falling trees.',
        "and flooding",
        "No, flooding needs its own cover.",
    ),
    (
        "how do i make a shed storm proof",
        "Anchor it to the ground at four points and fix the roof with screws instead of nails.",
    ),
    (
        "do i need a licence to fish in the river",
        "Yes, a day ticket is enough. The river section behind the dam is closed until June.",
    ),
    (
        "River View rooms, are they quieter than the others",
        "Yes, they face away from the road. A River View room costs 15 more a night.",
    ),
    (
        "what does a mason charge per day",
        "Often between 200 and 350, plus material. Ask for a fixed price if the job is clear.",
    ),
    (
        "Which works count as Major Works under the lease?",
        (
            "Anything above 250 for each flat, for example the roof or the lift. For Major Works the owner "
            "must consult you first."
        ),
    ),
    (
        "is it a major or a minor injury if someone breaks a finger",
        "A minor one in the accident book, unless the person is off work for more than seven days.",
    ),
    (
        "voucher says Serenity Spa Day, is lunch included",
        "Yes, lunch, a robe and one treatment. The Serenity voucher is valid for a year.",
    ),
    (
        "does the new fence have to be in harmony with the street",
        "Yes, the building code says colour and height should match the neighbours'.",
    ),
    ("What speed do I get with Harmony Broadband?", "Up to 100 Mbit/s. Harmony Broadband has no minimum term."),
    ("do i need special shoes for a clay court", "Yes, with a herringbone sole. Normal trainers damage the clay."),
    (
        "old clay pipes under the house, are they a risk",
        "Only if they leak. A camera inspection shows cracks in the clay.",
    ),
    ("is cash back the same as a refund", "No. A refund returns the price, cash back is a bonus after the purchase."),
    ("Where do I find the Petty Cash form?", "In Finance, under Forms. Petty Cash covers purchases up to 50."),
    (
        "What is inside the Herb Garden Kit?",
        "Three pots, soil and seeds for thyme, chives and parsley.",
        "which herb grows fastest",
        "Chives, in about two weeks.",
    ),
    ("whats the max weight for hand luggage", "8 kg for one bag. The max size is 55 x 40 x 20 cm."),
    ("Max. Load 300 kg, does that include the pallet", "Yes, the sign counts everything on the shelf."),
    (
        "can we have a christian burial in a council cemetery",
        "Yes. The council only rents the plot, the service is up to the family.",
    ),
    (
        "if both teams have the same points who is the victor",
        "The team with more goals away from home. If that is equal too, there is a play-off.",
    ),
    (
        "do i need a licence for a cherry picker",
        (
            "You need a training card for the platform type. A cherry picker on a truck also needs the right "
            "driving licence."
        ),
    ),
    ("cherry tomatoes split on the plant, why", "Too much water at once. Water a little every day."),
    (
        "how much apple juice is ok for a toddler",
        "Half a cup a day at most, better mixed with water. A whole apple is healthier.",
    ),
    ("Does the apple pie contain nuts?", "It has almonds in the crust. The allergen list is at the counter."),
    (
        'dress code says "jewel tones", what is that',
        "Strong colours like deep green, dark red and royal blue. Pastels are not meant.",
    ),
    ("does jasmine tea have caffeine", "Yes, about half as much as coffee. The jasmine flowers themselves have none."),
    (
        "What does the Jasmine Suite cost for two nights?",
        "340 with breakfast. The Jasmine Suite has a balcony and a bath.",
    ),
    (
        "how many hours of sunshine does the balcony need for tomatoes",
        "Six or more. With less sunshine try salad or spinach.",
    ),
    (
        "Is the Sunshine Saver ticket valid on weekends?",
        "Only on weekdays after nine. On weekends you need the Day Ticket.",
    ),
    (
        "resting heart rate of 88, is that high",
        "It's within the normal range of 60 to 100. A heart rate that stays above 100 should be checked.",
    ),
    (
        "What is the Heart Failure Clinic?",
        ("A service for people whose heart pumps too weakly. Nurses check weight, blood pressure and medicines."),
    ),
    (
        "why is zero called love in tennis",
        'Nobody is sure. One idea is that it comes from playing "for love", so without money.',
    ),
    (
        'is "with love from all of us" too much for a card to a colleague',
        'It\'s fine for a farewell. "With best wishes" is a bit more neutral.',
    ),
    (
        "What does the doctor see in an Echo?",
        "An Echo is an ultrasound of the heart. It shows the valves and how well the heart pumps.",
    ),
    (
        "echo in every online meeting, whose fault is it",
        "Usually the person with speakers instead of headphones. Mute one by one until the echo stops.",
    ),
    (
        "How long do I bake a rainbow trout?",
        "About 20 minutes at 180 degrees. The rainbow trout is done when the eyes turn white.",
    ),
    (
        "which age group is in the Rainbow Room",
        "Children from two to three. The Rainbow Room opens at half past seven.",
    ),
    (
        "do i get paid if the office closes for snow",
        "Yes. The handbook says snow days count as working days if the office closes.",
    ),
    (
        "Are snow chains included with the rental car?",
        "No, they cost 5 a day. In the mountains snow chains are required from November.",
    ),
    ("is lily of the valley poisonous for dogs", "Yes, every part of it. Call a vet right away if your dog ate some."),
    (
        "my peace lily has brown tips",
        ("The air is too dry or the water has too much lime. A lily likes a bright place without direct sun."),
    ),
    (
        "does a jade roller do anything for the skin",
        "It feels cool and reduces swelling for a short time. There is no proof for more.",
    ),
    (
        "How do I reach Jade Level?",
        "With 40 nights in one year. Jade Level includes late check-out and free breakfast.",
    ),
    (
        "jammed my pinky in the door, it is blue",
        "Cool it and keep it up. If you can't bend the pinky tomorrow, have it X-rayed.",
    ),
    (
        "there is a small dimple in the paint after drying",
        "That is a crater from dust or oil. Sand it lightly and paint again.",
    ),
    (
        "may i leave twinkle lights on overnight",
        "LED ones, yes, if they carry a safety mark. Older twinkle lights get warm, so switch them off.",
    ),
    ("ghar mein roshni ke liye kaunsa colour temperature achha hai", "Bedroom ke liye 2700K, kitchen ke liye 4000K."),
    (
        "nominee badal sakte hain kya policy mein",
        "Haan, app mein Nominee tab se kabhi bhi.",
        "kitne din lagte hain",
        "Do se teen din.",
    ),
    (
        "room freshener ki khushboo se sar dard hota hai",
        "Bina fragrance wala lijiye aur khidki thodi der khuli rakhiye.",
    ),
    ("payal ka size kaise naapte hain", "Dhaage se takhna naapiye aur ek centimetre jodiye."),
    ("kajal ka daag kapde se kaise jayega", "Thoda sa coconut oil lagaiye, phir dish soap se dho dijiye."),
    (
        "diwali pe mandir mein aarti ka time kya hai",
        "Shaam saat baje. Diwali par bheed hoti hai, aadha ghanta pehle aaiye.",
    ),
    (
        "pooja ke liye office mein chhutti milti hai kya",
        "Festival List mein jo din hain unke liye haan. Baaki dinon ke liye casual leave lijiye.",
    ),
    (
        "sona girvi rakh ke loan lena sahi hai kya",
        "Byaaj personal loan se kam hota hai. Par time pe na chukane par bank sona bech sakta hai.",
    ),
    (
        "quiet hours mein shanti rakhne ka rule kahan likha hai",
        "Society Rules ke page 4 par, raat das se subah chhe baje tak.",
    ),
    (
        "suraj ki roshni se solar panel kitni bijli banata hai",
        "Ek kilowatt ka panel din mein lagbhag 4 unit banata hai.",
    ),
    (
        "kavita aur kahani mein kya farak hai",
        "Kavita mein lay aur kam shabd hote hain, kahani mein ghatna aur kirdaar.",
    ),
    ("passport photo mein muskan allowed hai", "Nahi, chehra seedha aur munh band hona chahiye."),
    (
        "is app pe vishwas kar sakte hain kya",
        "Developer ka naam, reviews aur permissions dekh lijiye. Bank details kabhi mat dijiye.",
    ),
    ("subah ki pehli kiran dekhne ke liye kahan jayein", "Lake ke east side par, suraj 6:10 ke aas paas nikalta hai."),
    ("naya ghar lene ka sapna hai, down payment kitna chahiye", "Aam taur par 20 percent, baaki loan se."),
    (
        "himmat chahiye public speaking ke liye, koi tip",
        "Pehle do logon ke saamne boliye, phir paanch. Himmat practice se aati hai.",
    ),
    ("khushi ke mauke pe card mein kya likhun", '"Aapki khushi mein hum bhi shaamil hain" achha rahega.'),
    ("kamal ka phool ghar ke tub mein ug sakta hai", "Haan, bade tub mein, roz chhe ghante dhoop ke saath."),
    (
        "prem patra ka format hota hai kya ya kuch bhi likh do",
        "Koi format nahi. Apne shabdon mein chhota aur seedha likhiye.",
    ),
    ("is hafte refund aane ki asha kar sakta hoon kya", "Haan, paise wapas aane mein paanch se saat din lagte hain."),
)

# questions about documents: headings, defined terms, abbreviations, roles
DOCUMENT_PHRASES: tuple[tuple[str, ...], ...] = (
    (
        "Who counts as the Account Holder?",
        ('The person whose name is on the contract. Under "Definitions", an Additional User is not an Account Holder.'),
    ),
    (
        'What does "reasonable wear and tear" mean in the lease?',
        ("Small marks from normal use, such as faded paint or worn carpet. Damage from accidents is not included."),
    ),
    (
        "Summarise section 4 of the staff handbook.",
        ('Section 4, "Working Hours", says the core time is ten to three. Breaks are not counted as working time.'),
        "does that apply to part timers",
        "Yes, but the core time is shorter for them.",
    ),
    (
        "what does PPE stand for in the safety manual",
        "Personal Protective Equipment. The Employer has to provide it free of charge.",
    ),
    (
        "can older adults take the vaccine together with the flu shot",
        "Yes. The leaflet says older adults can have both on the same day, in different arms.",
    ),
    (
        "Is the Tenant or the Landlord responsible for the boiler?",
        "The Landlord, according to clause 11. The Tenant must report faults without delay.",
    ),
    (
        "i cant find the part about late payment",
        'It\'s under "Charges and Interest" on page 6. After 14 days, interest of 4% a year is added.',
    ),
    (
        "What is the deadline for filing a tax return?",
        ('31 July for most people. The guide says "taxpayers with an adviser" have until the end of February.'),
    ),
    (
        'Does the document define "Confidential Information"?',
        ("Yes, in clause 1.3: any information that is marked as confidential or would reasonably be seen as such."),
    ),
    (
        "who may open the server room",
        ("Only the System Administrator and the Security Officer. Visitors must be accompanied at all times."),
    ),
    (
        "What should a pregnant employee tell the company, and when?",
        "The handbook asks for a written note as soon as possible, so that a Risk Assessment can be done.",
    ),
    (
        "is GDPR mentioned anywhere in this policy",
        "Yes, on pages 2 and 7. Page 7 lists the rights of the Data Subject.",
    ),
    (
        "What are the side effects listed for this medicine?",
        (
            "Common: headache, nausea, tiredness. Rare: rash and dizziness. The leaflet says to call a "
            "doctor if a rash appears."
        ),
    ),
    (
        "how many days of sick leave without a doctors note",
        "Three calendar days. From the fourth day the Employee needs a certificate.",
    ),
    (
        "Compare the Basic Plan and the Family Plan.",
        (
            "The Basic Plan covers one person and hospital stays. The Family Plan adds dental care and up to "
            "four children."
        ),
        "which one has the lower excess",
        "The Family Plan, 100 instead of 250.",
    ),
    (
        'What does "force majeure" cover here?',
        "Events nobody could prevent, for example war, flood or strikes. Clause 18 gives the full list.",
    ),
    (
        "are guests allowed in the gym",
        "Yes, with a Day Pass. The House Rules say each member can bring one guest a week.",
    ),
    (
        "What is the retention period for invoices?",
        'Ten years. The table "Retention Periods" also lists six years for business letters.',
    ),
    (
        'the letter says "means-tested", what do they test',
        "Your income and savings. If they are above the limit in Table 2, the benefit is reduced.",
    ),
    (
        "Who is a Dependant under this scheme?",
        "A child under 18, or a relative who needs your care for more than 35 hours a week.",
    ),
    (
        "List the steps for a fire alarm.",
        ("1. Leave the building. 2. Don't use the lift. 3. Go to the Assembly Point. 4. Wait for the Fire Warden."),
    ),
    (
        "what if i find a phishing mail",
        'Don\'t click anything. The Security Guide says to use the "Report" button and then delete it.',
    ),
    (
        "How long is the probation period?",
        "Six months. During probation the notice period is two weeks for both sides.",
    ),
    (
        "Is it allowed to sublet one room?",
        'Only with written consent. Clause 9 says consent "shall not be unreasonably withheld".',
    ),
    ("whats an SLA", "A Service Level Agreement. It says how fast the Provider has to react, here within four hours."),
    (
        "What does the manual say about cleaning the filter?",
        'Once a month, with lukewarm water. The heading is "Care and Maintenance", page 21.',
        "can it go in the dishwasher",
        "No, the manual warns against it.",
    ),
    (
        "Which patients should not take part in the study?",
        'People under 18, pregnant women and patients with kidney disease. See "Exclusion Criteria".',
    ),
    (
        "Do students have to pay the registration fee every year?",
        "Yes, 40 per academic year. Students with a hardship grant are exempt.",
    ),
    (
        "does the warranty cover the battery",
        'For one year only. The rest of the device is covered for two, see "Limited Warranty".',
    ),
    (
        "What is the difference between a Manager and a Supervisor in this policy?",
        "A Supervisor plans the shifts. A Manager also approves leave and spending up to 1,000.",
    ),
    (
        "who do i tell if i hurt myself at work",
        "Your Line Manager, on the same day. The accident goes into the Accident Book.",
    ),
    (
        'Explain "gross" and "net" pay in simple words.',
        "Gross is what the contract says. Net is what arrives after tax and social security.",
    ),
    ("Is there a dress code?", "Smart casual in the office. Staff with customer contact wear the uniform."),
    (
        "what does the asterisk next to 4.9% mean",
        "The footnote says the rate is for new customers only and lasts six months.",
    ),
    (
        "When can the insurer refuse to pay?",
        ("If the Policyholder gave wrong information on purpose, or reported the damage more than 30 days late."),
    ),
    (
        "How many children per teacher are allowed?",
        "In the nursery one adult for four children, in primary school one for thirty.",
    ),
    (
        'can i keep a dog, the rules mention "small animals"',
        "A dog doesn't count as a small animal here. You need the consent of the Management Company.",
    ),
    (
        'What is the "cooling-off period"?',
        "14 days in which the Buyer can cancel without a reason. It starts when the goods arrive.",
    ),
    (
        "Tell me what page 3 says about visitors.",
        "Visitors sign in at the reception, wear a badge and leave by six in the evening.",
    ),
    (
        "are carers entitled to a break",
        'Yes. The leaflet "Support for Carers" describes respite care for up to 28 days a year.',
    ),
    (
        'What does "joint and several liability" mean for us as tenants?',
        "The Landlord can ask any one of you for the whole rent, not only for a share.",
    ),
    ("which form do i need for a change of address", "Form C-12. It's one page and can be handed in online."),
    (
        "What is the maximum dose for adults?",
        "Four tablets in 24 hours, with at least six hours between them.",
        "and for teenagers",
        "From 12 years, half of that.",
    ),
    (
        "Does the policy say anything about social media?",
        "Yes. Employees may say where they work, but must not speak for the Company.",
    ),
    (
        "what is the ICO, it says i can complain there",
        "The Information Commissioner's Office. It handles complaints about personal data.",
    ),
    (
        "How is overtime paid?",
        "The first two hours at 125%, after that 150%. The Works Council has to agree beforehand.",
    ),
    (
        "What happens to unused vacation days?",
        "They move to the next year but expire on 31 March, unless the Employee was ill.",
    ),
    ('i dont understand "pro rata"', "It means in proportion. If you work half the hours, you get half the holiday."),
    (
        "Who approves travel expenses?",
        "The Budget Owner, before the trip. Receipts must be sent within 30 days after it.",
    ),
    (
        "Which vaccines are recommended for health workers?",
        "Hepatitis B, measles and the yearly flu shot. The table on page 8 has the intervals.",
    ),
    (
        "Is a scan of the signature enough?",
        ("For the application, yes. The contract itself needs a signature in ink or a Qualified Electronic Signature."),
    ),
    (
        "what does it cost to replace a lost badge",
        "15. The first replacement is free if the badge was stolen and there is a police report.",
    ),
    (
        "What are the duties of the Treasurer?",
        "To keep the books, pay the bills and present the accounts at the Annual General Meeting.",
    ),
    ("does the club need two people to sign", "Yes, the Chair and the Treasurer sign together for amounts above 500."),
    (
        'What is a "qualifying period"?',
        "The time you must have worked before a right starts. For parental leave it is 26 weeks here.",
    ),
    (
        "Can a minor open an account?",
        "From the age of seven with the consent of a Legal Guardian. Overdrafts are not possible.",
    ),
    (
        "the heading says Exclusions, is that good or bad for me",
        "It lists what is not covered. Read it closely: water damage from open windows is on the list.",
    ),
    (
        "What do the colours on the evacuation plan mean?",
        "Green shows exits, red shows fire equipment and blue shows where you are.",
    ),
    (
        "how often do passwords have to be changed",
        "Only after an incident. The Password Policy asks for at least twelve characters instead.",
    ),
    (
        "Who is allowed to give first aid at school?",
        "Every adult must help in an emergency. Trained First Aiders are listed next to each kit.",
    ),
    ('What does "in lieu of notice" mean?', "You are paid for the notice period but don't have to work it."),
    ("is there a limit for cash deposits", "Up to 10,000 without proof of origin. Above that the Bank has to ask."),
    (
        'Explain the abbreviation "e.g." and "i.e." in the guideline.',
        "The first one introduces examples, the second one an explanation.",
    ),
    (
        "What rights does a passenger have when a train is late?",
        '25% back from 60 minutes, 50% from 120 minutes. The claim form is called "Passenger Rights".',
    ),
    (
        "Do I need a referral to see a specialist?",
        "With the Standard Tariff, yes. With the Open Access Tariff you can go directly.",
    ),
    ("who pays the estate agent", "The person who hired the Agent. Clause 3 makes that the Seller."),
    (
        'what does "without prejudice" on top of the letter mean',
        "The offer in the letter can't be used against the writer in court.",
    ),
    (
        "What is the minimum age for the night shift?",
        '18. Pregnant workers and trainees are also excluded, see "Protected Groups".',
    ),
    (
        "Is the training compulsory?",
        "Yes, once a year for everyone. New staff have to finish the Induction Module within two weeks.",
    ),
    ("where do i see my remaining allowance", 'In the portal under "Usage". The Fair Use Limit is 50 GB a month.'),
    (
        "What does the Privacy Notice say about cookies?",
        "Necessary cookies are always set. Others need consent, which you can withdraw at any time.",
    ),
    (
        "How do I appeal against a parking fine?",
        "In writing, within 28 days. The Appeals Officer answers within eight weeks.",
        "do i pay first",
        "No, wait for the decision.",
    ),
    (
        'what is a "beneficial owner"',
        "The person who really owns or controls a company, even if someone else is on paper.",
    ),
    (
        "Which documents does a first-time buyer need?",
        "An ID, proof of income, bank statements for three months and the Agreement in Principle.",
    ),
    ("can volunteers get their bus fare back", "Yes, the Volunteer Policy covers public transport up to 12 a day."),
    (
        "What are the opening hours of the Records Office?",
        "Monday to Thursday, nine to four. On Friday only by appointment.",
    ),
    (
        "Is dental care part of the benefits?",
        "Check-ups are. For crowns the plan pays 60% after a waiting period of twelve months.",
    ),
    (
        "what does BMI mean in the leaflet",
        ("Body Mass Index. It compares weight and height, and it isn't reliable for athletes or older adults."),
    ),
    (
        "What does the Buyer have to check on delivery?",
        "Number of boxes and visible damage. Hidden faults can be reported within seven days.",
    ),
    ('How is "Household" defined?', "People who live at the same address and share their meals or living costs."),
    (
        'The rules say "authorised persons only". Who is that?',
        "Staff with a red badge, the Site Manager and emergency services.",
    ),
    (
        "does the grant have to be paid back",
        "No, unless the project ends early. Then the unused part goes back to the Funding Body.",
    ),
    ("What is the penalty for breaking the lease early?", "Two months' rent, or less if a new Tenant is found sooner."),
    (
        "Which waste goes into the yellow bin?",
        "Plastic, metal and cartons. The leaflet asks you not to put paper or glass in it.",
    ),
    (
        "can i record the lesson",
        "Only with the consent of the Teacher and everyone in the room, says the Code of Conduct.",
    ),
    (
        'What is an "adverse event" in the protocol?',
        "Any medical problem during the study, whether or not the medicine caused it.",
    ),
    (
        "What should parents do if a child has a fever?",
        "Keep the child at home until 24 hours after the fever is gone, and inform the school by nine.",
    ),
    ("is the deposit protected", "Yes, it must go into a Deposit Scheme within 30 days. The certificate is Annex B."),
    (
        "Give me the key points of the Remote Work Policy.",
        (
            "Up to three days a week from home, a safe connection through the VPN, and no work from outside "
            "the country without approval."
        ),
    ),
    (
        "what is 2FA and is it required",
        ("Two-Factor Authentication. It is required for email and payroll, and recommended for everything else."),
    ),
    (
        "Who chairs the meeting if the Chair is absent?",
        "The Vice Chair. If both are absent, the members present elect someone for the day.",
    ),
    (
        "How much can I earn without losing the benefit?",
        'Up to 520 a month. The section "Permitted Work" explains how to report it.',
    ),
    (
        "are contact lenses allowed in the lab",
        "No, unless you wear closed goggles. The Lab Rules list it under Eye Protection.",
    ),
    ('What does "null and void" mean?', "The clause has no legal effect, as if it had never been written."),
    (
        "what is the notice period for the storage unit",
        "One month to the end of a month. Email is enough according to the Terms of Use.",
    ),
    (
        "How do blind users get the documents?",
        "In Braille, large print or as audio. The Accessibility Statement names the contact point.",
    ),
    (
        "What does a Data Protection Officer do?",
        "Advises the company, checks the rules and answers questions from the people whose data is used.",
    ),
    (
        "can the employer read my mails",
        ("Only business mail, and only for a concrete reason. The IT Policy forbids private use of the mailbox."),
    ),
    (
        "Which age group gets the discount?",
        "Children under six are free, young people under 18 and seniors over 65 pay half.",
    ),
    (
        'what does "subject to availability" mean for my booking',
        "The hotel isn't promising it. If the room is taken you get another one or your money back.",
    ),
    (
        "Explain the traffic light label on food.",
        "Green means low, amber means medium and red means high, for fat, sugar and salt.",
    ),
    (
        "Is there a rule about smoking on the balcony?",
        ("The House Rules allow it, but not between ten at night and seven in the morning if neighbours complain."),
    ),
    (
        "How is the pension calculated?",
        "Years of service times 1.5% of the average salary. Years in part time count in proportion.",
    ),
    (
        "do new mothers get extra breaks",
        "Yes, one hour a day for nursing during the first twelve months, without loss of pay.",
    ),
    (
        'What does the "Scope" section say?',
        "The rules apply to all employees, contractors and temporary workers at every site.",
    ),
    (
        "who has to sign the consent form for a 16 year old",
        "One parent and the patient. From 18 the patient signs alone.",
    ),
    ('What is the "Effective Date"?', "1 January. Older versions of the agreement end on the day before."),
    (
        "what do i do with expired medicine",
        "Take it back to a pharmacy. The leaflet says not to flush it down the toilet.",
    ),
    (
        "Does the contract renew by itself?",
        "Yes, for twelve months, unless either Party cancels three months before the end.",
    ),
    (
        "How are complaints handled?",
        (
            "Stage 1 is the team, Stage 2 the Complaints Manager, Stage 3 the Ombudsman. Each stage has a "
            "limit of 20 working days."
        ),
    ),
    ("is there parking for disabled visitors", "Two spaces next to the main entrance. A Blue Badge has to be visible."),
    (
        'What is a "material breach"?',
        ("A breach so serious that the other side can end the contract, for example not paying for 60 days."),
    ),
    (
        "which temperature for the vaccine fridge",
        "Between 2 and 8 degrees. The Nurse in Charge writes it down twice a day.",
    ),
    (
        "Can a tenant hang pictures on the walls?",
        "Yes. Normal holes are fine, but they have to be filled at the end of the lease.",
    ),
    (
        'what are "assets" on the benefits form',
        "Money, shares, a second car or property. The home you live in doesn't count.",
    ),
    (
        "What must a cyclist have at night?",
        "A white light in front, a red one at the back and reflectors on the pedals.",
    ),
    (
        "Does the Agreement mention subcontractors?",
        "Clause 12: the Supplier may use them with written approval and stays responsible for their work.",
    ),
    (
        "how fast do i have to answer a freedom of information request",
        "Within 20 working days. The Public Authority can add 20 more in complex cases.",
    ),
    (
        "What does the leaflet say about driving?",
        ("Don't drive until you know how the tablets affect you. They can make you sleepy during the first week."),
    ),
    ("are trainees allowed to work alone", "Not with machines. A Qualified Person has to be in the same room."),
    (
        'Which costs are "eligible" under the grant?',
        "Staff, travel and equipment up to 5,000. Food and fines are not eligible.",
    ),
    (
        'what is "excess" in insurance',
        "The part you pay yourself. With an excess of 200 and damage of 900 the insurer pays 700.",
    ),
    (
        "How do I register to vote after moving?",
        ("Online with your ID. The Electoral Office needs it at least twelve working days before the election."),
    ),
    (
        "What are the visiting rules in intensive care?",
        ("Two visitors at a time, clean hands and no flowers. Children need the consent of the Ward Sister."),
    ),
    (
        "can i bring my own laptop, the policy says BYOD",
        "Yes, if the device is encrypted and registered with the Service Desk.",
    ),
    (
        "Who owns the ideas an employee has at work?",
        ('The Company, if they belong to the job. Otherwise the Employee keeps them, see "Intellectual Property".'),
    ),
    (
        'What does "per capita" mean in the report?',
        "For each person. Water use per capita fell from 140 to 128 litres a day.",
    ),
    ("is the summary at the start legally binding", 'No. The box says "This summary is not part of the Terms".'),
    (
        "When does a Student lose the scholarship?",
        "If the average drops below the limit in Table 3 for two semesters in a row.",
    ),
    (
        'what do they mean by "vulnerable customers"',
        "People who may need extra help, for example after an illness, a loss or with money problems.",
    ),
    (
        "How many hours can a truck driver drive in a day?",
        ("Nine, with a break of 45 minutes after four and a half hours. Twice a week ten hours are allowed."),
    ),
    (
        'What is written under "Emergency Contact"?',
        "The form asks for one person who can be reached in the daytime, with the relationship.",
    ),
    (
        'the notice says "service charge", what is in it',
        "Cleaning, lift, garden and building insurance. Repairs inside the flat are not part of it.",
    ),
    (
        "Is an oral agreement valid?",
        ("For most purchases, yes. The guide says land, guarantees and leases over a year have to be in writing."),
    ),
    (
        "Which rules apply to drones in the park?",
        ('They are forbidden above playgrounds and need a permit elsewhere. See "Park Regulations", rule 14.'),
    ),
    ('what does "statutory" mean', "Fixed by law. Statutory sick pay is the least the Employer has to pay."),
    (
        "How do I read the energy label?",
        "A is the best class and G the worst. The number in the middle is the use per year in kWh.",
    ),
    (
        "What does a midwife do after the birth, according to the brochure?",
        "Home visits for up to twelve weeks, help with feeding and checks of mother and baby.",
    ),
    (
        "does the travel policy cover business class",
        "Only for flights over eight hours, and with approval from the Head of Department.",
    ),
    (
        'What is an "adjustment" for a disabled employee?',
        "A change that removes a barrier, such as a ramp, special software or different hours.",
    ),
    ("how long are exam papers kept", "Twelve months after the results. Candidates can ask to see them in that time."),
    (
        "What does the kitchen checklist say about raw meat?",
        "Bottom shelf, covered, below 4 degrees, and never next to ready-to-eat food.",
    ),
    (
        'What is meant by "Peak Hours"?',
        ("Weekdays from half past six to half past nine and from four to seven. Off-Peak tickets are not valid then."),
    ),
    (
        "can i pass the ticket on to a friend",
        "Not a personal ticket. A Transferable Pass can be used by anyone, one at a time.",
    ),
    (
        "What should I do if the smoke alarm beeps every minute?",
        "The battery is low. The manual says to replace it at once and press the test button.",
    ),
    (
        "who decides on the hardship fund",
        "A panel of three: the Student Adviser, a lecturer and a member of the Students' Union.",
    ),
    (
        "Does the lease allow a satellite dish?",
        "Not on the front of the building. On the balcony it is allowed if nothing is drilled.",
    ),
    (
        'what is an "interim payment"',
        "A part payment before the final amount is known. It is taken off the total later.",
    ),
    (
        "Are there rules for interpreters in the hospital?",
        "Yes. The Interpreter Service is free, and relatives should not translate for consent talks.",
    ),
    (
        'What does "best before" mean compared with "use by"?',
        ('The first one is about quality, the second one about safety. Don\'t eat food after its "use by" date.'),
    ),
    (
        "is lunch taxable if the company pays",
        "Up to the daily limit it isn't. Anything above it is added to the taxable pay.",
    ),
    (
        "What is the role of the Independent Examiner?",
        "To check the accounts of a small organisation once a year and report to the Trustees.",
    ),
    (
        "how do i cancel the direct debit",
        "Tell your bank at least one day before the payment, and also inform the Provider in writing.",
    ),
)


_SLOT = re.compile(r"\{(n|p|full)\}")
_GENDER = re.compile(r"<([^<>|]*)\|([^<>|]*)>")
_ASKS = re.compile(
    r"(?:.*?[,.:?] |btw |waise )?(?:so |and |ok |also |or |but )?"
    r"(?:am|any|are|can|could|did|do|does|has|how|is|should|was|were|what|whats|when|where|wheres|which|who|whose|why|"
    r"would|kya|kaun|kab)\b",
    re.IGNORECASE,
)
_REACTS = ("oh ", "perfect thanks", "thank", "finally", "sunke", "vishwas karo", "do minute")

# How a person writes: the share of their mentions in small letters, and of introductions in small letters.
_STYLES = {"low": (0.95, 0.6), "auto": (0.55, 0.15), "neat": (0.1, 0.0)}


def _styled(template: str, style: str, first: str) -> str:
    """The same sentence as this writer would type it. Slots stay as they are."""
    if style == "low":
        text = template.lower()
        return text[:-1] if text.endswith(".") and not text.endswith("..") else text
    if re.match(rf"\W*{first}\b", template, re.IGNORECASE):
        return template  # the word stays in small letters
    text = template
    if style == "neat":
        text = re.sub(r"\bim\b", "I'm", re.sub(r"\bi\b(?!\.)", "I", text))
        asks = _ASKS.match(text) is not None
        if text[-1].isalnum():
            text += "?" if asks else "."
        elif text.endswith("}") and asks:
            text += "?"
    return text[0].upper() + text[1:]


def _filled(template: str, message: int, small: dict[str, bool], first: str, last: str) -> tuple[str, list[Span]]:
    out, spans, at = "", [], 0
    for slot in _SLOT.finditer(template):
        out += template[at : slot.start()]
        kind = "n" if slot[1] == "n" else "p"
        name = first if kind == "n" or not last else f"{first} {last}"
        name = name.lower() if small[kind] else name[0].upper() + name[1:]
        spans.append((message, len(out), len(out) + len(name)))
        out += name
        at = slot.end()
    return out + template[at:], spans


def _mentions(turns: Sequence[str]) -> int:
    return sum(turn.count("{n}") for turn in turns)


def _chosen(rng: random.Random, scene: Scene, start: tuple[str, ...]) -> list[tuple[str, str]]:
    """Questions of the scene, in their order, until the first name has been used two to five times."""
    wanted = rng.choices((2, 3, 4, 5), weights=(28, 34, 24, 14))[0]
    have, picked = _mentions(start), []
    for index in rng.sample(range(len(scene.turns)), len(scene.turns)):
        more = _mentions(scene.turns[index])
        if have + more <= wanted:
            picked.append(index)
            have += more
        if have >= wanted:
            break
    return [scene.turns[index] for index in sorted(picked)]


def _with_aside(
    rng: random.Random, turns: list[tuple[str, str]], aside: tuple[str, str], lang: str, style: str, first: str
) -> list[tuple[str, str]]:
    """The turns with one more question in which the word is only a word: on its own or at the end of another one."""
    said, answer = aside
    at = rng.randrange(len(turns))
    joined = len(turns) > 1 and at < len(turns) - 1 and rng.random() < 0.6
    if not said.startswith(_REACTS) and rng.random() < (0.35 if joined else 0.6):
        if lang == "hi":
            lead = rng.choice(("ek aur baat, ", "waise ", "aur haan, "))
        elif _ASKS.match(said):
            lead = rng.choice(("other question: ", "something else: ", "quick one, ", "btw ", "and "))
        else:
            lead = rng.choice(("btw ", "unrelated but ", "oh and "))
        said = lead + (said if said.startswith("I ") else said[0].lower() + said[1:])
    said = _styled(said, style, first)
    if joined:
        before, reply = turns[at]
        glue = "\n" if before[-1] in '}")' or rng.random() < 0.4 else (" " if before[-1] in ".?!" else ". ")
        return [*turns[:at], (before + glue + said, f"{reply} {answer}"), *turns[at + 1 :]]
    return [*turns[:at], (said, answer), *turns[at:]]


def _conversation(
    rng: random.Random, scene: Scene, first: str, last: str, asides: list[tuple[str, str]], start: tuple[str, ...]
) -> Talk:
    gender = NAMES[first][0]
    side = rng.randint(1, 2) if gender == "b" else {"m": 1, "f": 2}[gender]
    style = rng.choices(("low", "auto", "neat"), weights=(58, 24, 18))[0]
    small_n, small_p = _STYLES[style]

    def own(template: str, turn: int) -> str:
        text = _GENDER.sub(lambda choice: choice[side], template)
        return text if turn % 2 else _styled(text, style, first)

    turns = [(own(said, 0), own(answer, 1)) for said, answer in _chosen(rng, scene, start)]
    if asides:
        turns = _with_aside(rng, turns, asides.pop(), scene.lang, style, first)
    templates = [own(text, turn) for turn, text in enumerate(start)]
    templates += [text for pair in turns for text in pair]
    if rng.random() < 0.25 and "{" not in templates[-1]:
        templates.pop()  # the log ends with what the user wrote

    messages, people = [], []
    for number, template in enumerate(templates):
        user = number % 2 == 0
        opens = template.startswith("{") and style != "low"
        small = {"n": user and not opens and rng.random() < small_n, "p": user and not opens and rng.random() < small_p}
        text, spans = _filled(template, number, small, first, last)
        messages.append(text)
        people += spans
    taken = {(number, at) for number, start_at, end in people for at in range(start_at, end)}
    words = [
        (number, found.start(), found.end())
        for number, text in enumerate(messages)
        for found in re.finditer(rf"\b{first}\b", text, re.IGNORECASE)
        if (number, found.start()) not in taken
    ]
    return Talk("people", tuple(messages), tuple(people), tuple(words))


def _dealt[T](rng: random.Random, items: Sequence[T]) -> Iterator[T]:
    """The items in random order, again and again, so that everything is used about equally often."""
    while True:
        yield from rng.sample(items, len(items))


def _people(rng: random.Random, count: int) -> list[Talk]:
    hindi, about_self = round(count * 0.15), round(count * 0.25)
    groups = [("hi", "")] * hindi + [("en", "self")] * about_self + [("en", "other")] * (count - hindi - about_self)
    scenes = {
        group: _dealt(
            rng, [scene for scene in SCENES if scene.lang == group[0] and scene.writer == (group[1] or scene.writer)]
        )
        for group in dict.fromkeys(groups)
    }
    # Indian names are dealt to the Hinglish conversations and, more rarely, to the English ones
    indian = [name for name, (_, places) in NAMES.items() if "in" in places.split()]
    only_indian = [name for name, (_, places) in NAMES.items() if places == "in"]
    names = {
        "hi": _dealt(rng, indian),
        "en": _dealt(rng, [name for name in NAMES if name not in only_indian] * 3 + only_indian),
    }
    starts = {scene.key: _dealt(rng, scene.starts) for scene in SCENES}
    asides = {
        (name, lang): _dealt(rng, [(said, answer) for tongue, said, answer in ASIDES[name] if tongue == lang])
        for name in NAMES
        for lang in ("en", "hi")
        if any(tongue == lang for tongue, _, _ in ASIDES[name])
    }
    with_family = _dealt(rng, (True, True, True, True, False))
    seen: set[str] = set()
    talks = []
    for group in groups:
        scene, first = next(scenes[group]), next(names[group[0]])
        family = next(with_family)
        last = ""
        while family and (not last or f"{first} {last}" in seen):
            place = "in" if group[0] == "hi" else rng.choice(NAMES[first][1].split())
            last = rng.choice(FAMILY[place])
        seen.add(f"{first} {last}")
        start = next(starts[scene.key])
        while not family and any("{full}" in turn for turn in start):
            start = next(starts[scene.key])
        word = [next(asides[first, group[0]])] if (first, group[0]) in asides and rng.random() < 0.56 else []
        talks.append(_conversation(rng, scene, first, last, word, start))
    return talks


def _phrases(rng: random.Random, count: int) -> list[Talk]:
    halves = ((WORD_PHRASES, count - count // 2), (DOCUMENT_PHRASES, count // 2))
    dealt = [(_dealt(rng, texts), wanted) for texts, wanted in halves]
    return [Talk("phrases", next(texts)) for texts, wanted in dealt for _ in range(wanted)]


def build(count_people: int = 400, count_phrases: int = 300, seed: int = 2812) -> list[Talk]:
    """The set, always the same for the same numbers. The default is the one that counts."""
    rng = random.Random(f"words2-{seed}")  # noqa: S311
    talks = _people(rng, count_people) + _phrases(rng, count_phrases)
    rng.shuffle(talks)
    return talks
