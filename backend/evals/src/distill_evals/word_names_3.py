"""A blind test set for a name scrubber: conversations in English, Hinglish and Hindi.

"people": somebody whose name is, or could be taken for, an ordinary word is mentioned at least twice.
"phrases": nobody is mentioned at all, so nothing may be hidden.

Everything is made up. Each conversation comes from a hand-written frame. In a frame:
  {n} {N} {f} {F} {s} {S}   first person: name in small letters / with a capital, full name, family name alone
  {n2} {N2} ...             the second, third and fourth person
  <he/she>  <2:he/she>      by the sex of the first / second person
  [a|b|c]                   a free choice
  [x:a|b|c]  [=x]           a choice with a name, and the same text again
  [=x:p|q|r]                another list, taken at the same place as x
"""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Talk:
    kind: str  # "people" or "phrases"
    group: str  # what it tries
    messages: tuple[str, ...]  # the user's and the assistant's messages in turn, the user first
    people: tuple[tuple[int, int, int], ...] = ()  # message, start, end of every mention of a person
    words: tuple[tuple[int, int, int], ...] = ()  # the same word used as an ordinary word


@dataclass(frozen=True, slots=True)
class _Name:
    text: str
    sex: str  # m, f or u (either)
    group: str
    home: str  # which family names go with it
    words: tuple[str, ...]  # sentences in which the word is only a word


@dataclass(frozen=True, slots=True)
class _Frame:
    group: str  # "" = named after the group of the name
    pools: tuple[str, ...]
    messages: tuple[str, ...]
    sex: str = ""
    words: bool = True  # may a sentence with the ordinary word be added at the end?


def _names(group: str, home: str, table: str) -> list[_Name]:
    out = []
    for line in table.strip().splitlines():
        head, *sentences = [part.strip() for part in line.split("|")]
        text, sex = head.split()
        out.append(_Name(text, sex, group, home, tuple(sentences)))
    return out


def _f(group: str, pools: str, *messages: str, sex: str = "", words: bool = True) -> _Frame:
    return _Frame(group, tuple(pools.split()), messages, sex, words)


def _q(group: str, *messages: str) -> _Frame:
    return _Frame(group, (), messages)


# ---------------------------------------------------------------------------------------------------------------- names

_VIRTUE = _names("virtue and wish names", "en", """
grace f | grace period is 5 days, no? | does the lease give a grace period if the rent is late? | is the 5 day grace period before or after the late fee?
hope f | i hope that's clear | hope this isn't too much to ask
faith f | what does 'in good faith' mean in clause 9?
joy f | i tried the phone line twice, no joy
prudence f | what do they mean by 'financial prudence' in the policy?
charity f | can we give the old furniture to a charity instead of paying for removal?
verity f
honour f | do they have to honour the old price if i sign this week?
mercy f | feels like we're at the mercy of the agency here
felicity f
harmony f | the house rules talk about 'living in harmony', is that binding?
serenity f
chance m | any chance you can make that a bit shorter?
trinity f
constance f
clemency f
temperance f
ernest m
noble m
unity f | what is the 'unity of contract' line about?
amity f
bliss f
""")

_EVERYDAY = _names("everyday word names", "en", """
will m | will the shop be open tomorrow? | will it still count if the letter comes late?
mark m | where do i mark that we paid in cash?
grant m | is there a grant for this kind of repair?
bill m | the bill came twice this month, why? | what's the total on the bill again?
frank m | to be frank the letter makes no sense to me
chase m | chase them or wait? | do i have to chase them for the receipt?
penny f | they want every penny of it by monday, is that allowed?
miles m | how many miles can i claim for a day trip?
dean m | does a letter to the dean need a stamp?
art m | is the art club on the same form?
rob m | feels like they want to rob us with that fee
sue f | can they sue us over this?
drew m | who drew up this contract anyway?
jack m | the phone jack in the hall is broken, who pays for that?
max m | what's the max they can charge?
carol f | is the carol evening on the school calendar?
melody f
nick m | there's a nick in the table top, can i send it back?
josh m
angel f
pat u
ray m
norm m | is a 12 month contract the norm?
guy m | the guy at the desk said something else
""")

_PLANT = _names("plant names", "en", """
rose f | the rent rose by 6% last year too, is there a limit?
lily f | you sent a lily instead of tulips, can plants go back?
daisy f | the daisy pattern on the order is wrong too
violet f | the violet folder has the old copies, do i need those?
iris f | the eye report says 'iris normal', is that good?
ivy f | who has to cut back the ivy on the back wall?
holly f | is cutting the holly hedge our job or the landlord's?
heather f | the garden plan says heather along the path, who pays for the plants?
poppy f | is the poppy seed bread safe with a nut allergy?
olive f | can i return a bottle of olive oil if it's open?
jasmine f | is the jasmine tea decaf?
rosemary f | the rosemary bread was stale btw
hazel f
willow f | there's a willow tree over the fence, who has to trim it?
basil m | can i grow basil on the balcony or is that against the rules?
ash m | which bin does the ash from the fireplace go in?
rowan u
sage u
saffron f
ginger f | does the ginger tea have caffeine?
cherry f | the cherry tree is in the lease as well, is it ours to cut?
fern f
laurel f
primrose f
bryony f
clover f
""")

_SEASON = _names("month, day and season names", "en", """
summer f | is the office open in summer? | is the summer timetable different?
april f | does it start in april or on the day we sign?
may f | may i send it by email? | it says we may end it early, can i do that by email? | is the may payment already in there?
june f | do the new rates start in june?
august m | is the school office shut in august?
autumn f | when is the autumn half term?
winter f | who clears the snow in winter?
dawn f | it says the works start at dawn, is that legal?
eve f | is the shop open on christmas eve?
tuesday f | is tuesday too late to hand it in?
wednesday f | is the bin day still wednesday?
season f
sunny m | is there a sunny room free on that floor?
""")

_COLOUR = _names("colour, stone and animal names", "en", """
ruby f | is a ruby ring covered by the home insurance?
amber f | the boiler light is amber now, what does the manual say?
jade f | is the jade necklace on the insurance list as well?
coral f | the paint was coral not pink, can i swap it?
pearl f | pearl white or cream white, which one was on the order? | are the pearl earrings on the insurance list too?
crystal f | one crystal glass was broken in the box, do i send it all back?
robin u | there's a robin nesting in the gutter, can they still start on the roof?
jay m
raven f
sandy u | the sandy colour on the sample is wrong too
ebony f | does the table also come in ebony?
ivory f | we ordered ivory paint not white
rusty m | the gate is rusty, is that the landlord's job?
wren f
fawn f
kitty f | can you put 20 from the kitty down for tea and biscuits?
jasper m
opal f
indigo f
scarlet f | the scarlet curtains faded in a week, can i return them?
drake m
colt m
goldie f
silver m | is the silver plan cheaper than the gold one?
bunny f | is the chocolate bunny nut free?
""")

_PLACE = _names("place names", "en", """
paris f | does the travel policy cover a train to paris?
florence f | is the hotel in florence on the same booking?
chelsea f | is the chelsea branch open on saturday?
brooklyn f | does the brooklyn office use the same form?
sydney f | what time is it in the sydney office now?
austin m | is the austin office on the same contract?
dallas m | is there a direct flight to dallas in the offer?
georgia f | does the georgia warehouse ship on weekends?
savannah f
virginia f | is the virginia warehouse closed too?
kent m | do you deliver everywhere in kent?
devon m | does the cottage in devon have parking?
chester m
lincoln m | is the lincoln branch open on saturday?
preston m
jordan u | is jordan on the list of countries in the travel policy?
india f | is delivery within india free?
asia f | do you ship to asia and africa too?
kenya f | is a trip to kenya covered by the travel insurance?
skye f
troy m
london f | is the london allowance higher?
vienna f | is the vienna trip refundable?
""")

_SOUTH = _names("southern African names", "south", """
goodwill m | they offered a 'goodwill payment', what is that?
precious f | precious little in here about my question | nothing precious was in the box, just books. still covered?
innocent m | we're the innocent party here so why do we pay?
gift u | is a gift card refundable?
lovemore m
givemore m
trymore m
learnmore m
beauty f | is the beauty salon downstairs allowed to play music at night?
memory f | my memory is bad, what was the due date again?
fortune m | this repair costs a fortune, who pays?
talent u | what's the talent show fee on the school letter?
knowledge m | do i have to write 'to the best of my knowledge'?
justice m | honestly there is no justice in this system
progress m | is there a progress report with this letter?
privilege f | the letter says 'legal privilege', what's that?
previous m | do they need the previous address as well?
admire m
loveness f
pretty f | that's a pretty high fee isn't it?
promise u | they did promise a refund, is that in writing?
surprise u | that's a surprise, nobody told us
marvellous u
nomatter m
obvious m | sorry if that's obvious
clever m | clever how they hid that on the last page
bright m | the hall light is too bright at night, can they change it?
evidence m | evidence like pay slips, is that enough? | what counts as evidence of income?
witness m | who can be the witness on the last page?
welcome m | welcome pack never came btw | are pets welcome in the new building?
liberty f
freedom m | how do i send a freedom of information request?
wonder m | no wonder nobody pays on time
princess f | the princess costume was too small, can i swap it?
prince m
happiness f
brilliant m | that would be brilliant thanks
wiseman m
perseverance m
""")

_WEST = _names("West African names", "west", """
blessing f | honestly the delay was a blessing
sunday m | do you deliver on a sunday? | is the office open on sunday?
friday m | can i still pay on friday? | does the friday bus run in the holidays?
monday m | can i bring the form on monday?
goodluck m
patience f | patience is not my strong side lol | thanks for your patience with all my questions
comfort f | are the 'comfort class' seats refundable?
favour f | do me a favour and keep it short
miracle f | it will be a miracle if they answer
testimony f | do they need my testimony in writing?
success m | what's the success fee in this contract?
peace f | i just want some peace and quiet after 10, is that in the rules?
wisdom m | is a wisdom tooth covered?
prosper m
destiny f
goodness f | goodness that's a lot of paperwork
gladness f
endurance m
godsend f
sweet f | is the sweet tea in the order sugar free?
""")

_FAMILY = _names("English family names alone", "", """
baker u | is the baker downstairs allowed to start at 4?
cook u | can we cook on the balcony?
carter u
mason u | is the mason paid separately?
fisher u
potter u
butler u
turner u
shepherd u
walker u | the baby walker came without wheels, can i send it back?
porter u | do we have to tip the porter?
page u | which page is that on?
hill u | the flat up the hill is cheaper, is it the same agency?
wood u | is a wood stove allowed?
banks u | are the banks open on monday?
stone u | the stone steps are broken, whose job is that?
lane u | the lane behind the house floods, who do i tell?
park u | can visitors park in the yard?
young u | young people under 26 pay less, right? | is 17 too young to sign?
long u | how long do we have to reply?
short u | keep it short please
small u | what does the small print say?
little u | a little help with the last line please
sharp u | it says 10 am sharp, what if we're late?
wise u | is it wise to sign now?
gray u
brown u | brown bread or white, which one is cheaper? | the brown envelope has the old bill, do i keep it?
white u | is the white copy ours?
black u | do i fill it in with black ink?
green u | who empties the green bin?
rice u | the rice in the order was open, can i get a refund?
fox u | there's a fox in the bin store every night, who do i tell?
bird u
bell u | the door bell is broken too
ball u | can they really forbid ball games in the yard?
cash u | cash or card, what do they take? | can i pay in cash?
price u | price list from last year is still ok? | is the price with tax?
power u | the power went off twice, do we get money back?
case u | in that case, what do i send first?
day u | what day is the payment due?
king u | the king size bed didn't fit, can i swap it?
bishop u
knight u
judge u | would a judge even look at this?
law u | is that the law or just their rule?
major u | is a leaking tap a major repair?
field u | i left the tax field empty, is that ok?
rivers u
best u | what's the best way to send it?
bond u | when do we get the bond back?
church u | is the church hall free on saturday?
french u | is there a french version of this?
frost u | who pays for frost damage to the pipes?
winters u
""")

_HINDI = _names("Indian first names: Hindi words", "north", """
asha f | asha hai ki deposit time pe mil jayega
khushi f | sunke khushi hui ki fees kam ho gayi
usha f
sandhya f | sandhya aarti ke time office band rehta hai kya?
varsha f | varsha ritu mein chhat leak hoti hai, repair kaun karega?
kiran f | chalo umeed ki ek kiran toh dikhi
jyoti f | mandir ki akhand jyoti ka kharcha bhi society deti hai kya?
deepak m | diwali pe balcony mein deepak jala sakte hain ya rule mana karta hai?
roshni f | kamre mein roshni kam hai, bada bulb laga sakte hain?
prakash m | notice mein 'prakash ki vyavastha' ka matlab kya hai?
suraj m | suraj ugne se pehle kaam shuru karna allowed hai kya?
chanda f | society ka chanda kitna hai is baar?
badal m | form mein address badal sakte hain kya?
sagar m
pawan m
sona f | sona locker mein rakha hai, insurance mein aata hai kya? | itne shor mein raat ko sona mushkil hai
moti m | itni moti file hai, saari padhni padegi?
neelam f | neelam jadi anguthi ka bill kho gaya, claim hoga kya?
kamal m | kamal hai, itni choti baat ke liye itna bada letter
gulab m | gulab jamun ka order cancel ho sakta hai?
pushpa f
tulsi f | balcony mein tulsi ka gamla rakh sakte hain?
kesar f | kesar wala doodh return ho sakta hai kya?
lata f
suman f
vijay m
himmat m | phone karne ki himmat nahi ho rahi
komal f | komal skin ke liye kaunsa soap hai aapke paas?
sheetal f
ekta f | poster pe 'ekta mein bal hai' likh dein?
shraddha f | notice mein likha hai jitni shraddha ho utna daan, toh kitna dein?
vishwas m | mujhe agent pe vishwas nahi hai
pooja f | ghar mein pooja rakhni hai, society se permission leni padegi?
aarti f | shaam ki aarti mein speaker chala sakte hain?
kalpana f | itna bill aayega kalpana bhi nahi ki thi
kavita f | annual day pe kavita kaunsi bolni hai, circular mein likha hai?
rekha f | gareebi rekha wala certificate bhi chahiye kya?
seema f | loan ki seema kitni hai?
nidhi f | bhavishya nidhi ka form alag hai kya?
vidya f
shiksha f | shiksha vibhag ka letter bhi lagana hai?
pragati f | pragati report kab milegi?
vikas m | bill mein vikas shulk kya hota hai?
sakshi f | agreement mein sakshi kaun ban sakta hai?
smriti f
disha f | naye disha nirdesh kab se lagu hain?
sapna f | apna ghar lena toh ab sapna hi hai
mangal m | mangal ko office khula hai kya?
milan m | parents ka milan samaroh kis din hai?
anand m
prem m | prem vivah ke liye alag form hai kya?
shanti f | raat ko thodi shanti chahiye, rule kya hai?
kripa f | kripa karke jaldi batao
raksha f | raksha bandhan pe office band hai kya?
ritu f
tara f
""")

_URDU = _names("Indian first names: Urdu words", "urdu", """
umar m | form mein umar bhi likhni hai?
dua f | dua karo claim pass ho jaye
noor f
shabnam f
muskan f
mehak f
khushboo f | room freshener ki khushboo bahut tez hai, return hoga kya?
aman m | bas aman chain se rehne do yaar
armaan m
tamanna f | koi khaas tamanna nahi hai, bas deposit wapas chahiye
sahil m
imaan f
rehmat m
barkat m | is mahine toh barkat hi nahi hai
mausam f | mausam kharab hai, delivery aaj aayegi?
gulshan m
habib m
sitara f
nazar m | bill pe zara nazar daal lo ek baar
""")

_NICK = _names("Indian nicknames that are English words", "north", """
lucky m | lucky draw ka coupon bhi milega kya?
happy m | card pe happy birthday bhi likh doge kya?
sweety f
pinky f
honey m | honey wala cornflakes return ho sakta hai?
dimple f
twinkle f
rocky m
simple f | simple bhasha mein batao na
soni f
bunty m
cherry f | cherry wala cake eggless hai kya?
beauty f | beauty products return hote hain kya?
""")

_TAMIL = _names("Indian first names: Tamil words", "tamil", """
nila f
malar f
anbu m
selvi f
kayal f
vetri m
iniya f
mani m
kanmani f
""")

_EAST = _names("Indian first names: Bengali and Marathi words", "east", """
megha f
brishti f
tushar m
mishti f | mishti doi ka expiry kab hai?
khoka m
sayali f
pournima f
phalguni f
bela f
swara f
""")

_FAMILY_IN = _names("Indian family names alone", "", """
singh u
patel u
thakur u
biswas u
lal u | lal pen se form bhar diya, chalega? | meter pe lal batti jal rahi hai, kya karu? | bill pe lal nishan kis cheez ka hai? | notice lal rang mein kyu chhapa hai?
nayak u
joshi u
bhandari u
khan u
shah u
soni u
kapoor u
diwan u | diwan ke andar storage hai, wo bhi inventory mein likhna hai? | lakdi ka diwan exchange mein doge kya?
kotwal u
chawla u
raja u | chess ke set mein raja ka mohra hi nahi hai, badal doge?
bora u | chawal ka bora 25 kilo ka hai ya 50 ka? | cement ka ek bora wapas ho sakta hai kya?
suri u
grover u
""")

# These are jobs or ranks as well, so in Hindi they only stand after a full name or a title.
_ROLE_IN = _names("Indian family names alone", "", """
malik u | makaan malik ka sign bhi chahiye kya?
vakil u | kisi vakil se poochhna padega kya?
contractor u | kisi aur contractor se kaam karwa sakte hain kya?
engineer u | is kaam ke liye engineer chahiye ya electrician?
merchant u | merchant copy rakhni hai ya customer copy?
pradhan u | gram pradhan ka certificate chalega kya?
mistry u | koi accha mistry hai kya aapki list mein?
seth u
sarkar u | sarkar ki nayi scheme mein yeh flat aata hai kya?
pandit u | griha pravesh ke liye koi pandit list mein hai kya?
mali u | society do mali kyu rakhti hai?
halwai u | 200 log ke liye koi halwai list mein hai kya?
munshi u
sardar u
daruwala u
""")

_HINDI_DEVA = _names("Indian first names: Hindi words", "deva", """
आशा f | आशा है कि जमा राशि समय पर मिल जाएगी।
खुशी f | यह सुनकर बहुत खुशी हुई।
संध्या f | संध्या आरती के समय दफ़्तर बंद रहता है क्या?
वर्षा f | वर्षा ऋतु में छत टपकती है, मरम्मत कौन कराएगा?
किरण f | चलो, उम्मीद की एक किरण तो दिखी।
ज्योति f
दीपक m | दिवाली पर बालकनी में दीपक जला सकते हैं क्या?
रोशनी f | कमरे में रोशनी कम है, बड़ा बल्ब लगा सकते हैं?
प्रकाश m | सूचना में 'प्रकाश की व्यवस्था' का मतलब क्या है?
सूरज m | सूरज उगने से पहले काम शुरू कर सकते हैं क्या?
चंदा f | सोसायटी का चंदा इस बार कितना है?
बादल m | आज बादल हैं, सामान देर से आएगा क्या?
सागर m
सोना f | सोना लॉकर में है, बीमा में आता है क्या?
कमल m
गुलाब m | गुलाब के पौधे वापस हो सकते हैं क्या?
तुलसी f | बालकनी में तुलसी का गमला रख सकते हैं?
हिम्मत m | फ़ोन करने की हिम्मत नहीं हो रही।
एकता f
विश्वास m | मुझे एजेंट पर विश्वास नहीं है।
पूजा f | घर में पूजा रखनी है, अनुमति लेनी पड़ेगी क्या?
आरती f | शाम की आरती में स्पीकर चला सकते हैं?
कल्पना f | इतना बिल आएगा, इसकी कल्पना भी नहीं की थी।
कविता f | कौन सी कविता बोलनी है, यह सूचना में लिखा है क्या?
रेखा f | गरीबी रेखा वाला प्रमाण पत्र भी चाहिए क्या?
सीमा f | ऋण की सीमा कितनी है?
निधि f | भविष्य निधि का फ़ॉर्म अलग है क्या?
शिक्षा f | शिक्षा विभाग का पत्र भी लगाना है क्या?
प्रगति f | प्रगति रिपोर्ट कब मिलेगी?
विकास m | बिल में विकास शुल्क क्या होता है?
साक्षी f | समझौते में साक्षी कौन बन सकता है?
दिशा f | नए दिशा निर्देश कब से लागू हैं?
सपना f | अपना घर लेना तो अब सपना ही है।
मंगल m | मंगल को दफ़्तर खुला है क्या?
प्रेम m
शांति f | रात को थोड़ी शांति चाहिए, नियम क्या है?
स्मृति f
नीलम f
भारती f
""")

_URDU_DEVA = _names("Indian first names: Urdu words", "deva", """
उमर m
दुआ f | दुआ कीजिए कि क्लेम पास हो जाए।
नूर f
मुस्कान f
तमन्ना f
अमन m
साहिल m
नज़र m | बिल पर ज़रा एक नज़र डाल लीजिए।
""")

_FAMILY_DEVA = _names("Indian family names alone", "", """
सिंह u
पटेल u
लाल u | लाल पेन से फ़ॉर्म भर दिया, चलेगा क्या? | मीटर पर लाल बत्ती जल रही है, क्या करूँ? | बिल पर लाल निशान किस चीज़ का है?
ठाकुर u
नायक u
भंडारी u
जोशी u
कपूर u | दुकान में कपूर की टिकिया मिलती है क्या?
सोनी u
चावला u
राणा u
""")

# These are jobs or ranks as well, so in Hindi they only stand after a full name or a title.
_ROLE_DEVA = _names("Indian family names alone", "", """
वकील u | किसी वकील से पूछना पड़ेगा क्या?
सरकार u | सरकार की नई योजना में यह मकान आता है क्या?
प्रधान u | ग्राम प्रधान का प्रमाण पत्र चलेगा क्या?
माली u | सोसायटी में दो माली क्यों हैं?
पंडित u
सेठ u
मिस्त्री u | सूची में कोई अच्छा मिस्त्री है क्या?
""")

_FAMILY_FOR = {
    "en": "baker carter fisher porter shepherd marsh banks field stone lane price sharp frost winters bell day reed moss"
    " pike lamb penrose hughes ellis walsh".split(),
    "south": "dube moyo ncube sibanda ndlovu mokoena khumalo dlamini phiri banda tembo mutasa mahlangu radebe".split(),
    "west": "okafor eze bello mensah boateng owusu obi danso ojo nwosu adjei quaye".split(),
    "north": "sharma verma gupta yadav patel mishra thakur joshi rawat saxena chauhan tiwari pandey soni".split(),
    "urdu": "khan ansari qureshi shaikh malik mirza siddiqui".split(),
    "tamil": "murugan selvam raman kumar pillai".split(),
    "east": "ghosh sarkar biswas pal dutta patil jadhav shinde".split(),
    "deva": "शर्मा वर्मा गुप्ता यादव पटेल मिश्रा जोशी रावत सक्सेना चौहान तिवारी खान पाल".split(),
}

# Pairs that would read as somebody well known (or as a thing).
_NOT_TOGETHER = {
    "faith price", "crystal bell", "jack marsh", "will day", "robin day", "frank field", "mark frost", "nick frost",
    "nick price", "jack frost", "dallas price", "jordan pike", "sandy lane", "penny lane", "sandy banks", "robin banks",
    "rose marsh", "rosemary lane", "ruby stone", "jade stone", "rowan ellis", "bill banks", "max payne",
    "jyoti pandey", "kiran shah", "anand sharma", "aman gupta", "aman verma", "vikas gupta", "prem sharma",
    "kamal khan", "umar khan", "suraj sharma", "deepak tiwari", "deepak verma", "prakash raj", "vijay sharma",
    "raksha gupta", "anand patel", "noor khan", "sahil khan", "gulshan kumar", "mani raman", "armaan malik",
    "tushar kumar", "vikas khanna", "kiran patel", "chance fisher", "carol banks", "eve moss", "jay ellis", "carter page",
    "ray stone", "sue barker", "may day", "angel moss", "sunny day", "season day", "dawn day", "melody lane",
    "sakshi malik", "vijay merchant", "vijay malik", "goodluck obi", "peace obi", "sunday bello", "सोना शर्मा", "प्रकाश झा", "प्रेम चौहान", "विकास गुप्ता",
}

# ------------------------------------------------------------------------------------------------- people, in English

_PEOPLE_EN = [
    _f("in passing", "first",
       "my neighbour {n} got the same letter about the [x:service charge|parking fee|roof repairs|bin store]. is it normal that <his/hers> has a different amount",
       "Yes, that can happen. The letter says the cost is shared by floor area, so a larger flat pays more.",
       "ok i'll tell {n}, <he/she> was ready to complain"),
    _f("in passing", "first",
       "the school form asks for an emergency contact. can i put {n}? <he's/she's> our neighbour, not family",
       "Yes. The form only asks for an adult who can collect your child within [30 minutes|an hour|20 minutes]. Write {N}'s name and put \"neighbour\" under relationship.",
       "and does {n} need to sign anything"),
    _f("in passing", "first",
       "[x:swimming|school trip|photo|after school club] consent form for my <son/daughter> {n}, do both parents have to sign",
       "One signature is enough, it says so on page 2. {N}'s class and teacher have to be filled in as well."),
    _f("in passing", "first",
       "what does 'working towards' mean on this school report? its next to {n}'s [x:maths|reading|spelling|science]",
       "It means {N} is close to the level expected for the year but not there yet. The report gives two things to practise at home.",
       "oh dear, {n} worked really hard on that"),
    _f("in passing", "first",
       "nurse {n} told us the [x:second dressing|blood test|extra night|walking frame] was free but it's on the hospital bill",
       "The bill lists it on its own line. Ask the billing desk to check it, and tell them what the nurse said and on which day.",
       "[it was tuesday i think|it was the evening shift]. should i write nurse {n} in the complaint or just 'a nurse'"),
    _f("in passing", "first",
       "tenancy says no pets but {n} downstairs has a [x:dog|cat|rabbit|parrot]. how come",
       "The clause says no pets without written permission, so {N} may have asked first. You can ask the landlord for the same.",
       "right. i'll ask {n} how <he/she> did it"),
    _f("in passing", "first",
       "hi, i'm picking up [x:dog food|cat litter|a bird cage|a fish tank] for my friend {n}, can i use <his/her> loyalty card?",
       "You can, as long as you have the card with you. The points go to {N}'s account.",
       "great, {n} will be happy"),
    _f("in passing", "first",
       "someone called {n} from accounts keeps asking me for the [x:signed contract|purchase order|travel receipts|invoice copy]. is there a deadline in the policy",
       "Yes, section 3 says within [10|14|30] days.",
       "thx, telling {n} now"),
    _f("in passing", "first",
       "my mum's carer {n} worked two extra hours on [the bank holiday|saturday night|new year's day]. does the agreement say how that's paid",
       "Clause 7 says extra hours are paid at one and a half times the normal rate. {N} has to write them on the time sheet the same week.",
       "i don't think {n} knows about the time sheet"),
    _f("in passing", "first",
       "can our lodger {n} stay on if we renew the lease?",
       "The lease allows one lodger, but the landlord wants {N}'s full name and move-in date in writing.",
       "fine. {n} moved in [two weeks ago|just after easter|last year in the spring|around the school holidays]"),
    _f("in passing", "first",
       "we pay {n} every week for [x:piano|maths|swimming|drawing] lessons. <he/she> wants a month's notice if we stop, is that in the contract",
       "Not quite. The contract asks for two weeks' notice, in writing.",
       "good, i'll show {n} that line"),
    _f("in passing", "first",
       "The babysitter, {N}, broke the [x:oven door|bathroom tap|glass table|window lock]. Does our contents insurance pay?",
       "Accidental damage by a guest is covered up to the limit on page 4. The insurer will want a short statement from {N}.",
       "ok {n} is here again tonight, what should <he/she> write"),
    _f("in passing", "first",
       "my <grandson/granddaughter> {n} has a hospital letter, nothing to eat from [x:midnight|6 am|7 in the morning|2 am]. what about water",
       "The letter allows sips of water until two hours before the operation. After that {N} should have nothing at all.",
       "thank you dear. {n} gets so thirsty at night"),
    _f("in passing", "first",
       "does the bus pass cover kids under 5? my youngest, {n}, turns five [x:next month|in two weeks|after christmas|at the end of term]",
       "Children travel free until the day they turn five. After that {N} needs a junior pass.",
       "so {n} can still ride free this term"),
    _f("in passing", "first",
       "you left my parcel with a neighbour called {n}. i dont know any {n}",
       "Sorry about that. The driver's note says the [house with the blue door|flat above the shop|house on the corner|ground floor flat]. Could you try there first?",
       "found it, {n} is the new tenant. all good"),
    _f("in passing", "first",
       "the physio, {n}, says i need six sessions but the insurance letter says [x:three|four|five|two]. who is right",
       "The letter approves [=x] now. If {N} writes a short report, the insurer can approve more.",
       "ok i'll ask {n} for a report on monday"),
    _f("in passing", "first",
       "which form is for food allergies? {n} can't have [x:nuts|milk|eggs|sesame] and the school has sent us three different forms",
       "The green one, \"Medical needs at lunch\". Write what {N} can't eat and what the staff should do if it happens.",
       "it happened once at {n}'s last school, should i mention that"),
    _f("in passing", "first",
       "a lady from the residents group, i think {n}, said the [x:lift|gate|water tank|playground] will be fixed by the council. is that in the minutes",
       "The minutes only say that {N} will ask the council. There is no date and no promise.",
       "typical. thanks", sex="f"),
    _f("in passing", "first",
       "my old flatmate moved out and {n} has the room now. do we need a new [x:contract|inventory|deposit receipt|gas agreement]",
       "The simplest way is a one page addendum: the old tenant leaves, {N} joins, everything else stays.",
       "can you write that? {n} starts on the first"),
    _f("in passing", "first",
       "the swimming teacher wants a doctor's note for {n}. is this one ok or is it too old",
       "It is from [February|last March|October|January]. The club asks for a note from the last six months, so {N} may need a new one.",
       "ugh. {n} is at the doctor on thursday anyway"),

    # at the very start of a sentence
    _f("sentence start", "first",
       "{n} signed the wrong page of the [x:lease|contract|loan form|guarantee]. do we have to start over",
       "No. Cross out the wrong signature, sign page 5 and put your initials next to the change.",
       "only {n}'s initials or mine too"),
    _f("sentence start", "first",
       "{N} is on holiday until [monday|the 14th|next week|thursday]. Who approves my expenses now?",
       "The policy says a deputy approves anything under [200|500]. Larger amounts wait until {N} is back.",
       "not great. {n} has three of mine already"),
    _f("sentence start", "first",
       "{n} and i both paid the deposit. whose name goes on the receipt",
       "Both names, with the amount each of you paid.",
       "{n} paid by card and i paid cash, does that matter"),
    _f("sentence start", "first",
       "{n} wont pay <his/her> share of the [x:electricity|water|internet|gas] bill. what does the house agreement say",
       "Point 4 says the [=x] bill is split equally and paid by the 5th. If {N} doesn't pay, the others can take it out of the shared deposit.",
       "ok. {n} is not going to like that"),
    _f("sentence start", "first",
       "{n} left in the middle of the notice period. what do we still owe <him/her>",
       "Pay up to the last day worked, plus [four|six|two] unused days of leave. The contract lets you keep nothing back.",
       "and {n}'s uniform? never came back"),
    _f("sentence start", "first",
       "{N} isn't on the list of approved drivers. Can <he/she> take the van on [Saturday|Thursday|the weekend]?",
       "No, the insurance only covers the people on the list. Adding {N} takes one working day.",
       "please add {N} then"),
    _f("sentence start", "first",
       "{n} here again, the one with the [x:broken kettle|wrong size boots|missing table leg|late delivery]",
       "Hello {N}, thanks for coming back. The return label was sent this morning, did it arrive?",
       "yes got it. do i print it or show it on the phone"),
    _f("sentence start", "first",
       "{n} says hi and asks if the [x:heater|washing machine|shower|cooker] manual is online somewhere",
       "It is. Page 12 has the part about error codes, which is what {N} asked about last time.",
       "haha {n} never reads page 12"),
    _f("sentence start", "first",
       "{N} called this morning about the offer. What did we promise on [x:delivery|training|the discount|support]?",
       "The offer says it is included for the first [three|six|twelve] months. After that it is charged by the hour.",
       "Thanks. {N} thought it was forever."),
    _f("sentence start", "first",
       "{n} needs a letter for the bank saying <he/she> works here. what do i put in",
       "The job, the start date, full or part time, and the salary if {N} agrees to that.",
       "{n} is part time since [spring|last year|the summer]"),
    _f("sentence start", "first first",
       "{n} thinks the meeting is at 3, {n2} says 4. what does the invitation say",
       "It says [3:30|3|4|half past four], in the small room on the second floor.",
       "lol so {n} [was closer|and {n2} can both stop arguing]"),
    _f("sentence start", "first",
       "{n} can't open the [x:pay slip|scan|form|pdf] you sent, it asks for a password",
       "The password is explained in the mail that came with it. If {N} never got that mail, HR can send it again.",
       "{n} got it, wrong folder"),

    # inside a list of people
    _f("list of people", "first first first",
       "Present: {F}, {F2}, {F3}\nApologies: none\n1. Minutes of the last meeting were approved.\n2. {N2} will get [two|three] quotes for the [x:roof|fence|boiler|paint job].\n\nwhat did we agree on the [=x]",
       "{N2} gets the quotes, and they are compared at the next meeting. No money has been approved yet.",
       words=False),
    _f("list of people", "first first first",
       "put {n}, {n2} and {n3} down for the [x:fire training|first aid course|safety talk|forklift course] pls",
       "Done. {N}, {N2} and {N3} are on the list for the [=x].",
       "oh wait {n2} did it last year, take <2:him/her> off"),
    _f("list of people", "first first first",
       "split the bill of 84 between me, {n}, {n2} and {n3}",
       "That is 21 each.",
       "{n} only had a [salad|soup|coffee|starter] though, say 9 for <him/her>",
       "Then {N} pays 9 and the other three pay 25 each."),
    _f("list of people", "first first",
       "who can collect the kids? i want {n}, {n2} and my mum on the list",
       "The form has room for three adults. For {N} and {N2} the school also wants to know how you know them.",
       "{n} is [my sister's friend|our neighbour|a colleague], {n2} is the childminder"),
    _f("list of people", "first first",
       "the tenants on the old lease were {f} and {f2}. can we replace just one of them",
       "Yes, with the landlord's written consent. The one who stays signs the change too.",
       "ok so {n2} stays, {n} goes"),
    _f("list of people", "first first first",
       "[saturday|sunday|friday|monday] rota\n9-1 {n}\n1-5 {n2}\n5-9 {n3}\n\nis anyone over the 6 hours in the policy",
       "No, every shift is four hours, so no extra break is needed.",
       "ok and if {n3} takes {n2}'s shift too?"),
    _f("list of people", "first first first",
       "name tags please, white with [blue|black|green|gold] letters: {N}, {N2}, {N3}",
       "Three tags, noted. Should they have a pin or a magnet?",
       "Magnet for {N}, pins for the others."),
    _f("list of people", "first first",
       "Action points\n- {N}: send the [x:budget|floor plan|price list|draft contract] to everyone\n- {N2}: book the room\n- all: read the policy before the next meeting\n\nturn this into two sentences",
       "{N} will send everyone the [=x] and {N2} will book the room. Everybody reads the policy before the next meeting.",
       words=False),
    _f("list of people", "first first first",
       "who still has to sign the card? i have {n} and {n2} already",
       "The team list also has {N3} and two people from the night shift.",
       "{n3} is [off sick|on leave|at the other branch], i'll post it"),
    _f("list of people", "first first",
       "for the camp: {n} (9) and {n2} (6). same cabin possible?",
       "Cabins go by age group, 6 to 8 and 9 to 11, so {N} and {N2} would be in different ones. You can ask for an exception on page [2|3|4].",
       "please, {n2} is scared of the dark"),
    _f("list of people", "first first first",
       "room 1: {n} and {n2}\nroom 2: {n3}\n\nhow much is that for [two|three|four] nights with breakfast",
       "A double and a single with breakfast. The price list has it on the second page, and breakfast is per person.",
       "{n3} doesn't need breakfast"),

    # 's, titles, aunt and uncle
    _f("possessive or title", "first",
       "where does it say when {n}'s notice period starts",
       "Clause [11|9|14]: on the day the letter arrives, not the day it was written.",
       "hm then {n}'s last day is a week later than we thought"),
    _f("possessive or title", "first",
       "is {n}'s [x:bike|laptop|phone|guitar] covered by my home insurance or does <he/she> need <his/her> own",
       "Your policy covers everyone who lives with you all year. If {N} only stays for a few months, it doesn't.",
       "{n}'s here since january so yes"),
    _f("possessive or title", "title",
       "mr {n} came to read the [x:meter|contract|smoke alarms|water clock] and left a yellow slip. what do i do with it",
       "Keep it with the bill. It shows the reading and the date, in case the next bill looks wrong.",
       "and if mr {n} got the number wrong?"),
    _f("possessive or title", "title",
       "Mrs {N} says our [fence|hedge|shed|bins] must go back 20 cm. Does the plan in the contract show the border?",
       "The plan on page 6 shows a dotted line with no measurements. A surveyor would have to mark it.",
       "mrs {n} will love that"),
    _f("possessive or title", "first",
       "<uncle/auntie> {n} wants to be on my phone plan. is there a family price",
       "Yes, up to five numbers can share one plan, and they don't have to live together.",
       "nice. <uncle/auntie> {n} only needs [calls|very little data|messages]"),
    _f("possessive or title", "title",
       "dr {n} wrote 'review in 6/52' on the discharge letter. [what is that|??|is that a date]",
       "It means a review in six weeks. The clinic should send you an appointment.",
       "they said dr {n} is leaving, so who do i see then"),
    _f("possessive or title", "title",
       "can you explain this comment from miss {n}: 'needs to show working'? it's on my son's [x:maths|physics|chemistry|science] test",
       "He should write down the steps, not only the answer. Some of the marks are given for the steps.",
       "ok thanks. miss {n} writes like a doctor"),
    _f("possessive or title", "first",
       "coach {n} wants the [x:kit money|travel form|medical form|club fee] by friday. what happens if i pay late",
       "The club rules give you one week. After that the place can go to somebody else.",
       "i'll text {n}, <he's/she's> usually fine about it"),
    _f("possessive or title", "first first",
       "{n}'s and {n2}'s contracts have different [x:holidays|hours|notice periods|probation times]. is that allowed",
       "Yes, if there is a reason such as the start date or the grade. {N2}'s contract is from the year before the new rules.",
       "makes sense, {n} only started in spring"),
    _f("possessive or title", "first",
       "pastor {n} asked me to check the [x:hall rent|sound system quote|choir trip price|cleaning contract] before sunday",
       "The total is right, but the tax was added twice on the second page.",
       "oh wow. pastor {n} will be glad we looked"),
    _f("possessive or title", "title",
       "Ms {N}'s office sent the [x:will|deed|settlement|agreement] back with yellow marks. What do they want?",
       "Yellow marks the places that still need initials, one on every page.",
       "all of them?? ok. and does ms {n} have to be there"),

    # greeting or signature
    _f("e-mail greeting or signature", "first",
       "make this friendlier:\n\nHi {N},\n\nYou still haven't sent the [x:signed lease|meter reading|bank form|inventory]. We need it today.",
       "Hi {N},\n\nJust a small reminder about the [=x]. Could you send it today? Thank you!",
       "perfect, {n} is new so i want to be nice"),
    _f("e-mail greeting or signature", "first",
       "Dear Tenant,\n\nYour [x:rent|deposit|service charge|parking fee] will change from 1 March.\n\nKind regards,\n{F}\nLettings Team\n\ncan they just do this?",
       "They can if the lease has a review clause and they give you the notice it asks for.",
       "ok pls write back to {n} and ask for the clause"),
    _f("e-mail greeting or signature", "first first",
       "Dear {N},\n\nThank you for coming to the interview. We would like to offer you the job from [September|1 April|October|the new year].\n\nBest,\n{N2}\n\nis this already a contract",
       "It is an offer. It becomes binding when {N} accepts it, but the details are usually in a separate contract."),
    _f("e-mail greeting or signature", "first",
       "write a short mail to {n}, the [x:plumber|gardener|painter|electrician] never came and we waited all day",
       "Hi {N},\n\nWe were at home all day but the [=x] didn't come. Could you tell us what happened and give us a new date?\n\nThank you",
       "good but {n} is very formal, no 'hi'"),
    _f("e-mail greeting or signature", "first first",
       "From: {F}\nTo: {F2}\nSubject: Re: [keys|the keys|key handover]\n\nHi {N2}, the keys are with the caretaker. Please bring the receipt.\n\nwhat do i need to bring",
       "Only the receipt. The keys are with the caretaker."),
    _f("e-mail greeting or signature", "first first",
       "hey {n},\nattached is the [x:quote|menu|guest list|seating plan] for the party, have a look at page 2\ncheers {n2}\n\n^ which page do i have to check",
       "Page 2 of the [=x].",
       "ok. {n2} always sends these so late, {n} must be tired of it"),
    _f("e-mail greeting or signature", "first",
       "my order came without the [x:screws|charger|lid|manual], can you send it?\nthx\n{n}",
       "Hi {N}, sorry about that! We're sending it today, it takes two or three days.",
       "super thanks\n{n}"),
    _f("e-mail greeting or signature", "first",
       "Dear Mrs {S},\n\nWe confirm {F}'s place in [x:Year 3|Year 7|Reception|Year 5]. Please return the form by Friday.\n\nwhich form do they mean",
       "The admission form that came with this letter. It has to be back by Friday.",
       "ok, can {n} start on the monday after"),
    _f("e-mail greeting or signature", "title",
       "how do i answer this\n\n'Dear Mr {N}, your claim for the [x:water damage|stolen bike|broken window|lost bag] is missing two documents.'",
       "Ask which two they need and by when. For example: \"Thank you for your letter. Please tell me which documents are missing.\"",
       "and sign it with mr {n} or my first name"),
    _f("e-mail greeting or signature", "first",
       "Good morning {N}, thanks for the [x:minutes|agenda|draft|slides]. Two small changes on page 3, see my notes.\n\nis that too short for a boss",
       "It's fine. You could add one line saying when you need an answer.",
       "ok. {n} never answers anyway"),

    # named after the group of the name
    _f("", "first",
       "is {n} allowed to work from [x:home|abroad|a cafe|the other office]? the policy is so vague",
       "The policy leaves it to the manager for up to ten days a year. {N} should get that in writing.",
       "ok i'll tell {n} to ask"),
    _f("", "first",
       "can you find the part of the contract where it says {n} gets a [x:company car|bonus|phone|parking space]",
       "Annex B, point 3. {N} gets it after the first six months.",
       "after?? {n} was told from day one"),
    _f("", "first",
       "ask {n} if the [x:keys|boxes|chairs|posters] are still in the hall",
       "I have sent {N} a message. Should I tell you here when there is an answer?",
       "yes. and if {n} doesn't answer call the caretaker"),
    _f("", "first",
       "remind {n} to upload the minutes before [x:lunch|the call|five|the weekend]",
       "OK, {N} gets a reminder an hour before.",
       "make it two hours, {n} is slow lol"),
    _f("", "first",
       "The guarantor on this lease is {F}. Does {n} have to pay if I'm [x:a week late|two months behind|a few days late|short by 50]?",
       "Only if you don't pay after the landlord's written reminder. Then the landlord can ask {N} for the money."),
    _f("", "first",
       "hi, i spoke to {n} at your [x:airport|high street|station|mall] shop and <he/she> said i can return the shoes without a receipt",
       "That's possible if you paid by card. Do you still have the card?",
       "yes. shall i ask for {n} again or can anyone do it"),
    _f("", "first",
       "whats the difference between occupant and tenant? {n} is down as occupant only",
       "A tenant signs and owes the rent. As an occupant, {N} may live there but has no lease of <his/her> own.",
       "so if i leave {n} has to go too?"),
    _f("", "first",
       "i need to give {n} feedback on <his/her> first [x:month|quarter|week|project]. the handbook has some template no?",
       "Yes, on page 21: what went well, what to change, what help is needed. For {N} you could start with the customer calls.",
       "good idea, {n} is great on the phone"),
    _f("", "first",
       "The hospital bill has {F} as the patient but the [x:insurance card|letter|receipt|policy] says something else. Is that a problem?",
       "It can delay the payment. Ask the hospital to correct the name so both match.",
       "they always spell {n} wrong"),
    _f("", "first",
       "why was {n} charged for [x:two nights|a private room|parking|the ambulance], <he/she> went home the same day",
       "The bill counts a stay past midnight as a night. If {N} left before that, ask them to check the discharge time.",
       "{n} left at nine, i drove <him/her> myself"),
    _f("", "first",
       "did {n} ever reply about the [x:invoice|refund|quote|missing pages]? i can't find the mail",
       "Yes, last Tuesday. {N} wrote that it needs one more signature.",
       "whose, mine or {n}'s"),
    _f("", "first",
       "If {N} takes parental leave from [May|July|November|February], how long can it last?",
       "The policy gives up to 26 weeks, 12 of them on full pay. {N} has to ask at least eight weeks before.",
       "ok that's still possible. does {n} need a form"),
    _f("", "first",
       "hey can i swap my [x:late shift|early shift|sunday shift|day off] with {n}?",
       "Yes, if both of you confirm it by noon the day before. {N} hasn't confirmed anything yet.",
       "just asked {n}, it's a yes"),
    _f("", "first",
       "the cake should say 'well done {n}' in [x:red|blue|white|yellow] icing",
       "Lovely. That's \"Well done {N}\", for Saturday. How many people?",
       "about 15. and no nuts please, {n} is allergic"),
    _f("", "first",
       "i share the flat with {n}, we both want a copy of the [x:lease|house rules|inventory|gas certificate]. can you make it shorter so <he/she> reads it",
       "Sure. Rent on the 1st, no smoking, quiet after 10, one month's notice.",
       "haha {n} smokes. perfect"),
    _f("", "first",
       "does the letter say if {n} can bring somebody to the [x:hearing|interview|assessment|meeting]",
       "Yes, one person, a colleague or a friend. {N} has to tell them who it is two days before.",
       "it'll be me. {n} is so nervous"),
    _f("", "first",
       "what did {n} mean by 'see annex c'?? there is no annex c in the [x:contract|report|policy|offer]",
       "There are only annexes A and B. {N} may have an older version.",
       "sigh. ok i'll ask {n}"),
    _f("", "first",
       "i'm {n}'s <brother/sister>, can i pick up <his/her> [x:glasses|prescription|parcel|dress]?",
       "Yes, please bring the order slip or a message from {N}.",
       "{n} just sent me one, is a photo of it ok"),
    _f("", "first",
       "add to the notes: {n} agreed to pay half of the [x:repairs|broken window|new lock|cleaning]",
       "Added. Is there a date?",
       "end of the month. and {n} wants a receipt"),
    _f("", "first",
       "My tenant {N} asks for a rent reduction because of the [x:building noise|mould|broken lift|cold rooms]. What does our contract say?",
       "Nothing about reductions. It says you must fix faults within a reasonable time, so {N} may have a point if it took weeks.",
       "it took five. fine, what should i offer {n}"),
    _f("", "first",
       "whos {n}? <his/her> name is all over the [x:old minutes|contract|emails|budget file]",
       "In the file {N} is down as treasurer, but only until last year.",
       "ah ok. so not {n} anymore, who is it now"),
    _f("", "first",
       "The form says 'name of second applicant'. Do I write {N} or {F}?",
       "Write the full name, exactly as it is on the passport or ID card.",
       "ok. {n} has two first names, both then?"),
    _f("", "south",
       "[x:stokvel|burial society|savings club|church group] rules say everyone pays by the 5th. {n} paid on the 9th, is there a fine",
       "Rule 6 says R50 for every week late. {N} was four days late, so no fine yet.",
       "sharp, {n} will be relieved"),
    _f("", "south",
       "good day, {n} is my <brother/sister> and <he/she> wants to know if you still have the [x:school shoes|blazer|gas stove|solar lamp] on lay-by",
       "Good day! Yes, a deposit of a third keeps it for three months. Is it in {N}'s name?",
       "yes {f}, <he/she> will come at month end"),
    _f("", "south",
       "the landlord in [x:Harare|Bulawayo|Durban|Polokwane] says {n} must pay for the geyser. its in the lease or not",
       "The lease says repairs to the geyser are for the landlord, unless the tenant broke it.",
       "{n} didnt break anything, that thing is from 1998"),
    _f("", "west",
       "the agent wants agreement and commission again this year. {n} says you only pay it once, is <he/she> right",
       "The letter calls it a one-time fee, so {N} is right. You only owe the rent and the [x:service charge|waste fee|security levy|caution fee].",
       "thank you jare. {n} always reads the small letters"),
    _f("", "west",
       "my <brother/sister> {n} got admission and the hostel form is asking for a guarantor. can i be the one",
       "Yes, any working adult can. You need a copy of your ID and a passport photo of {N}.",
       "ok. {n} resumes in [january|september|two weeks|october]"),
    _f("", "west",
       "{f} bought a [x:generator|fridge|freezer|blender] from your shop last week and it has stopped working",
       "Sorry to hear that. It has a one year guarantee. Can {N} bring it in with the receipt?",
       "{n} travelled, can i bring it"),

    # family names alone
    _f("", "family",
       "ask {n} about it, <he/she> drew up the contract",
       "I can write to {N}. What exactly should I ask?",
       "if the [x:break clause|deposit|start date|penalty] can still be changed. {n} said no last time"),
    _f("", "family",
       "{n} wants the [x:inventory|budget|floor plan|time sheets] by noon, where is the template",
       "In the shared folder under \"Forms\". The last one was filled in by {N}, so you can copy the layout."),
    _f("", "family",
       "did {n} approve the [x:minutes|overtime|quote|leave request] or do i have to ask again",
       "{N} approved it yesterday with one change on page 2.",
       "good old {n}"),
    _f("", "family",
       "according to {n} we can cancel the [x:gym|cleaning|alarm|software] contract any time. i don't believe it",
       "It can be cancelled at the end of each year with three months' notice. {N} may be thinking of the old contract.",
       "told you. forwarding this to {n}"),
    _f("", "family",
       "{n} left a voicemail about the [x:roof|drains|loft|garage], something about a second visit. is that in the quote",
       "The quote includes one visit. A second one costs extra, unless {N} found a fault in <his/her> own work.",
       "ok i'll call {n} back"),
    _f("", "family",
       "are we still renting from {n} or was the house sold? the new letter has a different [x:bank|letterhead|signature|company]",
       "The letter says the house was sold on the 1st. {N} is no longer the landlord, but your lease stays as it is.",
       "and my deposit, does {n} still have it?"),
    _f("", "family family",
       "both {n} and {n2} are down as [x:witness|treasurer|contact|keyholder]. can that be right",
       "The form has room for only one. The latest version, from last week, has {N2}.",
       "ok then cross out {n}"),
    _f("", "family",
       "The estate agent, {N}, says the [x:garden|parking space|cellar|attic] is included. I can't find it in the lease.",
       "It isn't mentioned. Ask {N} to add one sentence before you sign.",
       "will do. {N} was very sure about it"),
    _f("", "family",
       "whats {n}'s role in this? <his/her> name is on every page of the [x:policy|minutes|agreement|report]",
       "At the bottom it says \"Prepared by {N}\", so <he/she> wrote it. That's all.",
       "ah ok so {n} isn't the one who decides"),
    _f("", "family",
       "hi its about the [x:sofa|wardrobe|desk|bed] we ordered, a mr {n} was supposed to call us back",
       "I'm sorry nobody called. I can see {N}'s note: the delivery is planned for next week, morning.",
       "ok. tell {n} the lift is broken, they have to carry it up"),
    _f("", "family",
       "has {n} seen the new [x:travel|sick leave|expenses|data] policy? half of it is <his/hers> i think",
       "The history shows {N} opened it on Monday and left four comments.",
       "of course {n} did"),
    _f("", "family",
       "send the signed copy to {n}, not to me",
       "Sure. By mail or by post?",
       "both. {n} loses [everything|half the post|every second mail]"),
]

# ------------------------------------------------------------------------------------- people, in Hinglish and in Hindi

_PEOPLE_HL = [
    _f("in passing", "first",
       "bagal <wale {n} uncle/wali {n} aunty> ne bola maintenance badh gaya hai. notice mein kya likha hai",
       "Notice mein likha hai ki [agle mahine|April|1 tarikh|is quarter] se 200 rupaye zyada lagenge.",
       "matlab {n} <uncle sahi the/aunty sahi thi>"),
    _f("in passing", "first",
       "<mere bete/meri beti> {n} ki class ka [x:picnic|sports day|exam|annual day] form hai, isme kya bharna hai",
       "Naam, class, blood group aur ek emergency number. {N} ko koi allergy ho toh woh bhi likhiye.",
       "{n} ko dhool se allergy hai, wo bhi?"),
    _f("in passing", "first",
       "{n} ki teacher ne diary mein likha hai 'needs revision'. matlab kya",
       "Matlab {N} ko [x:maths|hindi|spelling|tables] dobara padhna chahiye, test se pehle.",
       "kal se {n} ka phone band"),
    _f("in passing", "first",
       "hospital mein nurse {n} ne kaha tha [x:dressing|injection|wheelchair|second test] free hai, bill mein 450 laga hai",
       "Bill mein yeh alag line pe hai. Billing counter pe bataiye ki nurse ne kya kaha tha aur kis din.",
       "nurse {n} ka naam likh dun complaint mein?"),
    _f("in passing", "first",
       "office mein {n} ne bola wfh policy change ho gayi. sach hai kya",
       "Haan, ab hafte mein [do|teen|ek] din ghar se kaam ho sakta hai, manager ki haan ke saath.",
       "arre wah {n} ne pehli baar sahi news di"),
    _f("in passing", "first",
       "neeche {n} ka [x:kutta|parrot|cooler|generator] raat bhar shor karta hai, society ke rules mein kuch hai kya",
       "Rule 14: raat 10 se subah 6 tak shor mana hai. Pehle {N} se baat kijiye, phir likhit shikayat.",
       "{n} se baat karna bekaar hai bhai"),
    _f("in passing", "first",
       "humari kaamwali {n} ko diwali bonus dena hai, agreement mein kuch likha hai?",
       "Agreement mein [ek mahine|15 din|aadhe mahine] ki salary bonus likha hai, saal poora hone par.",
       "{n} ko 8 mahine hue hain, toh kitna banega", sex="f"),
    _f("in passing", "first",
       "tuition <wale {n} sir/wali {n} madam> fees [x:advance mein|do mahine ki ek saath|cash mein|quarter ki] maang <rahe hain/rahi hain>. receipt mein kya likhwana chahiye",
       "Tareekh, mahina, amount aur \"tuition fees\". Neeche {N} <sir/madam> ke sign bhi.",
       "{n} <sir/madam> receipt <dete/deti> hi nahi lol"),
    _f("in passing", "first",
       "meri padosan {n} ka parcel galti se mere paas aa gaya, wapas kaise karun",
       "Usse mat kholiye. App mein \"wrong delivery\" chuniye, ya seedha {N} ko de dijiye.",
       "{n} [gaon gayi hai|office mein hai|chhutti pe hai], sunday ko dungi", sex="f"),
    _f("in passing", "first",
       "{n} ke school se message aaya hai, kal [x:rangeen kapde|PT dress|white shoes|ghar ka khana] wala din hai ya parso?",
       "Message mein kal ki tareekh hai. Aur {N} ko paani ki bottle bhi leni hai.",
       "bach gaye, {n} bhool hi <gaya tha/gayi thi>"),
    _f("in passing", "first",
       "papa ke dost {n} uncle guarantor banne ko ready hain. unko kya kya dena padega bank ko",
       "ID proof, address proof aur [teen|chhe] mahine ki salary slip. {N} uncle ko bank jaakar sign bhi karna hoga.",
       "ok {n} uncle ko bata deta hu", sex="m"),
    _f("in passing", "first",
       "delivery wala {n} bola ki [x:fridge|cooler|almirah|sofa] upar nahi le jayega. order mein toh likha tha",
       "Order mein \"doorstep delivery\" likha hai, yaani darwaze tak. Main {N} ke office mein message bhej deta hoon.",
       "thik hai, {n} abhi neeche hi khada hai", sex="m"),

    _f("sentence start", "first",
       "{n} ne form pe galat jagah sign kar diya, ab?",
       "Koi baat nahi. Galat sign kaat kar sahi jagah sign karein aur [side mein date|chhote sign|dono jagah initials] daal dein.",
       "{n} ko wapas bulana padega matlab"),
    _f("sentence start", "first",
       "{n} ka [x:admit card|marksheet|report card|TC] download nahi ho raha",
       "Roll number ke aage zero bhi likhna hota hai. {N} ke purane card pe pura number milega.",
       "ho gaya!! {n} khush"),
    _f("sentence start", "first",
       "{N} ko bolo ki [x:rent agreement|bijli ka bill|gas ka bill|no dues letter] ki copy bhej de",
       "Message bhej diya. Aur kuch likhna hai?",
       "haan, {N} se ye bhi poochna ki original kiske paas hai"),
    _f("sentence start", "first",
       "{n} <mera bhai/meri behen> hai, uske naam se order kiya tha. return mein kar sakta hu?",
       "Haan, bas order wale number pe jo code aayega woh chahiye. Woh code {N} ke phone pe jayega.",
       "ruko {n} ko call karta hu"),
    _f("sentence start", "first",
       "{n} kal nahi <aayega/aayegi>, uski jagah meeting mein kaun likhega",
       "List mein aapka hi naam hai. {N} ne [template|pichle minutes|apne notes] shared folder mein rakh diye hain.",
       "wah {n}, mujhe hi phasa diya"),
    _f("sentence start", "family",
       "{n} ne bola police verification ho gaya, phir ye letter kyu aaya",
       "Letter mein likha hai ki [photo|sign|purana address|ID ki copy] missing hai. {N} ko sirf wahi dena hai.",
       "ok {n} ko forward karta hu"),
    _f("sentence start", "first",
       "{n} bol <raha/rahi> hai ki notice period [x:30|60|45|90] din ka hai. sahi hai kya",
       "Agreement ke point 9 mein ek mahina likha hai, dono taraf se.",
       "dekha, {n} ko kuch nahi pata"),
    _f("sentence start", "first first",
       "{n} aur {n2} dono ne deposit diya tha, receipt pe ek hi naam hai",
       "Makaan malik se nayi receipt maangiye jisme dono naam aur dono ki rakam ho.",
       "{n2} ne [cash|gpay se|cheque se|do baar mein] diya tha, chalega?"),

    _f("list of people", "first first first",
       "aaj ki meeting mein {n}, {n2} aur {n3} the. minutes mein ye daal do",
       "Daal diya. Kya {N3} ne [x:budget|lift|parking|paani] wali baat pe kuch kaha tha?",
       "nahi, wo {n} ne kaha tha"),
    _f("list of people", "first first",
       "ration card mein {n} aur {n2} ka naam jodna hai, kaunse kagaz lagenge",
       "Dono ke Aadhaar ki copy aur [janam praman patra|school ka letter|shaadi ka certificate].",
       "{n2} ka toh hai, {n} ka banwana padega"),
    _f("list of people", "first first first",
       "trip ka hisaab: total 3600, log 4: main, {n}, {n2}, {n3}. kitna hua",
       "900 har ek ka.",
       "{n3} ne [petrol|hotel ka advance|nashta] diya tha 600, wo minus karo"),
    _f("list of people", "first first",
       "society ki nayi committee: {F} (secretary), {F2} (treasurer). cheque pe kiske sign chahiye",
       "Rules mein secretary aur treasurer, dono ke. Matlab {N} aur {N2}.",
       "aur agar {n2} bahar gaon ho toh?"),
    _f("list of people", "first first first",
       "bus ki list mein {n}, {n2}, {n3} ka naam hai kya? [x:sham wali|subah wali|route 4|school wali] bus",
       "Pehle do naam hain, teesra nahi mila.",
       "{n3} naya admission hai, jod do please"),
    _f("list of people", "family family",
       "{n} aur {n2} dono ne [x:leave|expense|overtime|travel] form dala hai, pehle kiska aaya",
       "{N2} ka subah aaya tha, {N} ka lunch ke baad.",
       "toh pehle {n2} ka approve karo"),
    _f("list of people", "first first",
       "rakhi ka gift pack do logon ke naam se chahiye, {n} aur {n2}",
       "Ho jayega. Card pe [red|golden|blue] mein \"{N} aur {N2}\" likh dein?",
       "haan bas {n} pehle, wo badi hai", sex="f"),

    _f("possessive or title", "first",
       "{n} ji ka [x:cheque|form|sign|letter] aa gaya kya",
       "Abhi nahi aaya. {N} ji ne kaha tha shaam tak bhejenge.",
       "ek baar {n} ji ko yaad dila do"),
    _f("possessive or title", "first",
       "{n} <bhaiya/didi> ne kaha ki flat ka [x:painting|deep cleaning|light ka kaam|paani ka connection] owner karwayega. agreement mein likha hai kya",
       "Agreement mein sirf itna hai ki chhota kaam kirayedar ka, bada kaam owner ka.",
       "{n} <bhaiya/didi> toh bol ke nikal <gaye/gayi>"),
    _f("possessive or title", "family",
       "{n} ji se poochna tha ki society ka [x:pani ka bill|gate pass|parking sticker|noc] kab milega",
       "Notice board ke hisaab se Monday se office mein milega. {N} ji ke paas list hai.",
       "ok {n} ji ka cabin kaunsa hai"),
    _f("possessive or title", "family",
       "{n} sir ki class ka syllabus bhejo na, [x:unit test|half yearly|practical|viva] kal hai",
       "Chapter 4 se 7, aur {N} sir ne diagram wale sawaal alag se bataye hain.",
       "{n} sir ka paper hamesha lamba hota hai"),
    _f("possessive or title", "family",
       "{n} uncle ki dukaan se [x:mixer|geyser|pankha|iron] liya tha, warranty card pe stamp nahi hai",
       "Stamp ke bina company mana kar sakti hai. Bill lekar dukaan jaiye, {N} uncle stamp laga denge.",
       "{n} uncle toh dukaan band karke gaon gaye hain"),
    _f("possessive or title", "title",
       "dr {n} ne parche pe 'sos' likha hai, iska matlab roz leni hai?",
       "Nahi, SOS matlab zaroorat padne par, jaise [dard|bukhar|ulti] ho tab.",
       "accha. dr {n} ne bola tha din mein do baar, isliye confuse tha"),
    _f("possessive or title", "first",
       "{n} aunty ka [x:pension|gas subsidy|bijli|insurance] form bharna hai, hindi mein samjhao",
       "Pehle panne pe naam aur janam ki tareekh, doosre pe bank ki jaankari. Aakhir mein {N} aunty ke sign.",
       "{n} aunty angutha lagati hain, chalega?", sex="f"),
    _f("possessive or title", "first",
       "{n} bhai, wo quotation bhej do\n\n^ ye message english mein likh do thoda formal",
       "Hello {N}, could you please send me the quotation [today|by this evening|before Monday]? Thank you.",
       "perfect, {n} bhai impress ho jayenge", sex="m"),
    _f("possessive or title", "family",
       "{n} madam ne [x:project file|leave note|fees receipt|lab copy] wapas kar di, bola format galat hai",
       "Format circular mein hai: pehla page naam aur class, phir index, phir date ke saath kaam.",
       "{n} madam ka har saal alag format hota hai"),

    _f("e-mail greeting or signature", "first",
       "isko thoda polite kar do:\n\n{N} ji, [x:rent|payment|chanda|fees] abhi tak nahi aaya. aaj hi bhejo.",
       "Namaste {N} ji, [=x] abhi tak nahi mila hai. Ho sake toh aaj bhej dijiye. Dhanyavaad.",
       "haan yahi bhejta hu, {n} ji bura maan jaate hain"),
    _f("e-mail greeting or signature", "first",
       "Respected Sir,\nmujhe [x:2|3|5|4] din ki chhutti chahiye, ghar mein shaadi hai.\nAapka vidyarthi,\n{F}\n\nisme koi galti hai?",
       "Theek hai. Bas chhutti ki tareekh aur class bhi likh dijiye.",
       "{n} [7th B|class 9|6th A|class 10] mein hai", sex="m"),
    _f("e-mail greeting or signature", "first first",
       "Hi {N},\nPFA the [x:revised quote|floor plan|salary sheet|vendor list].\nRegards,\n{F2}\n\npfa matlab kya hota hai",
       "\"Please find attached\", yaani file saath mein lagi hai.",
       "accha. toh {n2} ko thanks bol du"),
    _f("e-mail greeting or signature", "first",
       "order mein [x:kurta|chappal|bedsheet|lunch box] ka size galat aaya hai, exchange kar do\n- {n}",
       "Hi {N}, exchange ki request le li hai. Pickup parso hoga.",
       "ok thank you\n- {n}"),
    _f("e-mail greeting or signature", "title",
       "Dear Mr {N}, your [x:loan|card|claim|refund] is under process.\n\niska matlab pass ho gaya?",
       "Nahi, abhi check chal raha hai. Pass hone pe alag message aata hai.",
       "ok papa ko bol deta hu, {n} ji chinta mat karo"),

    _f("", "first",
       "{n} ko agreement ka point [x:3|6|8|12] samajh nahi aaya, simple mein bata do",
       "Agar koi ek mahine pehle nahi batata, toh ek mahine ka kiraya deposit se katega.",
       "ok {n} ko yahi bhej raha hu"),
    _f("", "first",
       "kal {n} ka phone aaya tha [x:loan|admission|job|flat] ke baare mein, kaunse documents bole the maine note nahi kiya",
       "Letter mein teen likhe hain: ID, photo aur pichle mahine ka bank statement.",
       "haan yahi bola tha {n} ne"),
    _f("", "first",
       "yaar {n} ka [x:birthday|farewell|promotion|housewarming] hai, cake pe kya likhwau",
       "\"Badhai ho {N}\" chhota aur accha hai.",
       "done. eggless hona chahiye, {n} anda nahi <khata/khati>"),
    _f("", "first",
       "bill {n} ke naam pe hai par payment maine kiya, [x:tax|company|insurance|bank] mein kaun dikha sakta hai",
       "Jiske naam pe bill hai, yaani {N}. Aap payment ka proof saath rakhiye.",
       "ye toh {n} ka fayda ho gaya"),
    _f("", "first",
       "mujhe aur {n} ko ek hi room chahiye hostel mein, form mein kahan likhu",
       "Page 2 pe \"roommate preference\" hai. {N} ko bhi apne form mein aapka naam likhna hoga.",
       "{n} ne form [kal hi de diya|abhi bhara nahi|online bhara hai]"),
    _f("", "first",
       "{f} ke naam ka [x:courier|speed post|debit card|passport] aaya hai, main sign karke le lu?",
       "Letter pe \"only to addressee\" likha hai, toh {N} ko khud lena hoga ya aapko authority letter dena hoga.",
       "accha {n} ko hi bulata hu"),
    _f("", "first",
       "maine {n} ko 5000 udhaar diye the, likhit mein kya likhwana chahiye",
       "Rakam, tareekh, kab tak wapas, aur dono ke sign. {N} ke saath ek gawah bhi ho toh accha.",
       "{n} [dost hai|cousin hai|office se hai], gawah thoda zyada ho jayega"),
    _f("", "first",
       "agar {n} deposit wapas na de toh kya karu? 2 mahine ho gaye",
       "Pehle likhit notice dijiye, [15|7|30] din ka time dekar. Agreement mein {N} ne ek mahine ka vaada kiya hai.",
       "{n} phone hi nahi <uthata/uthati>"),
    _f("", "first",
       "wo policy {n} ne samjhayi thi mujhe par ab yaad nahi, [x:maternity|accident|dental|travel] cover hai ya nahi",
       "Haan, do saal ke baad. Pehle do saal mein nahi.",
       "shit, {n} ne ye do saal wali baat nahi batayi"),
    _f("", "first",
       "{n} kaun hai? har mail mein cc hai",
       "Mail ke neeche likha hai ki {N} [x:accounts|vendor side|HR|branch office] se hai.",
       "ok toh {n} ko bhi reply all karna hai"),
    _f("", "first",
       "mummy keh rahi hain {n} ki shaadi ka card check karo, tareekh aur din match nahi kar rahe",
       "Sahi pakda: 14 tareekh ko [Friday|Shaniwar|Budhwar] nahi, uske agle din hai.",
       "ab {n} ko kaun batayega ki 300 card chhap gaye"),
    _f("", "first",
       "bot, {n} ki leave kab tak hai",
       "{N} [x:somvar|agle hafte|15 tareekh|kal] tak chhutti pe hai.",
       "uska kaam mujhe hi milega na.. {n} ne kuch file chhodi hai?"),
    _f("", "family",
       "{n} se poochh lo na, contract toh usi ne banaya tha",
       "Theek hai, {N} ko likhta hoon. Sawaal kya hai?",
       "ki [x:penalty|lock in|GST|parking] wali line kyu daali"),
    _f("", "family",
       "ye {n} kaun hai jiska naam [x:khata|property paper|sale deed|bijli bill] pe hai",
       "Paper ke hisaab se {N} pehle owner the, 2015 mein bech diya.",
       "toh naam change karwana padega {n} se"),
    _f("", "family",
       "kal {n} aaya tha gas leak check karne, 350 liye. bill nahi diya",
       "Company ki list mein check free hai. {N} ka ID number receipt pe hona chahiye tha.",
       "receipt hi nahi hai. {n} bol raha tha [cash hi chalega|kal dega|system down hai]"),
    _f("", "family",
       "wo {n} wala email dhundo jisme [x:rate list|address list|holiday list|vendor list] thi",
       "Mil gaya, pichle mangalwar ka hai. {N} ne do file lagayi thi.",
       "dono bhejo. {n} ko bolna mat ki mujhse kho gayi"),
    _f("", "family",
       "main {n} bol raha hu, second floor se. paani ka [x:meter|pressure|bill|motor] check karwana hai",
       "Ji, request likh li hai. Kal subah koi aayega.",
       "aane se pehle bol dena {n} ke ghar jana hai, first floor nahi"),
    _f("", "family",
       "{n} ke yahan se catering ka quote aaya hai, [x:80|120|150|200] log. isme mithai hai kya",
       "Haan, do mithai aur ek ice cream. Chai alag se hai.",
       "{n} pichli baar bhi chai alag se laga gaya tha"),
    _f("", "role",
       "kal {f} aaya tha [x:AC|fridge|pankha|geyser] theek karne, 350 liye par bill nahi diya",
       "Company ki list mein yeh kaam free hai. {S} ka ID number receipt pe hona chahiye tha.",
       "receipt hi nahi hai, {s} bol raha tha system down hai", sex="m"),
    _f("", "role",
       "flat {f} ke naam pe hai. rent agreement kiske saath banega, unke ya unke bete ke saath",
       "Jiske naam pe flat hai, yaani {S} ji ke saath. Beta tabhi sign kar sakta hai jab uske paas power of attorney ho.",
       "{s} toh [dubai|gaon|pune|canada] mein rehte hain", sex="m"),
    _f("", "role",
       "{f} ne jo [x:quotation|estimate|rate list|proposal] bheja usme GST kahan hai",
       "Neeche chhote akshar mein likha hai ki GST alag se lagega. {S} ne total bina tax ke likha hai.",
       "{s} har baar yahi <karta/karti> hai"),
    _f("in passing", "role",
       "society minutes mein {f} ko 'convenor' likha hai, matlab?",
       "Jo meeting bulata hai aur agenda banata hai. Agli meeting bhi {S} hi bulayenge.",
       "accha isliye {s} [subah se|kal se|do din se] sabko phone kar rahe hain", sex="m"),
    _f("in passing", "role",
       "mere guarantor {f} hain. agar main [x:ek|do|teen|chaar] mahine rent na du toh kya hoga",
       "Pehle aapko notice aayega. Phir bhi nahi diya toh {S} se maanga jayega.",
       "{s} toh meri jaan le lenge", sex="m"),
    _f("e-mail greeting or signature", "role",
       "interview lene wale ka naam {f} tha. thank you mail mein kya likhu",
       "\"Dear Mr {S}, thank you for your time [today|yesterday|this morning].\" Itna kaafi hai.",
       "aur agar {s} reply na kare?", sex="m"),
    _f("in passing", "role",
       "{f} naam ka ek banda hamare [x:wing|PG|office|floor] mein aaya hai, parking ka form usko kaise milega",
       "Gate pe milta hai. {S} ko gaadi ka RC aur ek ID dikhani hogi.",
       "ok {s} ko bol diya", sex="m"),
    _f("in passing", "role",
       "hamari nayi HR {f} hain na, unko [x:notice period|leave|salary slip|PF] ke baare mein mail likhna hai",
       "Subject mein baat likhiye aur pehli line mein apna department. {S} madam ko cc nahi, seedha To mein rakhiye.",
       "aur agar {s} madam chhutti pe ho toh kisko", sex="f"),
]

_PEOPLE_HI = [
    _f("in passing", "first",
       "<मेरे बेटे/मेरी बेटी> {n} के स्कूल से [x:पिकनिक|खेल दिवस|परीक्षा|टीकाकरण] का फ़ॉर्म आया है, इसमें क्या भरना है?",
       "नाम, कक्षा और एक आपात नंबर। अगर {n} को कोई एलर्जी हो तो वह भी लिखिए।",
       "{n} को धूल से एलर्जी है"),
    _f("in passing", "first",
       "पड़ोस <के {n} अंकल/की {n} आंटी> कह <रहे/रही> हैं कि रखरखाव शुल्क बढ़ गया है। नोटिस में क्या लिखा है?",
       "नोटिस के अनुसार [अगले महीने|1 तारीख|इस तिमाही] से 200 रुपये अधिक लगेंगे।",
       "तो {n} <अंकल/आंटी> सही कह <रहे थे/रही थीं>"),
    _f("in passing", "first",
       "अस्पताल में नर्स {n} ने कहा था कि [x:पट्टी|इंजेक्शन|दूसरी जाँच|व्हीलचेयर] का पैसा नहीं लगेगा, पर बिल में है",
       "बिलिंग काउंटर पर बताइए कि नर्स ने किस दिन और क्या कहा था।",
       "क्या शिकायत में नर्स {n} का नाम लिखना ज़रूरी है?"),
    _f("in passing", "first",
       "{n} की अध्यापिका ने डायरी में लिखा है 'अभ्यास की आवश्यकता'। किस विषय में?",
       "[x:गणित|हिंदी|विज्ञान|अंग्रेज़ी] में। {n} को रोज़ पंद्रह मिनट अभ्यास करवाइए।",
       "ठीक है, आज से {n} का टीवी बंद"),
    _f("in passing", "first",
       "हमारे यहाँ खाना बनाने वाली {n} को बोनस देना है, समझौते में कितना लिखा है?",
       "[एक महीने|पंद्रह दिन|आधे महीने] का वेतन, एक साल पूरा होने पर।",
       "{n} को आठ महीने ही हुए हैं", sex="f"),
    _f("sentence start", "first",
       "{n} ने फ़ॉर्म पर गलत जगह हस्ताक्षर कर दिए, अब क्या करें?",
       "गलत हस्ताक्षर काटकर सही जगह फिर से कीजिए और [तारीख|छोटे हस्ताक्षर|आज की तारीख] लिख दीजिए।",
       "अच्छा, {n} को कल बुलाता हूँ"),
    _f("sentence start", "first",
       "{n} का [x:प्रवेश पत्र|अंक पत्र|राशन कार्ड|जन्म प्रमाण पत्र] डाउनलोड नहीं हो रहा",
       "आवेदन संख्या बिना खाली जगह के लिखिए। {n} की पुरानी रसीद पर पूरी संख्या मिलेगी।",
       "हो गया, धन्यवाद"),
    _f("sentence start", "first",
       "{n} कह <रहा/रही> है कि नोटिस [x:तीस|साठ|पैंतालीस|नब्बे] दिन का होता है। क्या यह सही है?",
       "समझौते के बिंदु 9 में एक महीना लिखा है, दोनों पक्षों के लिए।",
       "{n} को यही दिखाता हूँ"),
    _f("sentence start", "family",
       "{n} ने किराये की रसीद नहीं दी, तीन महीने हो गए",
       "किरायेदार को रसीद का हक़ है। {n} को लिखकर दीजिए और [x:बैंक का सबूत|तारीखें|रकम|भुगतान का संदेश] साथ लगाइए।",
       "ठीक है, {n} के नाम एक पत्र लिख दो"),
    _f("list of people", "first first first",
       "बैठक में उपस्थित: {f}, {f2}, {f3}\nविषय: [x:पानी की टंकी|लिफ़्ट|पार्किंग|सफ़ाई]\nनिर्णय: {n2} दो जगह से दाम पूछकर बताएँगे।\n\nइसका सार एक पंक्ति में लिखो",
       "{n2} [=x] के लिए दो जगह से दाम पूछकर बताएँगे।", sex="", words=False),
    _f("list of people", "first first",
       "राशन कार्ड में {n} और {n2} का नाम जोड़ना है, कौन से कागज़ लगेंगे?",
       "दोनों के आधार की प्रति और [जन्म प्रमाण पत्र|स्कूल का पत्र|विवाह प्रमाण पत्र]।",
       "{n2} का है, {n} का बनवाना पड़ेगा"),
    _f("list of people", "first first first",
       "मैं, {n}, {n2} और {n3} साथ जा रहे हैं। चार लोगों का [x:किराया|टिकट|खाने का खर्च|कमरे का किराया] कुल 3600 है, एक का कितना?",
       "900 रुपये।",
       "{n3} ने 600 पहले दे दिए थे, वह घटा दो"),
    _f("possessive or title", "first",
       "{n} जी का [x:चेक|पत्र|फ़ॉर्म|जवाब] आया क्या?",
       "अभी नहीं। {n} जी ने शाम तक भेजने को कहा था।",
       "एक बार {n} जी को याद दिला दीजिए"),
    _f("possessive or title", "first",
       "{n} <भैया/दीदी> ने कहा कि घर की [x:पुताई|मरम्मत|सफ़ाई|बिजली का काम] मकान मालिक कराएगा। समझौते में लिखा है क्या?",
       "समझौते में लिखा है कि छोटा काम किरायेदार का और बड़ा काम मालिक का है।",
       "मैं {n} <भैया/दीदी> को बता देता हूँ"),
    _f("possessive or title", "title",
       "डॉ {n} ने पर्चे पर 'आवश्यकतानुसार' लिखा है, क्या दवा रोज़ लेनी है?",
       "नहीं, केवल ज़रूरत पड़ने पर, जैसे [दर्द|बुखार|खाँसी] होने पर।",
       "डॉ {n} तो दो बार कह रहे थे"),
    _f("possessive or title", "family",
       "{n} सर ने [x:परियोजना|कॉपी|फ़ाइल|रिपोर्ट] वापस कर दी, कहा प्रारूप गलत है",
       "प्रारूप सूचना में है: पहले पन्ने पर नाम और कक्षा, फिर विषय सूची।",
       "{n} सर हर साल प्रारूप बदल देते हैं"),
    _f("possessive or title", "family",
       "{n} साहब की दुकान से [x:पंखा|हीटर|मिक्सर|टीवी] लिया था, गारंटी कार्ड पर मुहर नहीं है",
       "बिल लेकर दुकान जाइए, {n} साहब मुहर लगा देंगे।",
       "और अगर {n} साहब न मानें?"),
    _f("e-mail greeting or signature", "first",
       "सेवा में,\nप्रधानाचार्य महोदय\n\nमुझे [x:दो|तीन|चार|पाँच] दिन का अवकाश चाहिए।\n\nआपका आज्ञाकारी छात्र,\n{f}\n\nइसमें क्या कमी है?",
       "अवकाश का कारण, तारीख और कक्षा लिखना बाकी है।",
       "{n} सातवीं में है, कारण बहन की शादी", sex="m"),
    _f("e-mail greeting or signature", "first",
       "इसे विनम्र बना दो:\n\n{n} जी, [x:किराया|भुगतान|पैसा|सामान] अभी तक नहीं मिला। आज ही भेजिए।",
       "नमस्ते {n} जी, [=x] अभी तक नहीं मिला है। हो सके तो आज भेज दीजिए। धन्यवाद।",
       "बढ़िया, {n} जी बुरा नहीं मानेंगे"),
    _f("e-mail greeting or signature", "first",
       "मेरे ऑर्डर में [x:कुर्ते|जूते|चादर|स्वेटर] का साइज़ गलत आया है, बदल दीजिए\n{n}",
       "नमस्ते {n} जी, अनुरोध दर्ज हो गया है। सामान परसों लिया जाएगा।",
       "धन्यवाद\n{n}"),
    _f("", "first",
       "{n} को समझौते का बिंदु [x:3|6|8|12] समझ नहीं आया, आसान भाषा में बताओ",
       "अगर कोई एक महीना पहले नहीं बताता, तो एक महीने का किराया जमा राशि से कटेगा।",
       "ठीक, {n} को यही भेज रहा हूँ"),
    _f("", "first",
       "कल {n} का फ़ोन आया था [x:ऋण|दाखिले|नौकरी|बीमे] के बारे में, कौन से कागज़ चाहिए थे?",
       "पत्र में तीन लिखे हैं: पहचान पत्र, फ़ोटो और बैंक का विवरण।",
       "हाँ, {n} ने भी यही तीन बताए थे"),
    _f("", "first",
       "केक पर '{n} को बधाई' लिखवाना है, [x:लाल|नीले|सफ़ेद|हरे] रंग से",
       "लिख दिया। कितने लोगों के लिए चाहिए?",
       "बीस। बिना अंडे का हो, {n} अंडा नहीं <खाता/खाती>"),
    _f("", "first",
       "मैंने {n} को 5000 रुपये उधार दिए हैं, लिखित में क्या होना चाहिए?",
       "रकम, तारीख, लौटाने का दिन और दोनों के हस्ताक्षर।",
       "{n} [दोस्त है|रिश्तेदार है|दफ़्तर से है], गवाह भी चाहिए क्या?"),
    _f("", "first",
       "बिल {n} के नाम पर है पर भुगतान मैंने किया, [x:कर|बीमे|दफ़्तर|बैंक] में कौन दिखा सकता है?",
       "जिसके नाम पर बिल है, यानी {n}। आप भुगतान का सबूत रखिए।",
       "यह तो {n} का फ़ायदा हो गया"),
    _f("", "first",
       "अगर {n} जमा राशि वापस न करे तो क्या करूँ?",
       "पहले लिखित सूचना दीजिए और [पंद्रह|सात|तीस] दिन का समय दीजिए। समझौते में {n} ने एक महीने का वादा किया है।",
       "{n} फ़ोन भी नहीं <उठाता/उठाती>"),
    _f("", "family",
       "यह {n} कौन है जिसका नाम [x:खाते|बिजली के बिल|बैनामे|नक्शे] पर है?",
       "कागज़ के अनुसार {n} पहले मालिक थे, 2015 में बेच दिया।",
       "तो नाम बदलवाने के लिए {n} से मिलना पड़ेगा"),
    _f("", "family",
       "{n} से पूछ लीजिए, अनुबंध उन्होंने ही बनाया था",
       "ठीक है, {n} को लिखता हूँ। प्रश्न क्या है?",
       "[x:जुर्माने|पार्किंग|जमा राशि|नोटिस] वाली पंक्ति क्यों जोड़ी गई"),
    _f("", "family",
       "कल {n} आए थे [x:गैस|पानी का मीटर|बिजली का तार|पाइप] देखने, 350 रुपये लिए और रसीद नहीं दी",
       "सूची में यह जाँच मुफ़्त है। {n} को रसीद देनी चाहिए थी।",
       "अब {n} फ़ोन नहीं उठा रहे"),
    _f("", "role",
       "कल {f} आए थे [x:पंखा|कूलर|गीज़र|फ़्रिज] ठीक करने, 350 रुपये लिए और रसीद नहीं दी",
       "सूची में यह काम मुफ़्त है। {s} को रसीद देनी चाहिए थी।",
       "अब {s} फ़ोन नहीं उठा रहे", sex="m"),
    _f("in passing", "role",
       "बैठक के विवरण में {f} को संयोजक लिखा है, इसका मतलब?",
       "जो बैठक बुलाता है और विषय तय करता है। अगली बैठक भी {s} ही बुलाएँगे।",
       "अच्छा, तभी {s} [सुबह से|कल से|दो दिन से] सबको फ़ोन कर रहे हैं", sex="m"),
    _f("", "role",
       "मकान {f} के नाम पर है। किरायानामा उनके साथ बनेगा या उनके बेटे के साथ?",
       "जिनके नाम पर मकान है, यानी {s} जी के साथ।",
       "{s} जी तो [गाँव|दुबई|पुणे] में रहते हैं", sex="m"),
]

# ------------------------------------------------------------------------------------------- phrases, in English

_PHRASES_EN = [
    # job titles and roles
    _q("roles and job titles",
       "what does a [x:Senior Tenant Officer|Lettings Manager|Tenancy Support Officer|Housing Benefit Officer|Block Manager] do? the letter is signed 'on behalf of the [=x]'",
       "It's the person at the housing office who deals with your tenancy. You can write to the [=x] at the address on the letter.",
       "so not the landlord. ok"),
    _q("roles and job titles",
       "ask the [x:caretaker|landlord|estate agent|site manager|housekeeper] about it",
       "I can draft a message to the [=x]. What should it say?",
       "that the light in the hall is out again"),
    _q("roles and job titles",
       "who has to sign first, the [x:buyer or the seller|landlord or the tenant|lender or the borrower|employer or the employee]?",
       "The contract doesn't say. Usually both sign on the same day, and each keeps a copy."),
    _q("roles and job titles",
       "Is the [x:Company Secretary|Finance Director|Head of Operations|Data Protection Officer|Vice Chair] allowed to approve this, or only the Board?",
       "According to section 4, the [=x] can approve amounts under 5,000. Anything above goes to the Board."),
    _q("roles and job titles",
       "the [x:ward sister|duty nurse|matron|consultant|registrar] said it would be free but it's on the bill",
       "Ask the billing desk to check that line, and mention which ward you were on and on which day.",
       "[x2:maternity|cardiology|the children's ward|day surgery], last thursday"),
    _q("roles and job titles",
       "difference between [x:Head Teacher and Principal|Deputy Head and Head of Year|Form Tutor and Class Teacher|School Nurse and First Aider] on this form?",
       "Two different boxes. You can leave one empty if your school doesn't have both."),
    _q("roles and job titles",
       "my [x:neighbour|flatmate|manager|childminder|lodger] got the same letter, is that normal",
       "Yes, the letter went to everyone at the address or on the list.",
       "ok i'll tell [him|her|them]"),
    _q("roles and job titles",
       "Reports to: [x:Regional Sales Manager|Senior Project Lead|Chief Technology Officer|Store Supervisor|Assistant Cook]\nLocation: Head Office\nHours: 37.5\n\nis this full time",
       "Yes. 37.5 hours a week is what the contract calls full time."),
    _q("roles and job titles",
       "does 'child' in the policy mean under [x:16|18|14|21]? mine turns that age in spring",
       "The policy says a child is anyone under [=x] on the first day of cover, so yours stays covered until the renewal."),
    _q("roles and job titles",
       "the [x:driver|porter|baker|gardener|cook] wants to be paid in cash, does the agreement allow it",
       "It does, but the [=x] has to sign for the money every time."),
    _q("roles and job titles",
       "[x:mum|grandma|my aunt|my cousin] needs a wheelchair at the hospital, does the letter say who to call",
       "Yes, the porters' desk, a day before. The number is at the bottom of the second page.",
       "ok will do it after lunch"),
    _q("roles and job titles",
       "Landlord says no, agent says yes. who decides about the [x:pet|satellite dish|second key|new tenant]?",
       "The landlord. The agent only passes messages on, unless the contract gives the agent that power."),
    _q("roles and job titles",
       "Tell [x:Reception|Security|Payroll|Facilities|Housekeeping] the printer room is locked again",
       "Message sent to [=x]. Anything else?"),
    # groups
    _q("groups of people",
       "Do [x:tenants|leaseholders|guarantors|subletters|new parents] have to come to the meeting on Monday?",
       "No. The notice says they are welcome, but only owners can vote."),
    _q("groups of people",
       "write to [x:all parents|the residents|all staff|the volunteers|Year 6 families] that the hall is closed on friday",
       "Dear all,\n\nThe hall will be closed this Friday. We're sorry for the trouble.\n\nThank you",
       "add that it opens again on [saturday|monday|sunday morning]"),
    _q("groups of people",
       "what's the discount for [x:Seniors|Students|Key Workers|Carers|Members]?",
       "[10|15|20] percent, Monday to Thursday. [=x] have to show a card at the till."),
    _q("groups of people",
       "Present: [x:six owners, two tenants|the full committee|four parents, one governor|all board members]\nApologies: none\nQuorum: yes\n\nwhat is a quorum",
       "The number of people who have to be there so that decisions count."),
    # headings
    _q("headings in title case",
       "[x:Rent And Other Charges|Your Rights And Duties|Repairs And Maintenance|Ending The Agreement Early|Use Of Common Areas]\n\nsummarise this section",
       "It has three points: who pays, when, and what happens if somebody doesn't.",
       "thx, now the next one, [=x:Pets And Visitors|Notices|Keys And Locks|Return Of Deposit|Storage And Bicycles]"),
    _q("headings in title case",
       "what comes after '[x:Terms And Conditions|Scope Of Work|Summary Of Benefits|Notice Of Meeting]' in this file?",
       "\"[=x:Privacy Notice|Price And Payment|What Is Not Covered|Matters Arising]\", on the next page."),
    _q("headings in title case",
       "Is there a chapter called '[x:Safe Working At Height|Dignity At Work|Lone Working|Hot Works Permit|Bring Your Own Device]' in the handbook?",
       "Yes, it's chapter [4|7|9|12], two pages long."),
    _q("headings in title case",
       "[x:Any Other Business|Matters Arising|Date Of Next Meeting|Welcome And Introductions]\n\nwhat goes under this heading in minutes",
       "[=x:Small things that weren't on the agenda.|News about points from the last meeting.|When and where you meet again.|Who opened the meeting and who was new.]"),
    _q("headings in title case",
       "Please rename the file to '[x:Spring Newsletter Final|Winter Timetable New|Summer Fair Budget|Autumn Term Dates]'",
       "Done. The old name is in the history if you need it."),
    # form labels
    _q("form labels",
       "Name of [x:Applicant|Policyholder|Account Holder|Next of Kin|Guarantor]:\nRelationship:\nSignature:\n\nwhat do i write under relationship",
       "How you are related to the person the form is about, for example parent, partner or friend."),
    _q("form labels",
       "[x:First Name|Surname|Middle Name|Maiden Name|Preferred Name]: ________\n\nis this one required? there's no star",
       "No. Only the fields with a star are required."),
    _q("form labels",
       "Child's Name:\nClass:\nTeacher:\nAllergies: [x:Nuts|Milk|Eggs|Penicillin|None]\n\nthe form came back empty except for allergies, who fills in the rest",
       "A parent or guardian, before the first day."),
    _q("form labels",
       "it says 'Signed by the [x:Witness|Trustee|Executor|Landlord|Carer]' and then a line. can i sign there",
       "Only if that is you. The [=x] can't be one of the two people making the agreement."),
    _q("form labels",
       "Date Of [x:Issue|Entry|Discharge|Completion|Purchase]: 3 March\nPrepared By: Front Desk\nChecked By: Night Team\n\nwhich date counts for the refund",
       "The date at the top. The refund has to be asked for within 30 days of it."),
    _q("form labels",
       "Emergency Contact 1:\nEmergency Contact 2:\n\ncan both be [x:grandparents|neighbours|colleagues|friends]",
       "Yes, as long as they are adults and can be reached during the day."),
    _q("form labels",
       "Title: Mr / Mrs / Ms / Dr / Other\n\ndo i have to choose one for a [x:hotel booking|library card|bank form|parking permit]",
       "No, you can choose \"Other\" or leave it."),
    # abbreviations
    _q("abbreviations",
       "what is [x:AST|HMO|EPC|PCN|SLA|TBC] on page 1",
       "[=x:Assured shorthold tenancy, the usual kind of rental contract in England.|House in multiple occupation: several people who aren't one family share a home.|Energy performance certificate. It shows how much energy the home uses.|Penalty charge notice, a parking fine.|Service level agreement: how fast they promise to answer.|To be confirmed.]"),
    _q("abbreviations",
       "the bill says [x:OPD|ICU|ECG|MRI|OT] charges, 2 units??",
       "[=x:Outpatient department: visits without staying overnight.|Intensive care unit, charged per day.|A test of the heart's rhythm, done twice.|A scan. Two units means two parts of the body.|Operating theatre, charged per hour.]"),
    _q("abbreviations",
       "[x:NB|PTO|RSVP|FAO|PS] at the bottom of the letter, what's that",
       "[=x:\"Note well\": something important follows.|\"Please turn over\": there is more on the back.|They want to know if you're coming.|\"For the attention of\": who should read it.|An extra line added after the letter was finished.]",
       "ah ok thanks"),
    _q("abbreviations",
       "meeting notes say 'AOB, TBC, EOD'. [im new here|please translate|what language is this lol|??]",
       "Any other business, to be confirmed, end of day."),
    # broken lines of a PDF
    _q("broken lines from a PDF",
       "The Tenant shall pay the Rent on the first day of each\nmonth. The Land-\nlord may [x:enter the Property|increase the Rent|keep the Deposit|end the Agreement] only after giving\nNotice in Writ-\ning.\n\nplain english pls",
       "You pay on the 1st of the month. The landlord has to write to you before he can do that."),
    _q("broken lines from a PDF",
       "Grant of\nLease\nThe Landlord lets the Premises to the Ten-\nant for a Term of [x:One|Two|Three|Five]\nYears\n\nhow long is it",
       "[=x:One year.|Two years.|Three years.|Five years.]"),
    _q("broken lines from a PDF",
       "Patients Must Bring\nReferral Letter Insurance Card\nList Of Medi-\ncines [x:Reading Glasses|Slippers|Old X-Rays|A Small Snack]\n\nis this one list or two",
       "One list with four things. The line breaks come from the PDF."),
    _q("broken lines from a PDF",
       "Page 3 of 9\nHoliday Entitle-\nment Bank Holidays Easter\nMonday [x:May Day|Boxing Day|New Year's Day|Good Friday] Sick\nPay\n\ncan you put this back in order",
       "- Holiday entitlement\n- Bank holidays: Easter Monday, [=x]\n- Sick pay"),
    _q("broken lines from a PDF",
       "Annual General\nMeeting Village Hall\n7 pm Chair's\nReport Treasurer's\nReport [x:Election Of Officers|Garden Prize|Hall Repairs|Summer Fair]\nTea And\nCoffee\n\nwhen does it start",
       "At 7 pm in the village hall."),
    _q("broken lines from a PDF",
       "This Policy does not cov-\ner Loss caused by [x:Frost|Moths|Rust|Rising Damp] Wear\nAnd Tear or Acts Of\nWar\n\nso is my wardrobe covered",
       "Not if the damage came from one of the things listed there. A burst pipe would be covered."),
    # tables
    _q("tables copied into the chat",
       "Item\tQty\tPrice\n[x:Basil Pot|Olive Bread|Ginger Tea|Cherry Jam|Rose Soap]\t2\t3.00\nDelivery\t1\t2.50\n\ndid you charge delivery twice",
       "No, delivery is on the bill once."),
    _q("tables copied into the chat",
       "Day      Lunch\nMonday   [x:Fish Pie|Lentil Soup|Chicken Rice|Cheese Toast]\nTuesday  Pasta Bake\nFriday   Cook's Choice\n\nwhats for lunch on monday",
       "[=x]."),
    _q("tables copied into the chat",
       "Role            Grade  Leave\nTeam Leader     [x:C|D|B|E]      28\nClerk           B      25\nTrainee         A      25\n\nhow many days does a clerk get",
       "25 days."),
    _q("tables copied into the chat",
       "Ward: [x:Maple|Sunflower|Bluebell|Oak|Cedar]\nBed Charge   3 nights   1,200\nPharmacy     -          85\nTotal                   1,285\n\nwhat's in pharmacy",
       "The medicines you got during the stay. The bill doesn't list them one by one."),
    _q("tables copied into the chat",
       "Plan,Monthly,Data\nSilver,8,5 GB\n[x:Gold|Pearl|Ruby|Amber],12,20 GB\nDiamond,20,No limit\n\nwhich is best for one person",
       "[=x] is enough for most people. Diamond only pays off if you watch a lot of video on the go."),
    # months, weekdays, numbers
    _q("months, weekdays and numbers",
       "is the rent due in [x:April|May|June|August] or do we get that month free",
       "The first month is free, so the rent starts the month after.",
       "so nothing in [=x]. lovely"),
    _q("months, weekdays and numbers",
       "can we move it from [x:monday|friday|wednesday|sunday] to thursday",
       "Yes, thursday at the same time is free. Shall I move it?",
       "yes and tell everyone in the team"),
    _q("months, weekdays and numbers",
       "May I hand it in on [x:Tuesday|the Friday after|Monday Week|Easter Monday]? The notice says March.",
       "Yes. \"March\" means any working day of the month."),
    _q("months, weekdays and numbers",
       "april, may or june, when does the [x:notice period end|discount stop|new term start|probation end]? i signed on 12 march, three months",
       "In June, on the 12th."),
    _q("months, weekdays and numbers",
       "Closed [x:Good Friday|Boxing Day|Whit Monday|New Year's Eve] and the first Sunday of every month. are you open tomorrow",
       "Yes, tomorrow is a normal day, 9 to 6."),
    _q("months, weekdays and numbers",
       "is it Seven or Eleven days? the letter says '[x:seven (11)|eleven (7)|seven/11|Eleven, 7] days'",
       "It contradicts itself. Ask them in writing which one counts."),
    # food
    _q("food",
       "is the [x:Shepherd's Pie|Fisherman's Soup|Autumn Crumble|Farmhouse Loaf] on the canteen menu gluten free",
       "No, it's marked with a G.",
       "shame. anything else warm?"),
    _q("food",
       "the [x:rosemary|olive|saffron|ginger|poppy seed] bread was stale, can i get my money back",
       "Yes, bring the receipt or a photo of the label within three days.",
       "i have the label, it says baked on sunday"),
    _q("food",
       "do you have [x:basil|sage|mint|dill|bay leaves] and brown rice",
       "Both. The herbs are next to the salad, the rice is in the third aisle."),
    _q("food",
       "swap the [x:Cherry Tomatoes|Honey Mustard|Clementines|Baby Spinach|Rainbow Carrots] for something else pls, they were out of date last time",
       "Done. Anything else to change before [Friday|Sunday|tomorrow]?"),
    # plants, animals, colours
    _q("plants",
       "who has to cut the [x:holly|ivy|laurel|willow|hazel] by the fence? it grows from their side",
       "The one whose land the roots are on. You may cut what hangs over, up to the border."),
    _q("plants",
       "[x:lily|iris|tulip|crocus|snowdrop] bulbs, pack of 10, half of them were soft",
       "We're sorry! We can send a new pack or refund you.",
       "new pack please, can you send it before [the weekend|friday|the first frost]"),
    _q("plants",
       "is [x:Lily|Poppy|Jasmine|Heather|Fern] a problem for cats? it's in the planting plan for the yard",
       "Lilies are very dangerous for cats. The plan has none by the door, but you can ask for a different plant."),
    _q("animals",
       "there's a [x:robin|wren|raven|jay|swift] nesting under the roof. can they still start the building work",
       "Not at that spot. Nests in use are protected until the young have left."),
    _q("animals",
       "Lease says 'No Exotic Animals'. is a [x:Parrot|Gecko|Hedgehog|Ferret] exotic?",
       "The lease doesn't say what counts, so ask the landlord before you buy one."),
    _q("animals",
       "how much is the [x:Puppy|Kitten|Bunny|Senior Dog] Starter Box and whats in it",
       "It has food for two weeks, a blanket and a toy. The price is on the shelf label, and members pay less."),
    _q("colours",
       "ordered [x:Olive Green|Coral Pink|Dusty Rose|Ivory White|Sandy Brown], got something else. can i swap",
       "Yes, within 30 days, if the tin is closed."),
    _q("colours",
       "keep the [x:green|white|pink|brown|blue] copy or send it back?",
       "Keep it. The other one goes back to the office."),
    _q("colours",
       "the light on the meter is [x:Amber|Red|Green|Violet] now. good or bad",
       "[=x:It means the battery is getting low.|It means there is a fault. Please call the number on the lid.|Good, everything is working.|It is searching for the network. Wait ten minutes.]"),
    # products
    _q("products",
       "is the [x:Family Saver Pack|Silver Plus Plan|Winter Warmer Duvet|Easy Clean Kettle|Little Explorer Tent] still on offer",
       "Until Sunday, in all shops and online.",
       "ok pls keep one for me till [tomorrow|saturday|the evening]"),
    _q("products",
       "my [x:Smart Doorbell|Baby Monitor|Slow Cooker|Hair Dryer|Bluetooth Speaker] stopped working after a week",
       "Please unplug it for a minute first. If that doesn't help, we'll exchange it.",
       "did that. twice"),
    _q("products",
       "does [x:Excel|WhatsApp|Google Drive|Android|Bluetooth] cost extra on the work phone",
       "No, the policy lists it under free software."),
    _q("products",
       "Cook's Helper, Mother's Choice, Baker's Pride: which of these flours is [x:wholemeal|gluten free|for bread|the cheapest]",
       "The label on the shelf shows it with a small sign. I'd check the back of the pack too."),
    # places and organisations
    _q("places and organisations",
       "is the [x:Lincoln|Chester|Preston|Chelsea|Brighton] branch open on saturday",
       "Yes, from 10 to 4.",
       "and does it have parking"),
    _q("places and organisations",
       "Does the travel policy cover [x:Jordan|Georgia|India|Kenya|Cuba]?",
       "Yes, for trips up to 30 days. You need to tell HR two weeks before."),
    _q("places and organisations",
       "which form goes to the [x:City Council|Tax Office|Rent Tribunal|Student Union|Housing Association]?",
       "The long one with the grey box on top. The short one stays with you."),
    _q("places and organisations",
       "the viewing at [x:Rose Cottage|Willow Court|Sunny Bank|Park View|Orchard House] is it today",
       "It's in the calendar for tomorrow at five.",
       "phew"),
    _q("places and organisations",
       "[x:Hope Community Centre|Grace Baptist Church|New Dawn Shelter|Good Shepherd Nursery|Faith In Action] wants the hall on Sunday. Is it free?",
       "Free until two. After that the choir has it."),
    _q("places and organisations",
       "is it one or two nights in [x:paris|sydney|austin|florence|vienna] in the travel plan",
       "Two nights, then you travel on wednesday.",
       "ok, there's no hotel for [=x] yet btw"),
    # school subjects
    _q("school subjects",
       "[x:History|Drama|Music|Art|Religious Studies] or Geography, can my son take both?",
       "No, they are in the same block. He can choose one, and one more from block B."),
    _q("school subjects",
       "report says 'Maths: Secure. [x:English|Science|French|Computing]: Emerging.' what is emerging",
       "It means just starting to get there. Secure means it's fine."),
    _q("school subjects",
       "is [x:art|drama|chess|choir] club on the same form as breakfast club",
       "No, clubs after school have their own form, the yellow one."),
    # the words that are names elsewhere
    _q("name words as words",
       "Hope this finds you well. Will the [x:deposit|key|parking card|garden] be part of the new contract?",
       "Yes, nothing changes there."),
    _q("name words as words",
       "is there a grace period or do they charge me [x:right away|on the first day|from day two|the same day]",
       "There is a grace period of five days. After that there's a late fee."),
    _q("name words as words",
       "they acted in bad faith if you ask me. what does [x:'good faith'|'mutual trust'|'fair dealing'|'due care'] mean in clause 9",
       "That both sides are honest with each other and don't hide problems."),
    _q("name words as words",
       "Mark the box if you want a [x:Grant|Bill By Post|Penny Rounding|Gift Card]. do i mark it or not",
       "Only if you want it. If you leave the box empty, nothing changes."),
    _q("name words as words",
       "Joy! the refund came. but it's [x:a penny|ten|a few cents|two] short",
       "Good news, mostly. The difference may be the card fee."),
    _q("name words as words",
       "Precious items must be declared. is a [x:ruby ring|pearl necklace|crystal vase|silver spoon set] precious or not",
       "Anything worth more than 500 counts, so probably yes."),
    _q("name words as words",
       "what's the gift policy? [x:a supplier sent wine|somebody gave me chocolates|a client sent flowers|we got a hamper]",
       "Gifts under 50 are fine. Tell your manager if it's more."),
    _q("name words as words",
       "Witness signature, evidence of income, previous address. [x:which of these can i skip|do they need all three|is that normal for a garage|what counts as evidence]",
       "All three are marked with a star, so none can be left out. Pay slips count as evidence."),
    _q("name words as words",
       "Goodwill payment of [x:50|100|75|30], 'without admission of fault'. so do they admit it or not",
       "No. They pay to be friendly but say it isn't their fault. You can still disagree."),
    _q("name words as words",
       "Patience is running out here. third [x:email|call|letter|visit] and no answer",
       "I'm sorry. The complaints page says they must answer within 14 days. After that you can go to the ombudsman."),
    _q("name words as words",
       "Frank answer please: is the [x:rent|quote|salary|fee] fair",
       "It's a little above what the other papers in this folder show."),
    _q("name words as words",
       "Will Power Of Attorney end when i [x:move|get married|turn 65|sell the house]?",
       "No. It ends when you cancel it in writing."),
    _q("name words as words",
       "Sue the landlord or wait? he kept the [x:deposit|last month's rent|key money|furniture]",
       "Write to him first and give him two weeks. The letter helps you later if you do go to court."),
    _q("name words as words",
       "Dawn till dusk, that's what the notice says about the [x:drilling|roof work|road works|film shoot]. is it allowed",
       "Most places only allow noisy work from 8 to 6. The council's page has the exact hours."),
    _q("name words as words",
       "how many miles can i claim? the sheet says [x:45p|30 cents|40p|52 cents] a mile",
       "As many as you drove for work, not the way from home to the office."),
    _q("name words as words",
       "Case closed, it says. but i never got a [x:reply|cheque|call|decision]",
       "You can ask them to open it again. Write the case reference in the first line."),
    _q("name words as words",
       "Justice moves slowly lol. any progress on the [x:claim|appeal|permit|visa]?",
       "The last note says it's waiting for one more document."),
    _q("name words as words",
       "pretty sure the [x:summer|winter|autumn|spring] rate is lower, can you check",
       "You're right, it is 10 percent lower."),
    # greetings and signatures without anybody
    _q("letters without a name",
       "Dear [x:Tenant|Parent|Customer|Resident|Colleague],\n\nThe water will be off on Monday from 9 to 12.\n\nKind regards,\nThe Office\n\nshorter please",
       "No water on Monday, 9 to 12."),
    _q("letters without a name",
       "Hi team,\n\nplease send me your [x:time sheets|holiday wishes|receipts|t-shirt sizes] by noon.\n\nThanks,\nHR\n\ndoes this sound rude",
       "It's fine. \"Thank you in advance\" would make it a bit softer."),
    _q("letters without a name",
       "Yours faithfully,\n[x:Customer Care|Accounts Department|Admissions Office|Claims Team]\n\nshould it be faithfully or sincerely",
       "\"Faithfully\" fits when the letter starts with \"Dear Sir or Madam\"."),
    _q("letters without a name",
       "To Whom It May Concern\n\nis that ok for a [x:reference|visa letter|complaint|cover letter]",
       "Yes, if you don't know who will read it."),
]

# ----------------------------------------------------------------------------------- phrases, in Hinglish and in Hindi

_PHRASES_HL = [
    _q("roles and job titles",
       "[x:makaan malik|kirayedar|society secretary|chowkidar|thekedar] ka sign kahan aayega is agreement mein",
       "Aakhri panne pe, neeche right side. Left side doosri party ke liye hai."),
    _q("roles and job titles",
       "ye [x:Assistant Housing Officer|Junior Accounts Executive|Branch Operations Manager|Field Verification Officer] kya karta hai, letter usi ne bheja hai",
       "[=x] aapka case dekhta hai. Jawab usi office ke pate pe bhejna hai.",
       "ok toh manager ko bhejne ki zaroorat nahi"),
    _q("roles and job titles",
       "[x:vakil|plumber|darzi|halwai|pandit ji] ki fees isme add hai kya",
       "Nahi, woh alag se hai. List mein sirf hall aur saaman ka kharcha hai."),
    _q("roles and job titles",
       "form mein '[x:Father/Guardian|Mother/Guardian|Local Guardian|Head of Family]' likha hai, dadi sign kar sakti hain?",
       "Haan, agar bachcha unke saath rehta hai. Rishta bhi likhna hoga."),
    _q("roles and job titles",
       "[x:class teacher|principal madam|warden|coach sir|bus wali didi] ne bola form kal tak do. circular mein toh friday likha hai",
       "Circular mein Friday hi hai. Phir bhi kal de denge toh accha rahega."),
    _q("roles and job titles",
       "Buyer aur Seller dono ko [x:stamp paper|GST|registration|brokerage] ka paisa dena hai kya",
       "Agreement mein aadha aadha likha hai."),
    _q("roles and job titles",
       "[x:gram pradhan|sarpanch|tehsildar|munshi] ka sign wala kagaz bhi chahiye kya",
       "Haan, list mein number 3 pe hai. Uske saath mohar bhi honi chahiye."),
    _q("roles and job titles",
       "[x:mummy|papa|dadi|bhaiya|didi] ne bola form sunday ko bharenge, last date kab hai",
       "Form pe shukravar likha hai, toh sunday tak der ho jayegi."),
    _q("roles and job titles",
       "[x:malik|warden|manager|driver bhaiya|guard uncle] ne bola gate 10 baje band, notice mein 11 likha hai",
       "Notice mein 11 hi hai, 1 tarikh se. Ho sakta hai unhe purana time yaad ho."),
    _q("groups of people",
       "sabhi [x:kirayedar|sadasya|abhibhavak|vidyarthi|karmchari] ko 2 tarikh ko aana hai kya",
       "Notice mein \"sabhi\" likha hai, par haaziri sirf ek ghar se ek ki lagegi."),
    _q("groups of people",
       "[x:Senior Citizen|Divyang|Student|Ladies|Bachelor] quota mein form kab tak bhar sakte hain",
       "Mahine ki aakhri tarikh tak, online ya counter pe."),
    _q("headings in title case",
       "\"[x:Kiraya Aur Jama Rashi|Niyam Aur Shartein|Suchna Avdhi|Marammat Ki Zimmedari]\" wale section mein kya likha hai",
       "Teen baatein hain: kaun dega, kab dega, aur der hui toh kya hoga.",
       "bas itna hi? 4 page ka hai"),
    _q("headings in title case",
       "Loan ke paper mein [x:Schedule Of Charges|Fair Practice Code|Mode Of Repayment|Most Important Terms] kahan hai",
       "Page 11 se shuru hota hai, table ke neeche."),
    _q("headings in title case",
       "'[x:Annual Day Celebration|Parents Teacher Meeting|Winter Break Homework|Fee Structure Revised]' wala circular hindi mein bata do",
       "Mukhya baat: tareekh badal gayi hai, aur school 10 baje khulega."),
    _q("form labels",
       "Pita Ka Naam:\nMata Ka Naam:\nJanm Sthan:\n\n[x:janm sthan|teesri line|aakhri khane|neeche wale] mein gaon likhu ya zila",
       "Dono likh sakte hain, pehle gaon phir zila."),
    _q("form labels",
       "Applicant Name: ____\nRelation: [x:S/O|D/O|W/O|C/O] ____\n\nye beech wala kya hai",
       "[=x:\"Son of\", yaani kiske bete.|\"Daughter of\", yaani kiski beti.|\"Wife of\", yaani kiski patni.|\"Care of\", yaani kiske pate pe.]"),
    _q("form labels",
       "'Naam Of Nominee' khali chhod sakte hain kya? [x:PF|bank|insurance|post office] ka form hai",
       "Chhod sakte hain, par baad mein claim mein dikkat aati hai. Bhar dena accha hai."),
    _q("form labels",
       "Nominee's Age:\nGuardian (If Minor):\n\nminor matlab? [x:mera beta 17 ka hai|beti 12 ki hai|bhatija 18 ka hai|pota 5 ka hai]",
       "18 saal se kam. Us case mein guardian wala khana bhi bharna hota hai."),
    _q("abbreviations",
       "bill mein [x:CGST|SGST|MRP|TDS|HSN] kya hota hai yaar",
       "[=x:Tax ka woh hissa jo centre ko jata hai.|Tax ka woh hissa jo state ko jata hai.|Sabse zyada daam jo dukaan le sakti hai.|Tax jo pehle hi kaat liya jata hai.|Saaman ki kism ka code.]"),
    _q("abbreviations",
       "[x:NOC|TC|RC|PAN] kab tak milega? letter samajh nahi aaya",
       "Letter mein 15 din likha hai, uske baad office se poochhna hai."),
    _q("abbreviations",
       "parche pe [x:BD|TDS|HS|OD] likha hai dawai ke aage",
       "[=x:Din mein do baar.|Din mein teen baar.|Raat ko sone se pehle.|Din mein ek baar.]",
       "khaane ke baad na?"),
    _q("broken lines from a PDF",
       "Kirayedar Har Ma-\nhine Ki [x:Paanch|Saat|Das|Ek] Tarikh Tak Ki-\nraya Dega Anya-\ntha Jurmana\n\nye pdf se copy kiya, theek se likh do",
       "Kirayedar har mahine ki [=x:paanch|saat|das|ek] tarikh tak kiraya dega, anyatha jurmana."),
    _q("broken lines from a PDF",
       "Sale Deed\nKhasra Khatauni Ki\nNakal [x:Aam Ka Bagicha|Purana Kuan|Pakka Makan|Khali Zameen] Uttar\nDisha Mein Sadak\n\nisme kya bik raha hai",
       "Zameen, jiske saath \"[=x]\" bhi likha hai. Uttar mein sadak hai."),
    _q("broken lines from a PDF",
       "Discharge Summ-\nary Advice Rest For [x:Two|Three|Six] Weeks Sof-\nt Diet Review In\nOPD\n\nghar pe kya karna hai",
       "[=x:Do|Teen|Chhe] hafte aaram, halka khana, aur phir OPD mein dikhana."),
    _q("tables copied into the chat",
       "Saaman    Kitna   Daam\n[x:Gulab Jamun|Kesar Peda|Moti Laddu|Besan Barfi]   2 kg   900\nSamosa    50   750\n\ntotal kitna hua",
       "1650, delivery alag se."),
    _q("tables copied into the chat",
       "Din,Subah,Shaam\nSomvar,Poha,[x:Rajma|Kadhi|Chole|Palak Paneer]\nMangal,Upma,Khichdi\nBudh,Paratha,Pulao\n\nmangal ko shaam mein kya hai",
       "Khichdi."),
    _q("tables copied into the chat",
       "Vishay | Ank\nHindi | 78\nGanit | 64\n[x:Vigyan|Itihas|Sanskrit|Kala] | 81\n\nsabse kam kisme hai",
       "Ganit mein, 64."),
    _q("months, weekdays and numbers",
       "[x:mangal|budh|shukra|som] ko bank khula hai kya? holiday list bheji thi maine",
       "List mein us din chhutti nahi hai, toh khula hai."),
    _q("months, weekdays and numbers",
       "kiraya [x:april|june|august|january] se badhega ya abhi se",
       "Letter ke hisaab se agle saal se, abhi nahi."),
    _q("months, weekdays and numbers",
       "[x:sawan|kartik|chaitra|phalgun] mein shaadi ke hall ka rate kam hota hai kya",
       "Rate list mein season aur off season likha hai. Off season mein 20 percent kam hai."),
    _q("months, weekdays and numbers",
       "diwali ke baad wale [x:somvar|shanivar|guruvar|ravivar] ko delivery ho jayegi?",
       "Haan, us din ka slot khaali hai. Subah ya shaam?"),
    _q("food",
       "[x:kesar|elaichi|tulsi|adrak|gulab] wali chai hai kya aapke yahan, 250 gm",
       "Hai, 250 aur 500 gram dono pack mein.",
       "chhota wala do"),
    _q("food",
       "mess ke menu mein [x:Shahi Paneer|Dal Makhani|Malai Kofta|Rajma Chawal] kis din hai",
       "Shukravar ko, raat ke khaane mein."),
    _q("food",
       "[x:mishti doi|kaju katli|gajar halwa|rasmalai] kitne din chalega fridge mein",
       "Dabbe pe 5 din likha hai, kholne ke baad do din."),
    _q("plants",
       "balcony mein [x:tulsi|gulab|chameli|juhi|genda] ke gamle rakhne pe society mana kar sakti hai?",
       "Rule mein sirf railing pe rakhna mana hai. Andar rakh sakte hain."),
    _q("animals",
       "[x:billi|kabootar|bandar|gaay] ki wajah se kaanch toota, insurance dega?",
       "Policy mein paaltu janwar wala nuksaan bahar hai. Jungli ya sadak ke janwar ka likha nahi hai, company se poochhna padega."),
    _q("colours",
       "[x:lal|neela|hara|kala|safed] pen se form bhar diya, reject toh nahi hoga",
       "Form pe \"blue or black ink\" likha hai. Doosre rang mein ho toh dobara bhar dena accha rahega."),
    _q("colours",
       "website pe [x:Peacock Blue|Rani Pink|Mehendi Green|Chandan Beige] likha tha, ye toh alag hi rang hai",
       "Sorry! Photo bhej dijiye, hum exchange kar denge."),
    _q("products",
       "[x:Sasta Data Pack|Family Suraksha Plan|Bachat Combo|Happy Home Loan] mein kya kya milta hai",
       "Teen cheezein, sab brochure ke page 2 pe hain. Aapko kiske baare mein jaanna hai, daam ya sharton ke?"),
    _q("products",
       "[x:mixer|pressure cooker|geyser|cooler] ka warranty card kho gaya, bill hai",
       "Bill kaafi hai. Us par tareekh saaf dikhni chahiye."),
    _q("places and organisations",
       "[x:Shanti Nagar|Surya Nagar|Green Park|Anand Vihar|Model Town] mein delivery hoti hai kya",
       "Haan, 2 se 3 din mein.",
       "cash on delivery?"),
    _q("places and organisations",
       "ye letter [x:Bijli Vibhag|Nagar Nigam|Jal Board|Zila Parishad|Gram Panchayat] se hai ya fraud hai",
       "Letter mein mohar aur file number hai. Phir bhi paisa bhejne se pehle office jaakar poochh lijiye."),
    _q("places and organisations",
       "[x:State Bank|Post Office|Grameen Bank|Sahkari Bank] mein nominee ka form alag hota hai kya",
       "Haan, unka apna form hai, ek page ka."),
    _q("school subjects",
       "beti ko [x:Sanskrit|Computer|Home Science|Drawing|Biology] ya Maths mein se ek chunna hai, circular mein last date kya hai",
       "Is mahine ki 20 tareekh. Uske baad subject nahi badlega."),
    _q("school subjects",
       "[x:naitik shiksha|sharirik shiksha|samajik vigyan|paryavaran] ka paper kis din hai",
       "Date sheet mein aakhri din, subah 9 baje."),
    # the words that are names elsewhere
    _q("name words as words",
       "asha hai [x:refund|deposit|jawab|reply] jaldi milega, 3 hafte ho gaye",
       "Policy mein 30 din likha hai. Uske baad complaint kar sakte hain."),
    _q("name words as words",
       "khushi hui sunke ki [x:fees|kiraya|penalty|premium] nahi badhega. likhit mein hai na?",
       "Haan, notice ki doosri line mein."),
    _q("name words as words",
       "[x:loan|credit card|claim|udhaar] ki seema kitni hai is plan mein",
       "2 lakh tak, agar pichle 6 mahine ke bill time pe diye hon."),
    _q("name words as words",
       "bhavishya nidhi se [x:shaadi|ghar|ilaaj|padhai] ke liye paisa nikal sakte hain?",
       "Haan, form mein karan likhna hota hai aur saath mein proof."),
    _q("name words as words",
       "bill mein vikas shulk [x:200|500|350|1000] kis baat ka hai",
       "Sadak aur nali ke kaam ke liye. Saal mein ek baar lagta hai."),
    _q("name words as words",
       "pragati report mein '[x:sudhar ki zaroorat|santoshjanak|bahut accha|dhyan dein]' likha hai, theek hai na?",
       "Haan, yeh padhai ke baare mein ek chhoti tippani hai. Neeche teacher se milne ka din bhi likha hai."),
    _q("name words as words",
       "ghar mein pooja hai [x:sunday|kal|shaniwar|parso] ko, speaker 10 baje tak chala sakte hain?",
       "Society ke rule mein 10 baje tak theek hai."),
    _q("name words as words",
       "kirayenama mein do sakshi chahiye. [x:padosi|bhai|dost|patni] chalega?",
       "Haan, koi bhi balig jo is agreement mein party na ho."),
    _q("name words as words",
       "naye disha nirdesh ke hisaab se [x:mask|ID card|helmet|registration] zaroori hai kya",
       "Haan, point 2 mein saaf likha hai."),
    _q("name words as words",
       "kamal ki baat hai, [x:lift|paani|bijli|internet] band aur bill poora",
       "Agreement mein likha hai ki 3 din se zyada band rahe toh paisa kam hoga."),
    _q("name words as words",
       "raat ko shanti chahiye bas. [x:DJ|drilling|generator|loudspeaker] ka time kya likha hai rules mein",
       "Subah 9 se raat 10 tak hi."),
    _q("name words as words",
       "address badal gaya hai, [x:bank|gas agency|school|insurance] ko kaise bataun",
       "Ek chhota form hota hai, saath mein naye pate ka proof."),
    _q("name words as words",
       "umar 58 likhu ya 59? birthday [x:agle hafte|kal|is mahine|do din baad] hai",
       "Form bharne ke din jo umar hai, wahi likhni hai."),
    _q("name words as words",
       "gareebi rekha wala card hai toh [x:hospital|school|bijli|ration] mein kitni chhoot milegi",
       "Table ke hisaab se 50 percent. Card ki copy lagani hogi."),
    _q("name words as words",
       "suraj ki taraf wala [x:kamra|flat|plot|office] mehenga kyu hai",
       "Rate list mein \"east facing\" ka 5 percent extra likha hai."),
    _q("name words as words",
       "sona girvi rakh ke loan lena hai, [x:byaj|charge|time limit|processing fee] kya hai",
       "Brochure mein sab table mein hai, page 3 pe."),
    _q("name words as words",
       "Lucky draw mein [x:mixer|cooker|tv|cycle] jeeta, par bol rahe hain pehle 500 bhejo",
       "Paisa mat bhejiye. Asli inaam ke liye pehle paisa nahi maangte."),
    _q("letters without a name",
       "Aadarniya Grahak,\n\naapka [x:gas|bijli|paani|broadband] connection kal 10 se 2 baje tak band rahega.\n\nGrahak Seva Vibhag\n\nkal poora din band hai kya",
       "Nahi, sirf 10 se 2 baje tak."),
    _q("letters without a name",
       "Sir/Madam,\nmera [x:cheque|refund|parcel|certificate] abhi tak nahi mila hai. kripya jaanch karein.\n\nye theek hai? english mein bhi chahiye",
       "\"Dear Sir or Madam, I have not received my [=x] yet. Please look into it.\""),
]

_PHRASES_HI = [
    _q("roles and job titles",
       "[x:मकान मालिक|किरायेदार|सचिव|प्रधानाचार्य|कोषाध्यक्ष] के हस्ताक्षर कहाँ होंगे?",
       "आख़िरी पन्ने पर नीचे दाईं ओर।"),
    _q("roles and job titles",
       "[x:वकील|माली|मिस्त्री|दर्ज़ी|हलवाई] का पैसा इस बिल में जुड़ा है क्या?",
       "नहीं, वह अलग से है। बिल में केवल हॉल और सामान का खर्च है।"),
    _q("roles and job titles",
       "ग्राम प्रधान या [x:तहसीलदार|पटवारी|सरपंच|लेखपाल], किसका प्रमाण पत्र चलेगा?",
       "सूची में दोनों लिखे हैं, कोई एक काफ़ी है। मुहर साफ़ होनी चाहिए।"),
    _q("groups of people",
       "सभी [x:अभिभावक|सदस्य|कर्मचारी|छात्र|निवासी] बैठक में आएँगे या केवल एक?",
       "सूचना के अनुसार हर घर से एक व्यक्ति काफ़ी है।"),
    _q("headings in title case",
       "\"[x:नियम और शर्तें|जमा राशि की वापसी|मरम्मत की ज़िम्मेदारी|सूचना की अवधि]\" वाले भाग का सार बताइए",
       "तीन बातें हैं: कौन देगा, कब देगा और देर होने पर क्या होगा।"),
    _q("form labels",
       "आवेदक का नाम:\nपिता का नाम:\n[x:जन्म स्थान|वैवाहिक स्थिति|व्यवसाय|शैक्षिक योग्यता]:\n\nतीसरी पंक्ति ज़रूरी है क्या?",
       "हाँ, उस पर तारे का निशान है।"),
    _q("form labels",
       "नामित व्यक्ति की आयु:\nसंबंध:\n\nसंबंध में [x:बेटी|भतीजा|पत्नी|पोता] लिख सकते हैं?",
       "हाँ, जो भी रिश्ता हो वही लिखिए।"),
    _q("abbreviations",
       "पर्चे पर '[x:दि.|क्र.|सं.|मा.]' लिखा है, इसका मतलब?",
       "[=x:दिनांक, यानी तारीख।|क्रमांक, यानी सूची का नंबर।|संख्या, यानी कितनी या कौन सी।|मात्रा, यानी कितनी लेनी है।]"),
    _q("broken lines from a PDF",
       "किरायेदार हर मही-\nने की [x:पाँच|सात|दस|एक] तारीख\nतक किराया दे-\nगा अन्यथा\nजुर्माना\n\nइसे ठीक से लिख दो",
       "किरायेदार हर महीने की [=x] तारीख तक किराया देगा, अन्यथा जुर्माना।"),
    _q("broken lines from a PDF",
       "रोगी को [x:दो|तीन|छह] सप्ताह आ-\nराम की सला-\nह दी जाती\nहै हल्का भो-\nजन\n\nघर पर क्या करना है?",
       "[=x] सप्ताह आराम और हल्का भोजन।"),
    _q("tables copied into the chat",
       "वस्तु | मात्रा | दाम\n[x:गुलाब जामुन|केसर पेड़ा|बेसन लड्डू|काजू कतली] | 2 किलो | 900\nसमोसा | 50 | 750\n\nकुल कितना हुआ?",
       "1650 रुपये।"),
    _q("tables copied into the chat",
       "विषय    अंक\nहिंदी     78\nगणित    64\n[x:विज्ञान|कला|संगीत|इतिहास]   81\n\nसबसे कम अंक किसमें हैं?",
       "गणित में, 64।"),
    _q("months, weekdays and numbers",
       "[x:मंगल|बुध|शुक्र|सोम] को दफ़्तर खुला है क्या?",
       "हाँ, सुबह 10 से शाम 5 बजे तक। दोपहर में एक घंटा बंद रहता है।"),
    _q("months, weekdays and numbers",
       "[x:सावन|कार्तिक|चैत्र|फागुन] में हॉल का किराया कम होता है क्या?",
       "दर सूची के अनुसार केवल शादी के मौसम में ज़्यादा है, बाकी साल एक जैसा।"),
    _q("food",
       "[x:केसर|इलायची|तुलसी|अदरक] वाली चाय का बड़ा पैकेट है क्या?",
       "हाँ, 500 ग्राम का है।",
       "एक भेज दीजिए"),
    _q("plants",
       "सोसायटी के बगीचे से [x:गुलाब|चमेली|गेंदा|कमल] के फूल तोड़ना मना है क्या?",
       "हाँ, नियम 7 में लिखा है कि फूल और फल तोड़ना मना है।"),
    _q("animals",
       "[x:बिल्ली|कुत्ता|तोता|खरगोश] पालने के लिए अनुमति चाहिए क्या?",
       "समझौते में लिखा है कि पालतू जानवर के लिए मालिक की लिखित अनुमति चाहिए।"),
    _q("colours",
       "फ़ॉर्म [x:लाल|हरे|नीले|काले] पेन से भर दिया, चलेगा क्या?",
       "फ़ॉर्म पर नीली या काली स्याही लिखी है। दूसरे रंग से भरा हो तो नया भर दीजिए।"),
    _q("products",
       "[x:प्रेशर कुकर|मिक्सर|पंखे|गीज़र] का गारंटी कार्ड खो गया, बिल है",
       "बिल काफ़ी है, बस तारीख साफ़ दिखनी चाहिए।"),
    _q("places and organisations",
       "यह पत्र [x:नगर निगम|जल बोर्ड|बिजली विभाग|शिक्षा विभाग|डाक घर] का है या नकली?",
       "पत्र पर मुहर और फ़ाइल संख्या है। पैसे देने से पहले दफ़्तर में पूछ लीजिए।"),
    _q("places and organisations",
       "क्या [x:शांति नगर|आनंद विहार|सूर्य नगर|आदर्श नगर] में सामान पहुँचाते हैं?",
       "हाँ, दो से तीन दिन में।"),
    _q("school subjects",
       "[x:नैतिक शिक्षा|संगीत|चित्रकला|संस्कृत] की परीक्षा किस दिन है?",
       "समय सारणी में आख़िरी दिन, सुबह 9 बजे।"),
    _q("name words as words",
       "आशा है कि [x:पैसा|जवाब|रिफ़ंड|प्रमाण पत्र] जल्दी मिल जाएगा, तीन हफ़्ते हो गए",
       "नियम में 30 दिन लिखे हैं। उसके बाद शिकायत कर सकते हैं।"),
    _q("name words as words",
       "[x:ऋण|कार्ड|दावे|उधार] की सीमा कितनी है?",
       "दो लाख रुपये तक, अगर पिछले छह महीने के बिल समय पर दिए हों।"),
    _q("name words as words",
       "भविष्य निधि से [x:शादी|घर|इलाज|पढ़ाई] के लिए पैसा निकल सकता है?",
       "हाँ, फ़ॉर्म में कारण लिखना होता है और साथ में सबूत।"),
    _q("name words as words",
       "बिल में विकास शुल्क [x:200|500|350|1000] रुपये किस बात का है?",
       "सड़क और नाली के काम के लिए, साल में एक बार।"),
    _q("name words as words",
       "प्रगति रिपोर्ट में '[x:सुधार की आवश्यकता|संतोषजनक|बहुत अच्छा|ध्यान दें]' लिखा है, इसका क्या मतलब है?",
       "यह पढ़ाई के बारे में छोटी टिप्पणी है। नीचे मिलने का दिन भी लिखा है।"),
    _q("name words as words",
       "किरायानामे में दो साक्षी चाहिए। क्या [x:पड़ोसी|भाई|दोस्त|पत्नी] को बना सकते हैं?",
       "हाँ, कोई भी बालिग व्यक्ति जो इस समझौते में पक्ष न हो।"),
    _q("name words as words",
       "रात को शांति चाहिए। [x:लाउडस्पीकर|जनरेटर|डीजे|मरम्मत के काम] का समय नियम में क्या है?",
       "सुबह 9 से रात 10 बजे तक।"),
    _q("name words as words",
       "घर में [x:रविवार|शनिवार|कल|परसों] को पूजा है, आरती में स्पीकर चला सकते हैं?",
       "नियम के अनुसार रात 10 बजे तक चला सकते हैं।"),
    _q("letters without a name",
       "महोदय,\nमुझे [x:चेक|पार्सल|प्रमाण पत्र|रिफ़ंड] अभी तक नहीं मिला है। कृपया जाँच करें।\n\nक्या यह ठीक है?",
       "हाँ। ऊपर तारीख और विषय भी लिख दीजिए।"),
]

# ---------------------------------------------------------------------------------------------------------- the builder

_SHARES = (("en", 0.50), ("hinglish", 0.35), ("hindi", 0.15))
_WORD_SHARE = 0.2  # conversations that get one more sentence with the ordinary word; others have it by themselves
_ONE_IN = 40  # no frame in more than one in 40 conversations of its kind

_FRAMES = {
    ("people", "en"): _PEOPLE_EN,
    ("people", "hinglish"): _PEOPLE_HL,
    ("people", "hindi"): _PEOPLE_HI,
    ("phrases", "en"): _PHRASES_EN,
    ("phrases", "hinglish"): _PHRASES_HL,
    ("phrases", "hindi"): _PHRASES_HI,
}

# Which lists of names a pool draws from, and how often.
_INDIAN = ((_HINDI, 50), (_URDU, 14), (_NICK, 12), (_TAMIL, 7), (_EAST, 8))
_POOLS = {
    ("en", "first"): ((_VIRTUE, 12), (_EVERYDAY, 14), (_PLANT, 13), (_SEASON, 11), (_COLOUR, 12), (_PLACE, 10),
                      (_SOUTH, 13), (_WEST, 6), (_HINDI, 7), (_URDU, 2)),
    ("en", "south"): ((_SOUTH, 1),),
    ("en", "west"): ((_WEST, 1),),
    ("en", "family"): ((_FAMILY, 85), (_FAMILY_IN, 15)),
    ("en", "title"): ((_FAMILY, 75), (_FAMILY_IN, 10), (_ROLE_IN, 15)),
    ("hinglish", "first"): _INDIAN,
    ("hinglish", "family"): ((_FAMILY_IN, 1),),
    ("hinglish", "title"): ((_FAMILY_IN, 1), (_ROLE_IN, 2)),
    ("hinglish", "role"): ((_ROLE_IN, 1),),
    ("hindi", "first"): ((_HINDI_DEVA, 82), (_URDU_DEVA, 18)),
    ("hindi", "family"): ((_FAMILY_DEVA, 1),),
    ("hindi", "title"): ((_FAMILY_DEVA, 1), (_ROLE_DEVA, 2)),
    ("hindi", "role"): ((_ROLE_DEVA, 1),),
    ("hinglish", "before a role"): ((_HINDI, 1),),
    ("hindi", "before a role"): ((_HINDI_DEVA, 1),),
}
_PREFIX = {"en": ("", "", "also ", "and ", "one more thing, ", "btw "), "hinglish": ("", "", "aur ", "waise ", "ek aur baat, "),
           "hindi": ("", "", "और ", "एक और बात, ")}

_FIRST = 0.35  # of these sentences: a question of its own before the person comes up
_TIDY = 0.07  # users who write names with a capital all the time
_NO_IDEA = {
    "en": ("I can't find anything about that in the file.", "The papers you sent don't say. It's best to ask the office.",
           "That isn't mentioned here, sorry.", "I'm not sure, I don't have anything on that."),
    "hinglish": ("Is file mein iske baare mein kuch nahi likha.", "Yeh yahan nahi mila, office se poochhna behtar hoga.",
                 "Mere paas iski jaankari nahi hai, sorry."),
    "hindi": ("इस फ़ाइल में इसके बारे में कुछ नहीं लिखा है।", "यह यहाँ नहीं मिला, दफ़्तर से पूछना बेहतर होगा।"),
}

_CHOICE = re.compile(r"\[(?:(=?)([a-z]\d?)(?::|(?=\])))?([^\[\]]*)\]")
_SEX = re.compile(r"<(?:([2-4]):)?([^<>/]*)/([^<>]*)>")
_PERSON = re.compile(r"\{([nNfFsS])([2-4]?)\}")
_LETTER = r"[^\W_]|[\u0900-\u0963\u0966-\u097f]"  # a letter or digit, Hindi vowel signs too


def _occurrences(word: str, text: str) -> list[tuple[int, int]]:
    """Where this word stands on its own, in any case."""
    pattern = rf"(?<!{_LETTER.split('|')[0]})(?<![\u0900-\u0963\u0966-\u097f]){re.escape(word)}(?!{_LETTER})"
    return [m.span() for m in re.finditer(pattern, text, re.IGNORECASE)]


class _Choices:
    """The named choices of one frame: each use of the frame takes the next place in a shuffled order."""

    def __init__(self, frame: _Frame, rng: random.Random):
        self.rng = rng
        self.order: dict[str, list[int]] = {}
        self.uses = 0
        for message in frame.messages:
            for equals, name, options in _CHOICE.findall(message):
                if name and not equals:
                    places = list(range(options.count("|") + 1))
                    rng.shuffle(places)
                    self.order[name] = places

    def expand(self, messages: tuple[str, ...], use: int) -> list[str]:
        place = {name: order[use % len(order)] for name, order in self.order.items()}
        first: dict[str, str] = {}

        def pick(match: re.Match[str]) -> str:
            equals, name, options = match.groups()
            if not name:
                return self.rng.choice(options.split("|")) if "|" in options else match.group(0)
            if equals and not options:
                return first[name]
            chosen = options.split("|")[place[name]]
            if not equals:
                first[name] = chosen
            return chosen

        return [_CHOICE.sub(pick, message) for message in messages]


@dataclass(slots=True)
class _Person:
    name: _Name
    sex: str
    family: str  # "" when the name is a family name itself
    heart: _Name  # the name it is about: gives the group and the sentences

    def text(self, code: str) -> str:
        if code in "nN" or not self.family:
            words = [self.name.text]
        elif code in "fF":
            words = [self.name.text, self.family]
        else:
            words = [self.family]
        return " ".join(word[:1].upper() + word[1:] if code.isupper() else word for word in words)


class _Cast:
    """Picks the people, the least used names first."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.used: Counter[str] = Counter()
        self.lists: Counter[tuple[str, str, str]] = Counter()

    def _list(self, lang: str, pool: str, wants_words: bool) -> list[_Name]:
        """The list that is furthest behind its share."""
        lists = [(names, share) for names, share in _POOLS[lang, pool]
                 if not wants_words or any(self._has_words(name, lang) for name in names)]
        names, _ = min(lists, key=lambda item: ((self.lists[lang, pool, item[0][0].group] + self.rng.random()) / item[1]))
        self.lists[lang, pool, names[0].group] += 1
        return names

    @staticmethod
    def _has_words(name: _Name, lang: str) -> bool:
        return bool(name.words) and not (lang == "en" and name.home not in ("en", "south", "west", ""))

    def person(self, lang: str, pool: str, sex: str, needs_family: bool, wants_words: bool, taken: set[str]) -> _Person:
        for _ in range(200):
            names = [name for name in self._list(lang, pool, wants_words)
                     if sex in ("", name.sex) or name.sex == "u"]
            if wants_words:
                names = [name for name in names if self._has_words(name, lang) and not (lang == "en" and name in _FAMILY_IN + _ROLE_IN)]
            names = [name for name in names if name.text not in taken]
            if not names:
                continue
            name = min(names, key=lambda item: (self.used[item.text], self.rng.random()))
            family = ""
            if needs_family and name.home:
                family = self.rng.choice(_FAMILY_FOR[name.home])
                if family in taken or family == name.text or f"{name.text} {family}" in _NOT_TOGETHER:
                    continue
            self.used[name.text] += 1
            taken.update(filter(None, (name.text, family)))
            real_sex = name.sex if name.sex != "u" else sex or self.rng.choice("mf")
            if pool == "role":  # a first name goes in front of it
                return self._with_first(lang, name, real_sex, taken)
            return _Person(name, real_sex, family, name)
        raise ValueError(f"nobody left for {lang} {pool}")

    def _with_first(self, lang: str, family: _Name, sex: str, taken: set[str]) -> _Person:
        while True:
            first = self.person(lang, "before a role", sex, False, False, set(taken)).name
            if first.sex == sex and f"{first.text} {family.text}" not in _NOT_TOGETHER:
                taken.add(first.text)
                return _Person(first, sex, family.text, family)


def _render(messages: list[str], cast: list[_Person]) -> tuple[tuple[str, ...], tuple, tuple]:
    """Puts the names in and notes where they stand."""
    done, people, words = [], [], []
    names = {part for person in cast for part in (person.name.text, person.family) if part}
    for number, message in enumerate(messages):
        message = _SEX.sub(lambda m: m.group(2) if cast[int(m.group(1) or 1) - 1].sex == "m" else m.group(3), message)
        text, last = "", 0
        spans = []
        for match in _PERSON.finditer(message):
            text += message[last:match.start()]
            name = cast[int(match.group(2) or 1) - 1].text(match.group(1))
            spans.append((len(text), len(text) + len(name)))
            text += name
            last = match.end()
        text += message[last:]
        # The frames never write a name themselves, so the same word anywhere else is only a word.
        for name in sorted(names):
            for start, end in _occurrences(name, text):
                if not any(start < right and left < end for left, right in spans):
                    words.append((number, start, end))
        people += [(number, start, end) for start, end in spans]
        done.append(text)
    return tuple(done), tuple(sorted(people)), tuple(sorted(words))


def _split(total: int) -> dict[str, int]:
    counts = {lang: int(total * share) for lang, share in _SHARES}
    for lang, _ in _SHARES:
        if sum(counts.values()) < total:
            counts[lang] += 1
    return counts


def _build(split: str, count: int, seed: int) -> list[tuple[str, str, Talk]]:
    """The conversations with their language and the number of their frame, for the check."""
    if split != "third":
        raise ValueError('split must be "third"')
    rng = random.Random(f"{split}/{count}/{seed}")
    out: list[tuple[str, str, Talk]] = []
    seen: set[tuple[str, ...]] = set()
    for kind, total in (("people", (count + 1) // 2), ("phrases", count // 2)):
        most = max(1, total // _ONE_IN)
        actors = _Cast(rng)
        sentences: Counter[str] = Counter()
        for lang, wanted in _split(total).items():
            frames = _FRAMES[kind, lang]
            order = list(range(len(frames)))
            rng.shuffle(order)
            choices = {number: _Choices(frames[number], rng) for number in order}
            with_words = set(rng.sample(range(wanted), round(wanted * _WORD_SHARE))) if kind == "people" else set()
            made = 0
            for use in range(most):
                for number in order:
                    if made == wanted:
                        break
                    frame = frames[number]
                    talk = None
                    for attempt in range(12):
                        lines = choices[number].expand(frame.messages, use + attempt)
                        cast: list[_Person] = []
                        extra = ""
                        if kind == "people":
                            taken: set[str] = set()
                            full = " ".join(lines)
                            wants = made in with_words and frame.words
                            for place, pool in enumerate(frame.pools, 1):
                                mark = "" if place == 1 else str(place)
                                family = any(f"{{{code}{mark}}}" in full for code in "fFsS")
                                cast.append(actors.person(lang, pool, frame.sex if place == 1 or frame.sex else "", family,
                                                          wants and place == 1, taken))
                            if wants:
                                options = cast[0].heart.words
                                extra = min(options, key=lambda s: (sentences[s], rng.random()))
                                sentences[extra] += 1
                        if cast and rng.random() < _TIDY:
                            lines[::2] = [re.sub(r"\{([nfs])", lambda m: "{" + m.group(1).upper(), line) for line in lines[::2]]
                        if extra:
                            if extra.endswith("?") and rng.random() < _FIRST:
                                lines = [extra, rng.choice(_NO_IDEA[lang]), *lines]
                            elif len(lines) % 2:  # the last message is the user's
                                extra = (rng.choice(_PREFIX[lang]) if extra.endswith("?") else "") + extra
                                capital = rng.random() < 0.3
                                extra = extra[0].upper() + extra[1:] if capital else extra
                                end = lines[-1].rstrip()
                                joint = "\n" if end.endswith("}") and "\n" in end else " " if end[-1] in ".?!।" else ", " \
                                    if rng.random() < 0.4 and not capital else "। " if lang == "hindi" else ". "
                                lines[-1] = end + joint + extra
                            else:
                                lines.append(extra)
                        texts, people, words = _render(lines, cast)
                        if texts not in seen:
                            # Half of the uses of a frame count for what it does, half for the name in it.
                            group = frame.group if not cast or use % 2 == 0 and frame.group else cast[0].heart.group
                            talk = Talk(kind, group, texts, people, words)
                            break
                    if talk is None:
                        continue  # this frame has nothing new to say
                    seen.add(talk.messages)
                    out.append((lang, f"{kind}/{lang}/{number}", talk))
                    made += 1
            if made < wanted:
                raise ValueError(f"only {made} of {wanted} {kind} conversations in {lang}")
    rng.shuffle(out)
    return out


def build(split: str, count: int, seed: int) -> list[Talk]:
    """Half "people", half "phrases", all different. The same arguments give the same list."""
    return [talk for _, _, talk in _build(split, count, seed)]
