# ADR-0015: A word that nobody is called is not hidden

**Status:** accepted, 26 Dec 2026. Two of three bars are missed on each of two sets that somebody else wrote: see the end

## Context

The scrubber replaced words in DocuMind's own instructions in 6 of 534 calls of the first real recording, over the
limit of 1%, so preparing the training set stopped. In another recording it replaced `choices`, a field of the chat
format, and the job crashed. The cause was the same: the name model takes "Authorized Provider" for a person, and a
name found once is hidden everywhere, so every "provider" went.

Missing a person is worse than replacing a word. So a plain list of English words is no answer: Lucky, Sunny, Happy and
Honey are English words and people in India, often written in small letters.

## Decision

- **A list of 35,827 common English words that nobody is called** (`ordinary_words.txt`, made by
  `backend/tools/ordinary_words.py`). A word is on it only if Wikidata, 92,277 names of people from India and the US
  census of 1990 all know next to nobody by that name. A finding made only of such words is dropped.
- **3,808 words that are the name of few people** ("found", "return") are hidden when they are written like a name, and
  left alone in small letters unless the model itself sees a person there.
- **People who say what they are called** ("my name is ...", "mera naam ... hai") are found by a rule, because the model
  misses many of them in small letters. "Baby", a first name in Kerala, is no longer on the list of words for people in
  general; "a baby" and "my baby" still are.
- The chat format's own field names are never looked at.
- **A description is no name** (added the same day, after the real recording): "senior leadership", "the second one",
  "children under 6". It is in small letters, made of words that few people are called (23,508 less common words are on
  the list for this rule only), and has several of them or stands after "a" or "the". A word alone is left to the model:
  "young called me" may be about somebody. The little words of Hindi and its words for people in general are on the list
  of roles.

## Compared

On the practice halves of our own sets, and on 534 rehearsal calls about public documents. Commit 958c409 has the
first five rows, `backend/tools/measure_scrubber.py` the last.

| | People missed whose name is a word (of 1,200 mentions) | Document questions with a word replaced (of 300) | "Names" replaced in the recording |
|---|---|---|---|
| As it was | 75 | 19 | 1,151 |
| Such words count as ordinary ones | 75 | 19 | 926 |
| Such words are not hidden alone | 75 | 19 | 726 |
| ...and names made of them only where they were seen | 75 | 19 | 648 |
| ...or not at all | 75 | 0 | 417 |
| The last, with the two rules above | 8 | 0 | 378 |

Our own sets could not see what the list does to people we didn't think of. So its first version was held against names
it was not made from: 0.67% of Americans had a family name on it (Fields, Heard, Pride), which is why the census was
added. Of 30,055 names from two public Indian lists, 32 begin with a word on today's list; nearly all are entries like
"unknown" or "name", and three or four are people (Shanty, Pram).

**On the real recording** (1,614 calls about public documents, written by gpt-oss-20b as teacher and as the people who
ask) the list alone was not enough. The model calls every housekeeper and tax preparer a person, and 217 calls, one in
seven, had a word replaced that is nobody's name. Both fixes were compared on it, on the same practice halves, and on
the names of 92,271 people from India:

| | Calls with an ordinary word replaced (of 1,614) | App's own wording changed | Real people hidden (of 54 mentions) | People missed in the practice halves (of 1,200) | First names from India, alone and in small letters, taken for a word | American family names, the same |
|---|---|---|---|---|---|---|
| The list alone | 217 | 9 | 54 | 8 | 0.09% | 0.05% |
| Everything in small letters made of words few people are called | 82 | 0 | 54 | 8 | 0.35% | 10% |
| **The same, but a word alone only after "a" or "the"** | 76 | 0 | 54 | 8 | 0.09% | 0.05% |

The second fix hides more people than the first and garbles less, because it also knows "Older adults" at the start of a
sentence. We looked through every word that stayed in the 1,614 calls and is a common first name somewhere: a hurricane, a
holiday, cities and months, no person.

## Alternatives

- *A larger word list* for everything: 395 replaced instead of 417 in the rehearsal. Not worth the size there. For
  descriptions only it was: 99 calls touched without it, 76 with it.
- *Asking the model for jobs and groups as well,* and dropping what it calls a person less surely than a job. Not tried:
  it changes what the model says about people, too.
- *A higher threshold for the model.* Loses real people first: it is no surer of "lucky bisht" than of "Provider".
- *Raising the limit of 1%.* No.

## What it costs

- One call in twenty of the real recording still has a word replaced that is no name, mostly abbreviations (PDP, MAGI),
  "tax preparer", and Hindi words. They garble the text, the same way in question and answer. No detail leaks by it.
- Somebody whose whole name is a word on the list is not hidden. We know of three or four such names in 30,055.
- The rules for introductions know English and Hindi in Latin letters.

## The last check, and what it decides

The half of the names nobody had tuned on was scored once, on the finished scrubber
([results](../results/2026-12-26-c4-names-that-are-words.json)): with a capital 541 of 541 mentions are hidden, no
question about documents is changed (0 of 300), but **in small letters 590 of 659 (89.5%), under the bar of 95%**. "star"
and "bright", alone, are 55 of the 69 misses: ordinary English words that few people are called, written like the word.

The rewriter's recording is about public documents and holds no private person, so its training set stays. Nothing from
real users is taken in before this gap is closed and a new set, written by somebody else, says so.

## What stands around the word decides (28 Dec 2026)

A list can't tell "star" the person from a star. So now the words around it do (`word_or_name.py`): "ask star", "star's
form", "my son star" speak of somebody; "a star", "five star hotel" don't. In a run where somebody was introduced by such
a name, the doubt goes the other way. And where such a word stands before one that isn't English ("the claim of gold
banda"), the model is asked a second time with a capital on both, because it often misses names in small letters.

**The new set, written by somebody else, says no** ([results](../results/2026-12-28-c4-names-that-are-words-2.json)):

| | Practice set, by the builder | Blind set | Bar |
|---|---|---|---|
| Mentions in small letters hidden | 1,365 of 1,399 (97.6%) | 789 of 863 (91.4%) | 95% |
| With a capital | 477 of 477 | 806 of 810 (99.5%) | 95% |
| Conversations about nobody like that, touched | 0 of 300 | 30 of 300 (10%) | 1% |

- **What it misses:** "put poppy on the early shift", "is cash working today", "evidence did the course last year". The
  rules do take the second for a person, but they are only asked about a word that was found as a name somewhere in the
  run. That explains 22 of the 78 missed mentions (counted later, from the published misses). The other 56 are below.
- **What it takes for a name** are mostly roles, and those come from the model, not from these rules: "Ward Sister",
  "Fire Warden", "Buddy". Hindi words ("kamal ka phool") are the rest. That was there before; the practice set had none.
- **What we do next:** roles and Hindi words get a check of their own, the blind set becomes practice, and somebody else
  writes a third one. Until that says yes, nothing from real users is taken in.

## Roles, Hindi, and people nobody has found yet (29 Dec 2026)

**The main cause of the other 56.** The list of words "nobody is called" had Poppy, Serenity and Evidence on it. Its
sources know famous people and the grown-ups of 1990; 53,830 children in the USA were called Serenity since then.

**What changed.** Every list is made by a tool in `backend/tools` from an open source ([DATA.md](../docs/product/DATA.md)):

- **Names of children in the USA since 1880** decide too which words nobody is called.
- **People are looked for without the model** when their name is a first name more than a word (WordNet's counts of the
  word against the counts of the name), in small letters, and only where the words around it hardly ever stand at a
  word: "ask poppy", "a message from poppy", "poppy's birthday", "poppy ko message karo".
- **Words for what people do or are** (WordNet, "noun.person") are no names. If somebody is called that too (Mason), only
  "the mason" isn't. Nor are groups: "staff with cybersecurity duties". A name that only looks made from such a word is
  one: Hicks, Weaver, Samer.
- **Hindi words in Latin letters** (Wiktionary) are no names, in a Hindi sentence only: "Khans" are people in an English
  one and coughs in Hindi. (Taken out again the same day, see the end.) Suraj and Kiran, things in nature that people are called after, are names unless what
  follows is what such a thing has ("suraj ki roshni"). Somebody "ne" follows did something, so that is a person.
- **A term with capitals** ("the Buddy Scheme") is one in the whole request.

**Practice, with the model's saved answers** (`backend/tools/measure_scrubber.py`). Half of the second set's scenes were
put aside: its sentences were never read while the rules were written, its totals about fifteen times:

| Second set | Small letters hidden | With a capital | Conversations about nobody, touched |
|---|---|---|---|
| Before, half used for building | 333 of 385 (86.5%) | 344 of 345 | 18 of 148 (12.2%) |
| **After** | 381 of 385 (99.0%) | 345 of 345 | 1 of 148 (0.7%) |
| Before, half put aside | 456 of 478 (95.4%) | 462 of 465 | 10 of 152 (6.6%) |
| **After** | 457 of 478 (95.6%) | 463 of 465 | 3 of 152 (2.0%) |

The half put aside is the honest line, and by it the third bar (1%) would still be missed. A third set, by somebody
else again, decides.

**On text nobody here wrote.** In requests to voice assistants, people in small letters were given names that are words:
of 641 in English 546 are hidden (432 before), of 577 in Hinglish 501 (352 before). In the 16,432 English and 9,822
Hinglish requests as they were, the rule that needs no model hit 36 places where nobody was marked; many of those are
people too.

**In the two recordings** of apps answering questions about public documents, the scrubber replaces something as a name
in 52 of 1,614 calls (91 before) and in 572 of 1,715 (783 before; those carry whole pages, with authors and the people
of tax examples). What is no longer replaced are roles, headings and words cut at a line's end ("em-ployer"); we found
no real person among them. What still is, and nobody's name: abbreviations (MAGI, TAS), "radon", Hindi in its own letters.

**What the rules let through.** 3,000 names each, drawn by how many people have them, in six sentences, with a stand-in
for the model that sees every one of them. In small letters, what the whole scrubber leaves:

| | Before | After |
|---|---|---|
| American full names | 0.10% | 0.03% |
| American first name alone | 0.07% | 0.07% |
| American family name alone | 0.07% | 0.30% (Huntsman, Swindler) |
| Indian full names | 0% | 0.07% |
| Indian first name alone | 0.07% | 0.37%, mostly in Hindi sentences |

So a rare name that is also a role or a Hindi word, alone and in small letters, is what the shorter list of garbled
phrases costs.

## Hiding people comes first (29 Dec 2026, later)

A word that the model takes for a person and any of our sources has as a name, even once, is now left alone only if the
words around it say that it is nobody, never for being a role or a Hindi word; the rule about the Hindi dictionary is
gone, because even a list made without half of the Indians we know of let 0.6% of that half through. Counted over every name in the sources, in the six
sentences above and in small letters, American family names alone went from 0.26% to 0.05% and Indian first names alone
from 0.40% to 0.05%, and family names with a capital at the start of a sentence ("Taylor came late yesterday") from 5.8%
to 0.09%. The price is that 15 of the second set's 300 conversations about nobody are touched instead of 4, and
something is replaced in 86 of 1,614 and 659 of 1,715 recorded calls instead of 52 and 572; only pronouns, little words
and words such as "person" and "staff" are still never names.

## The third set says no, too (29 Dec 2026)

Written by somebody else again, announced with its fingerprint, and scored once on the finished rules
([results](../results/2026-12-29-c4-names-that-are-words-3.json)):

| | The second set, practice by then | The third set, blind | Bar |
|---|---|---|---|
| Mentions in small letters hidden | 850 of 863 (98.5%) | 800 of 893 (89.6%) | 95% |
| With a capital | 809 of 810 (99.9%) | 792 of 829 (95.5%) | 95% |
| Conversations about nobody like that, touched | 15 of 300 (5%) | 231 of 600 (38.5%) | 1% |

- **What it takes for a name** is Hindi: 273 of the 348 replaced phrases stand in Hindi sentences ("haan" 30 times,
  "zameen", "jurmana", "beti"). The model reads Hindi in Latin letters badly, and the rule that knew
  such words was taken out for the sake of people. The rest are form labels, headings and roles.
- **What it misses** is spread over 69 names. 80 of the 130 mentions stand in Hindi sentences, too: "ration card mein
  mangal aur kalpana ka naam jodna hai".
- **What we learnt.** Three times a practice set said "nearly there" and a stranger's sentences said no. Rules about
  single words don't carry over; Hindi in Latin letters needs something that has learnt from much text nobody here
  wrote. Until a fourth set says yes, nothing from real users is taken in.
