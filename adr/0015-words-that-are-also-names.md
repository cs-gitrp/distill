# ADR-0015: A word that nobody is called is not hidden

**Status:** accepted, 26 Dec 2026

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

## Alternatives

- *A larger word list* (58,000 words instead of 36,000): 395 replaced instead of 417. Not worth the size.
- *A higher threshold for the model.* Loses real people first: it is no surer of "lucky bisht" than of "Provider".
- *Raising the limit of 1%.* No.

## What it costs

- 378 "names" in 534 calls are still mostly not people: White House, radon, Medicare. They garble the text a little,
  and the same way in question and answer. No detail leaks by it.
- Somebody whose whole name is a word on the list is not hidden. We know of three or four such names in 30,055.
- The rules for introductions know English and Hindi in Latin letters.
