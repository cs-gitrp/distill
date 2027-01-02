# ADR-0035: What the scrubber isn't sure of is never learnt from

**Status:** accepted, 2 Jan 2027. Its bars were registered before the sentences they are measured on were written
([bars](../evals/bars/2027-01-02-phase1-c4-not-sure.json)). Nothing is measured yet.

## Context

The scrubber knows two answers: this is a detail, or it is none. Three blind sets, each by another hand, say that this is
not good enough ([ADR-0015](0015-words-that-are-also-names.md)): of people whose name is also a word, in small letters,
one in ten stays readable, and in 231 of 600 conversations about nobody an ordinary word was swapped for somebody's name.
Rules about single words get better on the set at hand and fail on the next one. It also never looked for home addresses
or birth dates in a sentence.

The two mistakes do harm in one place above all: in the text a model learns from. A name that got through can be learnt
by heart and can't be taken out again. A swapped word teaches nonsense. A model doesn't need every call, though.

## Decision

**A third answer: not sure.** Each call lands in one of three piles:

| Pile | What is stored |
|---|---|
| Sure | The copy people see (tags) and the copy models learn from (stand-ins), as before |
| **Not sure** | The copy people see, with the doubtful words hidden too, and **what the doubt was about** (name, address, birth date, number, language). **The copy for models isn't written at all** |
| Not safely scrubbed | Counts only, as before |

- **The store enforces it,** not the code that trains. `Scrubbed` carries `doubts`; when one side of a call has any, the
  store keeps no training text of either side, whatever it was handed, and `training_rows` leaves the call out. So no
  later job can forget to ask. Training, development questions, goldens, lessons and environments all start there.
- **Doubt goes both ways.** Something may have got through (the name model half sees a person; a word that people are
  called stands there as a word; a long number, a piece of an address or a date nobody can place), or something may have
  been hidden that is nobody's (a word in a Hindi sentence, a role).
- **A language it was never measured in is a doubt.** That is every one but English, Hindi, and Hindi in Latin letters.
- **Its size is shown,** by kind and by language. A pile that grows quietly would be a fault nobody sees.
- **Home addresses and birth dates** are looked for in sentences as well. What is clear is hidden; a piece that could be
  part of one and isn't is a doubt.

## How it is judged

One set by somebody who hasn't seen the scrubber, its code, lists or results, is practice. A second one, by somebody else
with the same task, is scored once. Ten kinds of details in three languages, each with its own line, because one average
hides the bad one. The bars count what reaches the text models learn from, and how much of ordinary traffic is left.

The older bars (95% of such names hidden, 1% of conversations about nobody touched) stay as they are, and stay missed.
This is another question, and it is the one that decides: nothing of a real person is learnt from before these bars are
met.

## Alternatives

- *Better rules for single words.* Tried three times. Each time a practice set said "nearly there" and a stranger's
  sentences said no.
- *Hide everything doubtful and learn from it anyway.* Safe for people, but the text is full of wrong stand-ins. That is
  what the 231 conversations are.
- *A filter in front of each training job.* Somebody writes the next job and forgets it.
- *Somebody reads the doubtful ones.* With real people's text, that is the thing to be avoided.

## What it costs

- **The small model never practises, and never sits an exam, on the calls that were left out.** Those with a name or an
  address in them are among them more often. So a card says what share was left out, and nobody may claim that the model
  was proven on them.
- Fewer examples, most of all in Hindi.
- People see a few more tags than needed.
