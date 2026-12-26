# ADR-0024: Two fixes without training: an existing model, and better instructions

**Status:** accepted, 26 Dec 2026 · rungs 1 and 2 of ADR-0006 · neither has run on a real recording yet

## Context

"Why not just a cheaper API?" and "did you need to train?" have to be answered by a record. So before a small model is
trained on a slice, two cheaper things are tried and written down. Both can go wrong quietly: a cheaper model may sit
at a company that people's questions were never meant for, and a program that improves instructions likes to paste an
example from somebody's conversation into them.

## Decision

**A candidate is a model and a frame.** The frame is the app's own words before and after the conversation, the same
two pieces an approval is for ([ADR-0008](0008-what-an-approval-covers.md)). Other instructions take the place of these
two and of nothing else; what people said goes through letter for letter. The old and the new pieces with one hash over
all four are the "prompt adapter". The gateway swaps them for that student alone, and only when both old pieces match
exactly. Anything else goes to the original model in the app's own words, and so does a request that is handed back.

**Rung 1 is decided by price first, before anybody is asked.** From the slice's own token counts and
[the price list](../config/prices.json): what is the least each listed model could cost, if it didn't think at all? Above
a third of today's cost it is out. It also needs, by [the list of companies](../config/companies.json):

- companies the app already sends this data to. Behind a middleman somebody else runs the model, and both count;
- terms that were read and allow it. `no` stays no. `ask` waits for the owner, and so does a new company: a yes is
  written down for one exact model at one exact company, with a name, a date and a reason.

If no model is left, the rung is `skipped`: an entry in the ledger with the reason for each model and the hash of both
lists. Those that are left are announced and then asked the development questions, like any other candidate.

**Rung 2 lets GEPA look for a better frame** for Qwen3.5-2B as it is, in one Kaggle job. gpt-oss-20b, run by us on the
second card, reads what the small model made of a few chats and writes other instructions. An answer is worth what
DocuMind's own search finds with it. At most 600 questions and 80 minutes, a fixed seed, training questions only. The
three best and the app's own words are then asked the development questions, once.

**Copied text loses.** Five words in a row, or one word that is a name, a number or a code, that fewer than five people
said and the app didn't. Such instructions score 0 without being tried, aren't repaired, and their words are written
nowhere. The program that records the result looks again. It doesn't see a sentence said in other words, a short
number, or a name that is also a common word.

**Both rungs have a bar** ([registered](../evals/bars/2026-12-26-phase4-rungs.json) before any run), because the ladder
stops on it: the margins, must-pass cases, cost and time of the exam, on the differences as measured. A few hundred
questions can't show three points with certainty, and needn't: a pass here only earns the one look at the goldens.

## Options

| | For | Against |
|---|---|---|
| **The `gepa` library, 0.1.4** (chosen) | [No dependencies](https://pypi.org/project/gepa/), so one pin holds it. It takes any function as model and as score, and goes on after a crash | We write the piece between it and our models: about 60 lines |
| `dspy.GEPA`, DSPy 3.5.1 | Signatures, few-shot, more optimisers | [Uses the same library](https://pypi.org/project/dspy/) with a dozen others on top, and builds the prompt itself. Ours has to be the app's, letter for letter |
| Our own search | No library | The part that is hard to get right is the one others have tested |
| **Replace the frame** (chosen) | What people said can't be changed or lost. Approval, routing and must-pass cases work as they are | Can't move the conversation, or drop old turns |
| Let it write the whole prompt | More freedom | Every request would be rebuilt from parts. A slip there changes somebody's question, and nobody sees it |
| **Price first** (chosen) | Costs nothing, sends nobody's question anywhere, and the reason is on record | A model that is priced out is never seen to be good |
| Ask every model | Shows what quality costs | Money and questions spent on models that could not have passed |

The library's own request to the improving model asks it to put "all niche and domain specific factual information" from
the examples into the instructions. That is the leak we don't want, so ours asks for general rules.

## What this says today

The slice's tokens aren't counted yet, but the price list already says something: **the very same gpt-oss-20b costs 0.03
USD per million tokens in and 0.14 out at DeepInfra, against 0.17 and 0.36 at Groq**
([OpenRouter, 26 Dec 2026](https://openrouter.ai/openai/gpt-oss-20b)). What stands in the way isn't price or quality.
It is that another company would see people's questions, and that its terms have to be read. That is for the app's owner to decide, and a small model has to be compared with it honestly.

## Consequences

- Rung 1 has an answer as soon as the original's tokens are counted. Rung 2 costs one GPU session a slice.
- Instructions belong to one model and one wording of the app. When either changes, the approval ends.
- The card, the approval and the live must-pass cases carry the new words already. **The golden exam doesn't yet:** its
  job serves a trained model. If instructions pass, it has to serve the untrained one with them, under a plan of its
  own.
- 600 questions are few. That GEPA finds nothing here doesn't show that nothing is there.
