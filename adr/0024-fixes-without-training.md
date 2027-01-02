# ADR-0024: Two fixes without training: an existing model, and better instructions

**Status:** accepted, 26 Dec 2026 · rungs 1 and 2 of ADR-0006 · both in the ledger
for the first slice: rung 1 skipped (nobody could be asked; since 29 Dec 2026 two may, and wait for somebody to pay), rung 2 missed (28 Dec 2026)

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

Either way the entry fixes what the original needs for a question, its time and its tokens. Rung 2 is compared with
that same measurement: timed again on a slow day, the original would be easier to beat.

**Rung 2 lets GEPA look for a better frame** for Qwen3.5-2B as it is, in one Kaggle job. gpt-oss-20b, run by us on the
second card, reads what the small model made of a few chats and writes other instructions. An answer is worth what
DocuMind's own search finds with it. At most 600 questions and 80 minutes, a fixed seed, training questions only. The
three best and the app's own words are then asked the development questions, once.

An answer can only be scored when somebody noted which words of the document answer the question. The recording has
such notes for the conversations that models are judged on, and for 16 of the 448 training ones. So the job starts by
letting gpt-oss-20b write them for training conversations, asked as in the recording, until 120 questions can be scored.

**Copied text loses.** Five words in a row, or one word that is a name, a number or a code, that fewer than five people
said and the app didn't. What the small model made of somebody's chat, and the search that DocuMind made of that, count
as said by that person, because the improving model reads both. Such instructions score 0 without being tried, aren't
repaired, and their words are written nowhere. The program that records the result looks again. It doesn't see a
sentence said in other words, a short number, or a name that is also a common word.

**Both rungs have a bar** ([registered](../evals/bars/2026-12-26-phase4-rungs.json) before any run), because the ladder
stops on it: the margins, must-pass cases, cost and time of the exam, on the differences as measured. The first
recording has 128 development questions, 85 of them with an exact answer to find: at most 3 and 4 questions behind. That
can't show three points with certainty, and needn't: a pass here only earns the one look at the goldens. A candidate
that is truly as good can miss by chance.

**No training is announced before both rungs are on record and neither has passed.** `announce_rewrite.py` checks it.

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

The original needs 353 tokens in and 92 out for a question, 59 of these hidden, and answers 95 of 100 questions within
0.19 seconds (Groq's own timer, 100 development questions, 26 Dec 2026). With that and the price list:

- **Five of twelve offers could cost a third or less.** The very same gpt-oss-20b at DeepInfra, CoreWeave and
  SiliconFlow, and Llama 3.1 8B at Groq and DeepInfra, all through
  [OpenRouter](https://openrouter.ai/openai/gpt-oss-20b).
- **None may be asked yet.** Four are at companies that DocuMind's privacy page doesn't name. The fifth, Llama at Groq,
  involves only companies it does name, and waits for the owner to accept the model's licence and OpenRouter's terms.
- **Since 29 Dec 2026 two may be:** the owner said yes to gpt-oss-20b at DeepInfra, for made-up questions first, and to
  Llama 3.1 8B at Groq ([the list](../config/companies.json)). Neither was asked so far: it would cost money, and nobody
  has said yes to that.

So what stands in the way isn't price, and how good they are is not known. It is a decision of the app's owner, and a
small model has to be compared with these prices honestly.

**The time bar is the hard one for a small model of ours.** 1.1 times 0.19 is 0.21 seconds. A visible reply is about 33
tokens long, so one question at a time would need some 155 tokens a second before the prompt is even read. Eight at once
made 270 together on a T4 in spike A, 34 each. Better instructions don't change that, and neither does training; a
faster card or smaller weights might.

## Consequences

- Rung 1 costs a hundred questions to the original. Rung 2 costs one GPU session a slice.
- Instructions belong to one model and one wording of the app. When either changes, the approval ends.
- The card, the approval and the live must-pass cases carry the new words already. **The golden exam doesn't yet:** its
  job serves a trained model. If instructions pass, it has to serve the untrained one with them, under a plan of its
  own.
- 600 questions are few. That GEPA finds nothing here doesn't show that nothing is there.
