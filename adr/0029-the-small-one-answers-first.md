# ADR-0029: The small model answers first, and a doubtful answer is passed on

**Status:** proposed, 29 Dec 2026 · step S4 · bars registered, exam still to come; nothing in the gateway uses it yet

## Context

A small model that is good enough on the whole is still bad at some questions. Until now a slice moves as a whole: all
of its questions, or, on trial, a share drawn by lot. A router should choose the questions instead. Then a small model
that misses its exam as a whole could still take the part it is good at, and one that passes would make fewer mistakes.

The plan (TRD §7.16, §8.9) was a classifier on an embedding of the question, which chooses *before* anybody answers, with
"at most 3% failures among the questions the small model handles". Both halves changed when they met data.

## Decision

**The small model always answers first. Then a number says how doubtful that answer is.** From a limit on, the original
answers instead, as it does today when an answer is late or can't be read. So the router can only take answers away from
the small model. What the app gets can't become worse by it, only dearer and slower for the questions that are passed on.

**The number is read off the words.** From the question (its last 5,000 letters), from the end of the answer (400), and
from eight lengths and counts, among them how much the small model wrote. Every word and every pair of words has a place
in a table of 2 × 4,096 weights. The place is a checksum, so the table holds no list of words. Learnt by logistic
regression from pairs of answers to the same question, as the shadow phase collects them. No library, no second model, no
embedding: the gateway does it in about 2 ms while somebody waits.

**The promise is about all questions:** at most 3 in 100 of *all* questions get a worse answer than before, 95% sure. Worse
means that the small model's answer was given, and the original's would have been better.

- Counted among the questions the small model keeps, the share goes up and down as the limit moves. Then no limit can be
  read off with a guarantee, and a router that keeps ten answers fails by one.
- Counted among all, it can only grow with the limit. So one walk from the least doubtful answer upwards finds the limit,
  and the exact bound for a share (Clopper-Pearson) still holds for it
  ([Bates et al. 2021](https://arxiv.org/abs/2101.02703)). It needs at least 99 conversations, whatever they say.
- Conformal risk control ([Angelopoulos et al. 2022](https://arxiv.org/abs/2208.02814)), which was planned, promises the
  same thing *on average* over many calibrations. An app is calibrated once, so ours promises it with 95% for that once.

**Every pair is used twice, never for itself.** The table is learnt five times, each time without a fifth of the pairs, and
the limit is drawn on the answers a table hasn't seen. The table that goes live has learnt from all of them. The proof wants
pairs that no table learnt from; holding a third back would leave too few. That the promise holds this way too is measured,
not proven. Of each conversation one pair counts for the limit.

## Options

| | For | Against |
|---|---|---|
| **Answer first, then judge** (chosen) | The answer gives away more than the question. On six practice jobs it leaves the small one 1.6 times as many answers as a draw under the same promise | A question that is passed on has waited for the small one too, and paid for it |
| Choose from the question alone | No wait, and a streamed answer can be routed too | On the same jobs only 1.1 to 1.25 times a draw |
| **Words, checksums and lengths** (chosen) | 2 ms, no dependency, can be read by a person, works for any language | Doesn't understand anything: a rare kind of question looks like any other |
| An embedding model (bge-m3) in the gateway | Sees meaning | A second model to run beside every gateway, tens of milliseconds on a processor. Worth another look when one runs there anyway |
| How sure the small model is of its own words (log-probabilities) | Free, where our own server gives them | Not every server does, and the public data to try it on has none. Can become a ninth number |
| A ready-made router ([RouteLLM](https://github.com/lm-sys/RouteLLM), Arch-Router) | Trained on far more people | Made for one pair of models, and reads the question only. To be compared |

## What practice says

[LLMRouterBench](https://arxiv.org/abs/2601.07206) has the answers of many models to the same questions, marked by rule. Each
set of questions stands for one job of one app. Six were for building, seven are for one exam. In each, the best model plays
the original and three that write less than half as much play small ones.

On the practice jobs it kept 34% of the answers where a draw under the same promise kept 22%, with 1.5 to 2.0% worse answers in each job. The exam hasn't been held yet.

## Consequences

- **A slice needs its own pairs.** A table says nothing about another job or another small model. Below 99 conversations with
  a pair there is no limit, and everything goes to the original.
- **The promise fits the traffic it was learnt on.** When the questions change, more answers look doubtful first. So the share
  that is passed on is watched, and too many end the rollout.
- **It is learnt from people's words**, although none can be read out of it. So it has the same record of where it comes from
  as a trained model, and a deletion reaches it the same way ([ADR-0022](0022-what-a-deletion-reaches.md)).
- **Streamed answers go to the original.** Nothing can be judged before the end, and holding the whole answer back would undo
  what streaming is for.
- An answer that is passed on isn't held against the small model: that is what the limit is for.
