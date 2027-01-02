# ADR-0011: A second look at live answers

**Status:** accepted, 29 Dec 2026 · built and on. It misses one of its three bars by a little
([result](../results/2026-12-29-s7-second-look-2.json))

## Context

Once a small model answers people, the rollout sees whether a reply can be read, came in time and was handed back. The
must-pass cases show every hour whether it still gets some thirty questions right. Neither sees an answer that somebody
got, that reads well and is wrong: other weights with a familiar style, a server with a wrong setting, or an app whose
questions have changed.

The plan was a judge: a model that scores a sample of live answers. A judge counts only after it was compared with 200
labels by people ([ADR-0020](0020-a-judge-is-compared-with-people-first.md)), and there are none yet.

## Decision

**Ask the original too, afterwards, and compare.** For one in ten answers of a small model on trial, and one in fifty
once it answers everybody, the original gets the same request after the person has their answer. Nobody waits, and it is
the app's own provider with the app's own settings, so nobody new sees anything.

**The exam says what is usual.** Two good models often say the same in other words. So the comparison is no judgement:
for each field the app reads it counts the words that both answers share, from 0 to 1. The same was counted for every
question of the exam, and those numbers are part of the evidence card that a person approves. A live answer gets the
place it would have had among them. If the model is as it was, the places are spread evenly and their middle is 50 of
100.

**Lower than in the exam ends the rollout.** The mean place of the last 20, 50 and 200 looks may be one point lower.
Beyond that, what chance does once in 10,000 times is a rollback, and once in a million times where the model answers
everybody, because that goes on for years. The size of the exam is counted in: a small one can't tell much. A step also
waits for 20 looks, and doesn't go up while they leave a doubt.

**A look that can't be made says nothing.** When the original is busy, or its reply can't be read, nothing is counted.
A model on trial then stays on its step, and `/v1/slices` says what it waits for.

## What it catches

Scored once, on 1,000 made-up rollouts for each line with the real answers to 549 questions it had not met
([bars](../evals/bars/2026-12-29-phase7-second-look-2.json), registered before):

| Who answers | Sent off | Bar |
|---|---|---|
| The model of the exam itself, 500 looks | 0.9% | at most 1% |
| One that is wrong every time, 60 looks | 100%, after 8 looks half of the time | at least 99% |
| One that is wrong in every third answer, 200 looks | **94.3%** | at least 95%: **missed** |
| One that hands every question on as it was typed, 500 looks | 81% | none |
| The same small model without its training, 500 looks | 74% | none |

It is on all the same. Nothing else notices such a model, and it leaves a good one alone. On trial 200 looks are 2,000
answers, so this is a net under the exam and the cases, and no exam of its own.

## The time in shadow says more than the exam (2 Jan 2027)

With 549 questions as the only measure of what is usual, a model that is wrong in every twentieth answer went
unnoticed: sent off in none of 10 made-up rollouts of 2,000 looks. While a model is in shadow, both models answer every
request anyway. So now these pairs are compared too, up to the newest 20,000, and only their numbers are kept. From the
start on they say what is usual instead of the exam, and on top of the mean place the answers that are as little alike
as the strangest tenth of the pairs are counted, over the newest 500, 2,000, 5,000 and 10,000 looks. The counts outlast
a restart. Fewer than 1,000 pairs leave everything as it was.

What was wrong in shadow already would count as usual. So the pairs are held against the exam, and a start is refused
when they are less alike than chance allows once in 10,000 times: then the model needs an exam from newer requests.

Scored once, 300 made-up rollouts for each line, on the answers of a model that this rule had never met
([bars](../evals/bars/2027-01-02-phase7-one-in-twenty.json), registered before;
[result](../results/2027-01-02-s7-one-in-twenty.json)):

| From its start on | Sent off within 10,000 looks | Bar |
|---|---|---|
| wrong in every tenth answer, after 5,000 pairs | 99.0%, after 2,100 looks half of the time | at least 99% |
| wrong in every twentieth answer, after 20,000 pairs | **28%** | at least 95%: **missed** |
| as it was in shadow, 20,000 looks | 0% | at most 1% |
| one number or word wrong in every tenth answer | 0.7% | none |
| as it was, but asked other questions than before | 33% | none |

- **One in ten is noticed, one in twenty mostly isn't.** In simulations on the answers of the trained model, which the
  rule was built on, one in twenty was caught every time. This model's good answers are less like the original's, so
  wrong ones stand out less. How much is noticed depends on the model, and the better it is, the more.
- **2,100 looks are 105,000 answers** once one in fifty gets a look. This is a slow net, not an alarm bell.
- **A wrong number in the right words isn't noticed at all.** That needs a judge that reads the answer, or the app's own
  word on how it ended.
- A third of the good models were sent off when the questions changed. That is the safe side, and it costs a new exam.

## Tried before

The first rule only asked whether two answers were far apart, as far as the least alike tenth of the exam. Scored once
on the development questions with the real answers of our first students
([result](../results/2026-12-29-s7-second-look.json)), it caught a model that is wrong every time after 8 looks, but one
that is wrong in every third answer only in 69 of 100 rollouts, and it sent the good model itself off in 6 or 7 of 100.
One bit for each comparison was too little. The rule above uses all of it.

## Options

| | For | Against |
|---|---|---|
| **Compare with the original, by the exam's own numbers** (chosen) | Needs no labels and no judge. Works for whatever the exam measured | Costs a call for each look: 2% of today's bill for good, 10% on trial. Sees that something changed, not who is wrong |
| A judge scores a sample | Says what is wrong | Needs people's labels first, and every judge has a taste of its own. It can come on top |
| Compare meaning with an embedding model | Forgives other words | One more model to run and to trust, and the exam forgives them already |
| Repeat goldens live | The truth is known | They are public after a while, and say nothing about today's questions |
| Only what the app says of the outcome | The truth, from people | Few say anything, and late |

## Consequences

- **A changed app looks like a changed model.** When people begin to ask about other things, the two models may differ
  more. Then the rollout ends though the small model is as it was. That is the safe side, and the drift monitor
  ([ADR-0019](0019-drift-counts-people-not-calls.md)) says whether the questions have changed.
- **An original that gets worse** takes its small model with it, too.
- What a look costs is recorded with the call it belongs to, and never becomes training data by itself.
- A model that answers too much like its teacher isn't noticed: when the original is wrong, both are.
- Cards from before have no such numbers. Their models get no second looks.
