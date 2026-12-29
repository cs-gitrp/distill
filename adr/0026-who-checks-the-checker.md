# ADR-0026: Who checks the checker: an exam that doesn't trust the big model

**Status:** accepted, 28 Dec 2026 · sat on 29 Dec (ledger entries 8 and 9): passed by the letter, too little to use

## Context

After an answer is written, DocuMind asks gpt-oss-20b whether the document supports each of its sentences. In the first
recording that was 38.7% of the bill, almost as much as the answers themselves (45%). So it is the next job for a small
model. The plan was to measure a student by how often it agrees with the big model and with people's labels.

Reading the recorded calls showed that the first half of that is no measure. The big model is wrong in a pattern: it
called true sentences unsupported because no passage was cited for them, though the text it had been given said so. And
16% of the calls checked nothing: the answer was an honest "I can't find this". A student that copies this teacher
learns the pattern, and an exam that asks for agreement rewards it for that.

DocuMind's own code made it worse. A yes counts only if its quote stands in the passages, and the model likes to write
"(Passage 4)" behind a quote. That turned 122 of its 628 yes into a no, one in five; since a repair in DocuMind
(`a77a17c`, 28 Dec 2026) it is 52, and no yes was lost by it. The big model sits the exam with the repaired code. Still
open is the missing citation: 678 of the 1,070 recorded sentences cite no passage, and the model called 315 of them
unsupported. How many of those the text does support isn't measured yet.

## Decision

**The big model sits the exam like everybody else.** The truth comes from two places that don't ask it:

| Part | What | Why its truth holds | Size |
|---|---|---|---|
| `certain` | Sentences copied from a document, and the same with another number, with a "not", or held against another passage. From DocuMind's own tests, four documents its small checker never saw | By how they were made | 775 |
| `people` | Claims of Wikipedia and the pages they cite ([WiCE](https://github.com/ryokamoi/wice), test part), and 72 claims about DocuMind's documents labelled by hand | People read them | 1,316 + 72 |

What DocuMind does with a claim is let it stand, or mark or remove it. So "partly supported" counts as not supported,
and two mistakes are counted apart: refusing what is true, and letting through what isn't.

**Everybody is asked the way they would be in use.** The big model gets DocuMind's own prompt, and DocuMind's own code
reads the reply, where a yes needs a quote that really is in the passages. Small ones give a score. From which score on
it means yes is chosen on other claims, by a rule in the code.

**Small models that exist go first** (rung 1 of [ADR-0006](0006-cheapest-first-ladder.md)): four open ones made for
this, all under MIT or Apache-2.0, and DocuMind's own. Each sits the exam twice: alone, and in front of the big model,
which is then asked only about what the small one isn't sure of. Training comes after that, if none is good enough.

**A program decides** ([registered](../evals/bars/2026-12-28-phase2-verify.json) before anybody sat it): at most 3
points behind the big model, at most 3 points more let through, and surely better than counting shared words, on both
parts. Several can pass: one that works alone goes first, then the one that lets the least through on real claims.

**Counting words is the checker that is wrong on purpose** ([ADR-0009](0009-an-exam-that-catches-a-wrong-model.md)). For
the rewriter it has to end 10 points behind the teacher. Here it can't: on the claims that only choose the cut it is
already right on 71 of 100 real ones, because a claim that is false on Wikipedia often uses other words too. So instead
everybody, the big model included, has to be better than it with 95% certainty. If the big one isn't, the exam tells
nothing and the answer is "can't tell".

**A pass is only the first of three steps.** Next, on the app's own recorded calls: at least a fifth of them no longer
need the big model, at a third of the cost at most and in at most 1.1 times its time. Then shadow, as always.

## Options

| | For | Against |
|---|---|---|
| **Truth that needs no model** (chosen) | Shows mistakes the big model makes itself | Wikipedia isn't DocuMind's documents, and sentences changed by a program are easier than real slips |
| Agreement with the big model | Cheap, as much as we like, the app's own text | Rewards its mistakes |
| A bigger model as judge | Reads better | Another model to trust, and it would have to be compared with people first ([ADR-0020](0020-a-judge-is-compared-with-people-first.md)) |
| Only people's labels on DocuMind's answers | The best there is | 72 today. 200 are planned |
| **One cut for each model, from other claims** (chosen) | The same rule for everybody, and the exam stays unseen | A model whose scores mean something else on DocuMind's text is cut in the wrong place |

## Consequences

- **WiCE's own limits come along.** About one label in six of such sets [is unclear or wrong](https://arxiv.org/abs/2506.13342),
  enough to change an order of merit. The same labels hold for everybody, so a difference suffers less than a level.
- **The passages are easier than in life.** A Wikipedia page is long, so everybody gets at most eight passages, and those
  in which people found their evidence are always among them. WiCE calls that oracle retrieval, and so do we.
- Some of these models may have seen WiCE's pages before, the big one too. We can't check that.
- Not asking at all is cheaper than any small model: an honest "I can't find this" needs no check. DocuMind does that
  since 28 Dec (`3786b5e`). In the second recording 34 of 370 checks still held nothing but such a sentence (9%).
- A trained student would need labels that aren't the big model's word alone. That is a decision for then.
- **The first run ended without a result** (28 Dec 2026): DocuMind's own small checker reads on the processor and wasn't
  done after two hours, when Kaggle stops a run and keeps nothing of it; two others had asked for more memory than the
  card has. Nobody saw a score. Now each part is written down by itself, that one sits it on a machine without a card,
  and long passages go in smaller batches. The exam, the models, the cuts and the rule are the same.

## What came of it (29 Dec 2026)

[Everything measured](../results/2026-12-29-documind-verify-rung-1.json). In percent; the first number is how often it is
right, the second how much of what isn't supported it lets through:

| | `certain` | `people` | Calls that no longer need the big one |
|---|---|---|---|
| gpt-oss-20b, as DocuMind asks it | 93.7 · 4.0 | 80.6 · 9.3 | |
| DocuMind's own small checker | 97.2 · 5.2 | 79.5 · 16.5 | |
| FactCG | 92.8 · 12.5 | 83.3 · 9.8 | |
| MiniCheck, T5 | 92.8 · 10.0 | 82.1 · 18.0 | |
| MiniCheck, DeBERTa | 93.7 · 9.2 | 79.2 · 10.0 | |
| HHEM | 92.5 · 14.0 | 79.0 · 9.8 | |
| Counting words | 73.8 · 50.4 | 67.8 · 35.3 | |
| DocuMind's own, then the big one | 95.9 · 4.7 | 82.6 · 10.9 | 7.6 |
| **FactCG, then the big one** | 95.6 · 4.2 | 82.9 · 9.6 | 5.0 |

- **Nobody is good enough alone.** Each lets too much through on one part or both. FactCG misses one changed number in
  five, and the big one itself one in eight. DocuMind's own does best on sentences changed by a program, which is what it
  was trained on, and lets 16.5% through where people wrote and judged the claims.
- **In front of the big one all of them are as good as it, and that saves next to nothing.** A call holds several claims,
  and it is saved only if the small one is sure of every one of them.
- **The rule had a hole.** A pair whose small model is never sure is the big model under another name, and meets every
  bar. As registered the rule chose such a pair (HHEM's). An [addition](../evals/bars/2026-12-29-phase2-verify-added-1.json),
  written before FactCG sat again, says that such a pair is no candidate; then it is FactCG's.
- **We asked FactCG wrongly the first time,** in MiniCheck's words. It accepted only 57% of sentences copied word for
  word. Asked as its makers do, 99%. It is the only one that sat twice.
- **What follows:** the next step wants 20% on DocuMind's own recorded calls. 5.0% here makes that unlikely, and nothing
  goes into DocuMind on this result. The slice needs a student of its own, with labels that aren't the big model's word
  alone: sentences changed by a program, which are free, and the ones people label.
