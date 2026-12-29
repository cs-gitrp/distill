# ADR-0027: The second round learns only from rewrites that found the answer

**Status:** accepted, 29 Dec 2026 · the teacher's replies and the notes are recorded; its plan goes into the ledger before any training

## Context

The first student was taught to say what gpt-oss-20b says. On the development questions the smaller one keeps the time
and costs a sixth, but finds the exact answer 5.9 points less often than its teacher (under 5 are allowed), and four of
the 36 must-pass cases fail. Reading those mistakes shows one pattern. When a question points back ("Is **that** a
reasonable recommendation?", "**which** would you pick?"), it hands the question on as it came.

Our lessons didn't cure it. (The untrained model does the same, word for word in three of those four cases, so it isn't
only copied from the teacher, as we first thought.) Of the 929 training questions 518 point back, and in 175 of these (34%) the teacher filled in
nothing: "Does that mean even occasional personal use disqualifies the deduction?" came back unchanged. The prompt
allows it, for questions that stand alone, and the teacher takes the easy way out. A small model that copies a
teacher copies that first, because it is the easiest thing to learn.

## Decision

**The search decides what is a good lesson, not the teacher.** For every training question:

1. The teacher answers it as DocuMind asks it, and more times with chance switched on: three were planned, and there was
   time on the cards for two.
2. A note says what the question means and which words of the document answer it, as for the exam questions so far. The
   sentence in the note is a candidate too, since somebody wrote it who had to fill in everything.
3. DocuMind's own search is run with each of them.
4. The lesson is the one that puts the answer in the highest place. Among equals it is the one that
   fills in most of what the person left out (counted against the note, by a program), then the teacher's own reply, then
   the shortest. A question for which nobody finds the answer teaches nothing and is left out,
   and so is one that nobody could score.

The development questions and the goldens stay as they are recorded: the teacher's single reply, no choice, no repair.
So the exam is as hard as before, and the student may beat its teacher, since its lessons are better than the teacher is
on average.

**More questions that point back.** The new training conversations lean on what was said more often than those of the first
round. The exam's don't: they keep the first round's mix, or the exam would be about another job.

**New exam questions**, from people and conversations that were never used, about five documents that no training and no
earlier exam has seen. The first round's goldens are spent. They stay on the list of what may never be trained on.

**Two students of the same size sit development, one sits the exam.** Both are Qwen3.5-0.8B: one learns from all
questions as the teacher answered them (old and new), one from the lessons above. So we see what choosing the lessons is
worth, apart from having more of them. The 2B isn't trained again: it is over the time limit in every way of serving we
tried. Which one goes on is decided by the rule of [ADR-0025](0025-two-students-and-shorter-replies.md). No bar moves.

**Adapters in every layer** (added 29 Dec, before the plan is announced). Qwen3.5 mixes words by linear attention in three
of every four layers, and there the parts are called `in_proj_qkv`, `in_proj_z` and `out_proj`. The first round's list had
only the names of ordinary attention, so the student learnt in 6 of 24 of these layers, and in every feed-forward part.
A reviewer of the tau2 training found it. The names are in the announced plan now and the job reads them from there, and
it stops when any layer has a part that would learn nothing. Whether it explains the first result we can't say: round two
changes the lessons too. Both of its students have it, so their comparison stays clean. The two small projections of the
gates (`in_proj_a`, `in_proj_b`, one number for each head) stay as they are: they set how fast the layer forgets.

## Options

| | For | Against |
|---|---|---|
| **Choose among several replies by what the search finds** (chosen) | The judge is DocuMind's code, not a model. Known to work: [RFT](https://arxiv.org/abs/2308.01825), [STaR](https://arxiv.org/abs/2203.14465) | Needs notes for each training question, and three times the teacher's work |
| Leave out the copied ones | A line of code | A copy is right when a question stands alone, and a rule on words can't tell |
| Tell the teacher more strictly to fill in | Cheap | Then the student learns from a prompt the app doesn't use, and the teacher still slips. Better instructions were tried on the small model (rung 2) and missed |
| Reinforcement learning with the search as reward (GRPO) | The same judge, and the student's own mistakes | The next rung. Dearer, and it starts from what this one ends with |
| Only more of the same | Simplest | It is the other student, so we will know |

## Consequences

- **The judge can be fooled one way:** a rewrite may find the right words by luck. With five results to look at and the exact
  words asked for, that is rare, and the lesson is still a question in the teacher's words.
- What the search is good at gets into the lessons: a rewrite that is right, but that DocuMind's search handles badly, is
  left out. For this job that is what we want. For another app the lessons would have to be chosen again.
- The notes are the teacher's as well. Where it misreads a question, the note is wrong and mostly no candidate finds its
  words, so the question drops out. How often that is: of 40 notes of the first round's development questions, read by hand
  after its exam, 29 marked words that answer the question, 5 in part and 6 didn't. The new exam has notes of the same
  kind. They are the same for every model, so they favour none, but they make every difference on the exact answer look
  about a seventh smaller than it is. The plan says so before the training.
- Hindi and Hinglish questions are translated before the search, by the teacher's model as in the app. They get the same
  treatment, and there are few of them (about one in eight).
