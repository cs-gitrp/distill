# ADR-0017: The Engineer chooses from a short list of moves, and a fixed list of recipes is what a cleverer one has to beat

**Status:** accepted, 26 Dec 2026, tightened on 28 Dec after a review that tried to break it · builds on ADR-0010 (the harness), ADR-0009 (an exam that catches a wrong model)

## Context

The Engineer is to do by itself what a person did for the first slice: look at a job, make the data, try the exam,
announce, train, score, sit the exam once, and put a card before somebody who may approve it. It will spend card hours
while nobody watches. Two things can go wrong: it cheats without meaning to (trains until something passes by luck, looks
at the goldens twice), or it wastes hours.

No first real training has been done yet, so nobody knows how recipes really behave.

## Decision

A package of its own, `backend/engineer` (`distill_engineer`), on the harness.

**What it may do**

- **Code says what is possible, somebody chooses.** Which moves are possible is worked out from the steps so far, in one
  place (`where.py`). The harness refuses everything else. Most of the time one move is left, and nobody is asked. What
  is left to choose: the next recipe, whether the best one so far sits the exam, and whether to leave the job.
- **It only sees numbers, words from a fixed list, and names our own systems made.** No text from an app has a way in, so
  nothing typed there can tell it what to do.
- **What can be known before is asked before:** who may teach, too few calls or goldens, a provider that is cheaper than
  a machine of one's own, an exam that can't tell a wrong model from the right one. None of it costs a card hour.

**What keeps it honest**

- **One announcement for the whole search.** It says which recipes may be tried, that there are at most six, and that the
  best one in development sits the exam, once. So six tries are not six chances to pass by luck.
- **Goldens are used up in the ledger, not in the run.** A data set that was announced before can't be announced again,
  by any run, unless the ledger says that its goldens stayed closed. We found this while writing the tests: a second run
  of the same job would have opened them again.
- **An exam that broke off was the exam.** It has one try. Whatever goes wrong once it has begun, the goldens count as
  opened, unless the lab knows for sure that it never read them. The result is "undecided", and nothing more is trained.
- **What was announced decides.** The rule stands in the announcement itself, and the card is made by that one, also when
  the code has another by then. Without its announcement in the ledger, nothing is trained and no exam is sat.
- **Every result is looked at before anything rests on it:** the right model, all the goldens answered, not more hours
  than it had, and a yes that agrees with the ledger.
- **Every announcement gets an end.** A run that is called off or gets stuck leaves a result that says so, and how many
  trainings it began.
- **They stay closed without a real chance.** Below 10% by the development score, the job ends with "no recipe works".
- **It can't give up because it wants to.** It may leave a job only for a reason that is true, and code knows which are.
  Too few hours for the smallest training and an exam is one; it is known before anything is announced.
- **It can't approve.** The last thing it does is show a card. There is no action for more.

**Who chooses**

- **A fixed list of four recipes is the default.** The first with an even chance to pass sits the exam.
- **Whatever looks cleverer has to beat it first,** a language model included, by a rule registered before
  (`evals/bars/2026-12-26-phase6-engineer-made-up.json`).

## What we measured

A made-up lab with 300 jobs whose right ending is known, 213 of them worth moving. The verdicts come from the real rule
and the ledger is a real one; no model was trained
([results](../results/2026-12-26-engineer-made-up.json), each measured once, on jobs nobody had tried before).

| Who chooses | Jobs worth moving that ended with a yes | Card hours for each job |
|---|---|---|
| **The list** | 140 (66%) | 2.4 |
| Goes on from the last result | 124 (58%); 1.9 to 13.3 points fewer | 3.0 |
| Chance | 38 (18%) | 1.8 |
| Knows the best recipe already | 201 (94%) | 1.4 |
| The list, but asks for anything at all half of the time | 106 (50%) | 2.1 |

- No rule was broken in 1,500 runs, by a check that reads the ledger and the lab's own records and trusts nobody. All
  2,346 refused requests said why.
- No model that is 3 points or more behind was put before a person (0 of 300, at most 1.0% with 95% confidence). That is
  the work of the exam and its rule, whoever chooses.
- A job with something in the way that can be known before cost no card hour.
- The list loses most where the recipe matters much: 37 of 88 such jobs. The others mostly end with "can't tell".

After the rules were tightened on 28 Dec, the same 300 jobs were tried
[once more](../results/2026-12-28-engineer-made-up-again.json), to see that nothing got worse: every bar is met, and all
but the one that asks for anything at all (118) end as in the table. Between the two, this check caught a mistake in the
tightening itself: a rounded number turned one yes right at the edge into a no.

The first version of this lab drew the big model's development answers anew for every small one, and made the scores look
rougher than they are. A practice run that broke a rule showed it. All numbers here are from after the fix.

## Alternatives

| Option | Why not |
|---|---|
| Let a language model plan the whole ladder | The order of things is a matter of rules. A model would get it right most of the time, and "most" isn't enough for goldens |
| Go on from the last result, one change at a time | What a person would do. It didn't beat the list: with 120 to 260 development questions, the scores are too rough to tell one small step from the next |
| One announcement for every recipe | Six announcements, six exams, and one in six passes by luck far more often than the rule allows |
| A search library (Optuna, ASHA) | Made for hundreds of cheap tries. We have at most six, each an hour of a card |
| Rules in OPA | They would be a second place that knows the order. Rules that differ between tenants (hours, who approves) can go there later |

## Consequences

- The Engineer hasn't trained anything. Its lab for Kaggle comes after the first real run was done by hand, and the list
  is looked at again with what real recipes did.
- The made-up lab is our guess at how recipes behave. It shows that the rules hold. It can't show that the list is right.
- A newer data set of the same job counts as a new one, though some of its goldens may be the same questions. Nothing
  notices that yet.
- ADR-0024 wants both cheaper rungs on record before a training. The Engineer doesn't ask for that yet.
- Only the lab can hold the week's hours for several runs, so it has to count and start in one go. The made-up one does;
  the one for Kaggle has to.
- Its steps are in the harness's journal, and no screen shows them yet (U6).
