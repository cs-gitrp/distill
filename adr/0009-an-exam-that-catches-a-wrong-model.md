# ADR-0009: The exam has to catch a model that is wrong on purpose

**Status:** accepted, 25 Dec 2026

## Context

The bar for DocuMind's rewriter was registered as recall@5: does the search find the right part of the document with the
student's rewrite as often as with the teacher's? But a conversation is about one part of a document. Any question on
its subject finds that part, also one that ignores the follow-up. A model that always repeats the first question of the
chat would have come close to the teacher, and the card would have said "promote".

## Decision

The registered bar stays as it is. Three conditions are added to it (evals/bars/2026-12-25-phase1-l4-method.json):

1. **The exact answer.** Whoever wrote the conversation also copies the words of the document that answer the last
   question. The result that holds them has to be among the first few.
2. **The other half of the reply.** DocuMind also asks whether an opinion is wanted. That was never checked.
3. **A model that is wrong on purpose sits every exam.** It repeats the first question. When it comes within 10 points
   of the teacher, the exam can't tell right from wrong, and the answer is "can't tell" whatever the student scored.

A second review found the same blind spot in the second condition: only about 7% of the goldens ask for an opinion, so a
student that never notices one could still pass. So on those goldens alone it also has to end nearer to the teacher than
to a model that never does (evals/bars/2026-12-25-phase1-l4-added-1.json).

The replies are read and searched by DocuMind's own code, pinned to a commit, and not by a copy of it.

## Alternatives

- *A judge model that compares two rewrites.* Needs people to check the judge first (§5), and says less than the search
  itself, which is what the rewrite is for.
- *Replace recall@5 by the exact answer.* That would be moving a registered bar.
- *Rank of the right part instead of the exact words.* Has the same blind spot: the right part is not the right answer.

## Consequences

Only questions whose answer could be copied whole count for the exact answer, about half of them in a small trial, so
the recording has to be larger. The writer's quotations are a model's work; samples are read by hand and the card says
how many counted. The same rule holds for later slices: no exam without a wrong model in it.
