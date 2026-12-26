# ADR-0006: Cheapest fix first

**Status:** accepted, 24 Dec 2026

## Context

Training is expensive and risky. GEPA shows prompt optimisation can beat GRPO with far fewer rollouts on some tasks
(https://arxiv.org/abs/2507.19457). A cheaper hosted model may already be enough. Interviewers will ask "why not just a
cheaper API?".

## Decision

Every slice climbs: **cache → cheaper existing model → prompt optimisation (GEPA) → SFT → GRPO → OPD**. Each rung is a
pre-registered experiment with the slice's δ and cost target; the ladder stops at the first rung that passes on dev,
then the candidate is tested once on the golden set. Skipping a rung needs a recorded rule.

## Consequences

Some slices end at rung 1 or 2 with no training at all; that is a success, counted in savings. The ledger shows the
full climb for every promoted slice, which is the answer to "did you need to train?".

## In phase 1

Only the SFT rung exists. The first slice, DocuMind's follow-up rewriter, goes straight to it, to prove the whole loop
end to end; rungs 0-2 come in PLAN phase 4 (built since: [ADR-0012](0012-the-answer-cache.md),
[ADR-0024](0024-fixes-without-training.md)). Its card compares the trained model with the untrained one and with no
rewriting, so it can't say yet whether a cheaper hosted model or a better prompt would have been enough.
