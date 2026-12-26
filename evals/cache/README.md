# Test pairs for the answer cache

Which questions may share an answer? Each family starts with a question (`? `). Under it stand other wordings of it (`= `)
that may get its answer, and questions that look like it and need another answer (`kind: `). All of it is made up and
written by hand, on 26 Dec 2026, before the rules and before any score.

Kinds: `number`, `date`, `amount`, `unit`, `negation`, `comparison`, `opposite`, `name`, `order` (the same words, other
roles), `language`, `subject`, `who` (another question word), `person` (whose), `scope` (a condition or an order added).

`backend/evals/src/distill_evals/cache_pairs.py` reads the files and draws a practice half and a test half, by family and
language, with a fixed seed. Rules are only tuned on the practice half. The test half is scored once
(`evals/bars/2026-12-26-phase4-l1-cache.json`), with what `chosen.json` names. It has been: `results/2026-12-26-l1-cache.json`.
Other rules need other pairs.
