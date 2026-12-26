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

`second/` is such a set, for the rules after they were changed: written by somebody who had seen neither the rules nor the
first pairs, and read again by somebody who saw no marks (`read_again.tsv`). Only pairs both mark the same way count. It is
used whole, and once (`evals/bars/2026-12-26-phase4-l1-cache-second-set.json`):
`results/2026-12-26-l1-cache-second-set.json`. No near-miss got through, and 3 of 337 rewordings were found.

**The rules are gone since** (ADR-0012). The pairs stay for whatever is tried next. No near-miss of the second set was ever
listed anywhere, so it is still blind for another method, as long as its author doesn't open it.
