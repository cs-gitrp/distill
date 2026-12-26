# ADR-0008: An approval covers one prompt, one model and one exam

**Status:** accepted, 25 Dec 2026; made stricter the same day after a second review (the whole prompt instead of its first
64 letters, weights looked at while live, files tied by hash)

## Context

A reviewer who inherited the code found that a person could approve one thing and get another:

- A slice was a task's name. DocuMind files about ten different prompts under the name `rewrite`; the student had learnt
  one and would have been sent all ten.
- The card named no weights. Any model could be started under any approved card.
- The rollout could see whether a reply can be read and came in time, not whether it is right. A model that always said
  `{"question": "."}` reached 100%.

## Decision

- **A slice is a prompt.** It is the requests of one app's task whose first message begins and ends with the app's own
  words, all of them. The card carries both ends; the exam only opens for goldens in those words. Anything else under
  the same name goes to the original model. So does a request that offers a tool the exam didn't have, or has under
  another description (added 26 Dec 2026).
- **A model is named after its weights** (`rewrite-` and the start of their SHA-256). The servers know it only by that
  name. The card holds the name, and a server set up with another one stays in shadow. Which weights the live server has
  is looked at every 30 seconds: other ones, twice in a row, end the rollout.
- **Every file of an exam names what it was made from:** plan → weights → answers → scores → card, by hash. Scores of
  another model, a rehearsal, must-pass cases changed after the plan, or a second exam of the same weights are refused.
- **The card brings what was fixed in the exam:** how the app reads a reply, what is added to each request, what counts
  as slow, and the must-pass cases. The server refuses the card when its own settings differ.
- **The must-pass cases are asked of the live model** on every step and then every hour. No step is left before they
  pass; one that fails twice in a row sends everything back, and one about health, money, a loss or access at once.
- **A stop outlives everything.** Once rolled back, a model stays out with that card, also after a restart or when an
  older setup is put back. A start that can't be written down doesn't happen.

## Alternatives

- *Let the miner's slices decide at run time.* It groups by wording it has seen repeat, so a new prompt could fall into
  an old slice. Good for finding work, too loose for letting a model answer.
- *A judge model on live answers.* It costs about what the small model saves, and no judge has been checked yet. Planned
  for a sample of the traffic (S7).
- *Ask the original as well and compare, for a share of the canary.* Better than fixed cases at noticing slow drift, and
  planned with the graded shadow pairs (S6). Fixed cases come first because they need no grading.

## Consequences

A change of any word in DocuMind's prompt moves its calls out of the slice: they go to the original, and the saving stops
until a model has learnt the new one. That is the safe way round. New must-pass cases go in a new file: a card whose
cases file was edited falls back to shadow. The cases say nothing about questions unlike them, so a wrong
answer of a new kind can still get through until graded pairs exist. A quantised copy of a model has other weights,
hence another name, and needs its own card.
