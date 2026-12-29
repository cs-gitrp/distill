# ADR-0022: Every model keeps a list of whom it learned from that can be asked, not read

**Status:** accepted, 26 Dec 2026 · carries out PRD K3, C7 and B5 · builds on ADR-0003 (deletions stay deleted)

## Context

`/v1/forget` removes a person's records and keeps them out of every later training set. Two things are missing. A
training set that was exported before the deletion still holds them, and so does a model that was trained on it. "Which
models learned from this person?" has no answer today, and without one a deletion is only half done.

Nobody can take one person out of trained weights again and prove it. What can be done is to train without them and stop
using the old weights, by a date.

## Decision

**A model is written down before it learns.** Right before training, the job sends the model's name and the ids of the
records it wants to use. In one transaction the store says which of them may not be used (deleted, past 90 days, never
there, or not an original model's answer) and notes the rest. A job that gets no answer doesn't train. The same question
can be asked of goldens before an exam.

**The list can be asked, not read.** For each model we keep a random salt and, for each person, conversation, document
and run it learned from, the hash of the salt with their code. Whoever comes with a code learns whether it's in.
Whoever opens the list sees neither codes nor how often somebody is in, and can't lay two models' lists side by side.

**What a deletion reached is worked out, never noted.** Deletions are kept for good already, as blocks. A model is
reached when a block that came after its start is on its list. There is no second place that could miss one in a crash.
Deletions are numbered and a start remembers the last number, so a clock that is put right in between hides nobody. If it
was ahead at a deletion, the seven days count from the first start that knows better. What was trained further from a
reached model is reached too, so nothing is built on a training that nobody has called ready, or on a model whose files
and list are gone.

**A start that came to nothing stays on the list.** The job may have died after it wrote its weights somewhere. When it
begins again under the same name, the first start is put aside as ended, and a deletion that reached it isn't done until
somebody has looked for its files.

**A reached model has seven days** (a server can ask for fewer, or up to 30). It goes on answering meanwhile, and the
approver, the board and the webhook say until when. When the time is over it's rolled back and the original answers
again. A deletion counts as finished when every model it reached is retired **and** somebody has confirmed that the
files are gone: we can't see into other disks, so the report says who still has to do what.

**No list, no service.** A model that learned from real records and isn't in the store can't be started, and is rolled
back if it runs. Losing the store file must not turn into "nobody is in it". The list and the card must be about the same
weights and agree on whether real people are in them. Made-up data needs no list; the card says what the model learned
from.

**A store that can't be read isn't a lost one.** Until it's back, the deadlines that are known hold, and a model nobody
can look up is asked nothing. It isn't rolled back: a rollback is for good, and a server that restarts while the old one
still has the file would end a model that did nothing wrong. A model that has ended is asked nothing either, not even in
shadow.

**Weights count, not names, and across a customer's apps.** One app may be answered by a model that another one trained.
So whoever holds a training key can also have such a model taken back, by saying that the same weights learned from
somebody. That only brings the original back. Models of two customers never touch.

**Cards about real records show no text.** The failures on a card quote questions. With real people's records only
their ids stay.

**A run, and everything since a moment (added 29 Dec 2026).** The app's own key also deletes one run, by its id. All that
an app has sent since a moment goes with the approver's key only, for an app that leaves, or one whose text was kept for
a while under a wrong setting. The app's key lies on every machine of the app, and neither a mistake there nor a thief
may wipe three months. The time has to be said, with its zone: one that was forgotten must not mean "all".

There is no "until a moment". Every message of a chat brings the earlier ones along, so the calls after such a moment
would still hold the words from before it. Old records go by the keeping time instead, which the whole store has.

Such a deletion names no person, so it reaches every model whose newest record is from that time or later.

## How long the list lives

| | What it means | |
|---|---|---|
| With the records, 90 days | Nothing about a person is left after 90 days. But who deletes on day 100 can't be found in a model that still answers | |
| Until the model retires at 90 days as well | Clean, and every model would have to be replaced on a fixed day, asked or not | |
| **As long as the model or its files exist** | A later deletion still reaches it. The price: hashes that say "in", after the text is long gone | chosen |

DocuMind's privacy page says that records are kept for at most 90 days. This list isn't a record of anything someone
wrote, but people should know about it. **So the page gets a sentence about it before the first model learns from real
DocuMind records.** Until then every training job refuses real records anyway.

## Alternatives

| Option | Why not |
|---|---|
| MLflow or W&B as the registry | They link a run to a dataset, not to a person, and would be another server that must never miss a deletion. Models can be copied there for people who like that view; nobody asks it about deletions |
| OpenLineage, Marquez | Lineage between jobs and tables. Same gap |
| Keep the ids of the records | The store forgets them after a deletion, so there would be nothing to match |
| Keep the codes as they are | Works, and is a list of people for whoever opens the file |
| A Bloom filter for each model | Smaller, and sometimes says "in" for people who aren't. The lists are small enough |
| Unlearning | No method can prove that the influence is gone |
| Stop a reached model at once | Anybody who deletes their account would switch off everybody's model. With many people that's every day |
| Train in shards, so that only one has to be redone (SISA) | Pays for big models. A small one takes an hour to train again |

## Consequences

- The approver's key can't also be a reader's, a training job's or one that a model's server gets to see, or the server
  doesn't start. Otherwise a job could write its own model down and approve it.
- Many people deleting means training again every week. For a small LoRA model that's about an hour on a free card. The
  drift checks ask for a new training for other reasons too, and either settles both.
- The Engineer and every training job go through the same question. The rewriter's job on Kaggle still refuses real
  records; it changes when the first real set is due.
- Getting a training set out of a running server isn't built. It needs the right `run` (ADR-0023).
