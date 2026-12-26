# ADR-0019: Drift is told by counting people, with checks of our own

**Status:** accepted, 26 Dec 2026 · carries out K1 and K2 · replaces Evidently in TRD §7.19 · a person still approves (ADR-0005), and a rollback is the one of ADR-0008

## Context

A model that passed its exam passed it on the questions of that time. When people begin to ask something else, the
exam says nothing any more, and nobody notices: the answers read as well as before. So today's calls have to be
compared with the ones the model learnt from.

No two days are alike, though. A Sunday brings other people than a Tuesday, one person sends three hundred messages,
and twenty messages of one conversation are about one thing. A check that takes every call for an opinion of its own
is sure of a change every week, and after the third false alarm nobody reads the fourth.

The plan named Evidently. It first had to win a comparison, by a rule written down before anything was built.

## Decision

**Six small checks of our own** (`distill_evals.drift`, numpy only): length, language, words, tools, instructions, and
how the app says its runs went. Every six hours the last day and the last 7 days are compared with the time the model
learnt from.

- **People count, not calls.** What one person did on one day is one unit. The same person on several days tells less
  than as many different ones. How much days differ by themselves is measured on the model's own days and adds doubt.
- **Drift is a change that is both sure and large.** The chance of a false alarm is shared among all questions of a
  look.
- **"Can't tell" is an answer,** for a check and for the slice. No text, fewer than 20 people, fewer than 7 days to
  compare with, or so few people that a change of 30 points could be missed: none of that is called fine. If it lasts
  a week, people hear of it once.
- **New words are found by a reader that never saw the person it judges.** It also knows how strange each of the
  model's own days looked beside the others.
- **`hard` is something the model doesn't know:** a tool, a form of answer, or other instructions around the question,
  in 5 of 100 calls. A language takes ten people as well, and an app that says who they are, because people choose it.
  The slice goes back to the original model by the rollback that exists.
- **`soft` writes one decision to the experiment ledger,** with the slice, the model, the checks and the numbers, and
  no word that somebody wrote. The same check asks again after 4 weeks at the earliest. A `hard` one is written too.
  Nothing trains or promotes by itself.
- **It runs beside the server,** and reads and counts in a process of its own that ends afterwards.

### Compared on the practice half

100 slices of 28 days where nothing drifts, and 40 slices of each of nine drifts at 200 people a day
(`results/2026-12-26-k1-drift-methods.json`). All got the same calls, read by our reader. "Quiet enough" is at most 4
false alerts in these 2,800 days; the others got the best limits for that, one per column, from the same slices.

| | False alerts at its usual limits | Drifts found when quiet enough | Needs |
|---|---|---|---|
| **Ours** | 0 | **99%** | numpy |
| Tests that count every call (K-S, chi-square, a word classifier) | 267 | 81% | numpy |
| Population stability index | 158 | 43% | numpy |
| Evidently 0.7.23 | 300 | 35%, with none of its 4 false alerts used | 83 packages, 589 MB, 1.7 s a comparison |

- Left as it comes, Evidently finds every drift, and at some time in the 28 days it also calls every one of the 100
  quiet slices drifted.
- Made quiet, all three go blind to a new subject and to another mix of languages. What one person or one odd day does
  to them is as large as the drift.
- Evidently reports a column, a method and a number, and somebody has to know what they mean. Ours says "17% of people write
  about things the model has rarely seen. On an ordinary day it was 2%."
- As its own requirements resolve today it doesn't start (it breaks with pandas 3).
- Of drifts about half that size, at 100 people a day, none of them finds more than 11% within a day once quiet, ours
  included. Given 14 days, ours finds a new subject, another mix of languages and worse outcomes after 2 to 4 days
  (median), and messages a third longer practically never (2 of 100).

Every limit here, ours too, was set on this half, so the numbers flatter all four. We also made the traffic and know
what our checks look for. The test half, with other words and seeds, judges ours; it is scored once.

## Alternatives

| Option | Why not |
|---|---|
| Embeddings of every text, as the TRD had it | Too heavy beside a gateway with 2 processors. **Lost by that:** old words with a new meaning, and a new subject in words the model knows |
| Alibi Detect | Business Source License |
| The dataset's own rows as the reference | They are chosen: near copies dropped, people capped, earlier turns left out. Everyday traffic would look like drift on the first day. So a slice names the time (`"learnt": ["2026-11-01", "2026-11-29"]`), and the server reads its own records of it |
| `hard` when the words the slice is known by change | Those calls already go to the original model by themselves. A rollback would only cost the approval, so it is `soft` |
| `hard` for any drift | Length, words and outcomes are matters of degree, and a rollback ends an approval. A person decides |

## Consequences

- **A slice without `learnt` isn't watched.** Nor can one be whose model learnt from calls recorded elsewhere.
- **It needs people.** With about 100 a day it nearly always has an answer; with 40, 6 looks in 10 say "can't tell".
  New tools and instructions are seen with fewer.
- **Records live for 90 days.** Once a part of the learnt time is gone, nothing can be called never seen, so `hard`
  stops too; later nobody can tell at all.
- Whoever disagrees with a `hard` one takes `learnt` out of the slice or lets it begin later. Otherwise the next look
  sends a newly approved model back again.
- **What users can do with it.** Ten accounts that write in a new language push the model out of a small slice; so do
  three where users bring tools of their own. That costs money, not quality. In an app that names nobody, one busy
  person looks like many, and can cause a request for a ladder run, but no rollback.
- Not seen: one or two changed words in the instructions, a sentence taken out of long ones, and which tools the model
  calls, in what order. Only the tools that are offered are looked at.
- A new version of the scrubber can look like a change of the app. After one, `learnt` should begin later.
- The traffic it was measured on is made up. How often it is wrong about real people isn't known.
