# results

From the first experiment in the ledger on, each exam of a small model writes two files (`backend/tools/make_card.py`).
`<date>-<eval>-<model>.json` holds everything measured, with the commits, the dataset (its id covers the goldens), the
model's hash and settings, and a hash of each job's output. `cards/`, under the same name, holds the evidence card: the
answer with its confidence intervals and conditions, failures and the ledger entry. The files of 24 Dec 2026 are older
and lack some of these.

The Proof page shows only cards made from these files. Home also shows a simulated drill, from `frontend/web/data/`, and
says so.

`2026-12-29-documind-rewrite-e2d40fea1f81.json`: **the first trained small model, turned down.** It was to rewrite DocuMind's
follow-up questions in the place of gpt-oss-20b. It broke 4 of 36 must-pass cases, and that is the no.
On quality alone it would have been "can't tell": 3.8 points behind (1.3 to 6.4) where it had to be surely under 3. The
cost (16%, on a machine that is always busy) and the time (95% of the original's, one question at a time) were met. The
same gpt-oss-20b wrote the conversations, marked the exact answers, taught the student and sat the exam as the original,
so where that model errs by habit, the exam may not see it. The card is in `cards/`.

`2026-12-29-documind-rewrite-two-seeds.json`: the same small model trained twice, and packed in 8 bits, on the development
questions. Packing changed no verdict. The two trainings find equally well, but the second raises as many false alarms
about opinions as the original, 13 against 6.

`2026-12-26-c4-second-set.json` scores today's scrubber on a second set that its builder had not opened: both bars met.
`2026-12-26-c4-names-that-are-words.json` is about people called Lucky or Star: **one bar of the three is missed**, for
such names in small letters. `2026-12-28-c4-names-that-are-words-2.json` is the next version on somebody else's set:
**two bars of the three are missed**. `2026-12-24-c4-scrubber.json` is the version of that day; it has changed since.

`2026-12-25-s6-shadow-isolation.json`: whether a shadow copy makes anyone wait. The widths of its intervals say how small
a delay it could have seen.

`2026-12-26-l1-cache*.json`: whether rules can tell a question in other words from one that only looks like it. `-practice` is
the half they were made on, with the two embedding models that were compared; `l1-cache` the author's own test half, with
the first rules; `-second-set` somebody else's questions, with the stricter last ones. They were safe and found almost
nothing, so they aren't in the product any more (ADR-0012).

`2026-12-26-engineer-made-up.json`: whether the Engineer keeps the rules and chooses well, on 300 invented jobs in an invented
lab. No model was trained, so it is no evidence about real ones.

`2026-12-26-p3-judging*.json`: whether the arithmetic behind the judges holds, on made-up judges whose truth is known.
They say nothing about a real one. The first file scores the code before a review, which then found cases that nobody
had tried and that code got wrong: few conversations, and labels that had already chosen the judge. `-2` scores the
repaired code with those cases, and is the one that counts.

`2026-12-26-teacher-opinion-cases.json`: the teacher itself, asked the four must-pass cases on which people may disagree. It
passes all four, 12 times of 12, so they count for a student as well.

`2026-12-26-env-fidelity-*.json`: how often a practice environment's tools answer as they did in the recording, per tool
and per way of answering. One file is a made-up shop, the other the rehearsal's runs; neither is evidence about real ones.

`2026-12-26-serving-speeds.json`: how fast untrained models answer on one T4, served in 16 ways. Speed only. None meets the
time limit of the first slice; what follows from that is in [ADR-0025](../adr/0025-two-students-and-shorter-replies.md).

`2026-12-28-documind-rewrite-rung-2.json`: better instructions for the untrained small model. **Missed.**

`2026-12-29-documind-verify-rung-1.json`: can a small model that already exists check DocuMind's claims? **Passed by the
letter, of no use yet:** the pair that passes spares the big model 5.0% of the calls, and the next step wants 20%.
[ADR-0026](../adr/0026-who-checks-the-checker.md) has the table and the two mistakes that were ours.

`gpu-ledger.csv` has one row per Kaggle run, failed runs included. `gpu_hours` is the session's wall time with the
accelerator attached (Kaggle bills the session, not the number of cards).
