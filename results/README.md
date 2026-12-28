# results

From the first experiment in the ledger on, each exam is to write two files (`backend/tools/make_card.py`; no exam has
run yet). `<date>-<eval>-<model>.json` holds everything measured, with the commits, the dataset (its id covers the
goldens), the model's hash and settings, and a hash of each job's output. `cards/`, under the same name, holds the
evidence card: the answer with its confidence intervals and conditions, failures and the ledger entry. The files of
24 Dec 2026 are older and lack some of these.

The Proof page shows only cards made from these files. Home and Replay also show a rehearsal and a simulated drill, from
`frontend/web/data/`.

`2026-12-24-c4-scrubber.json` scores the scrubber of that day on the kinds of detail it looked for. It has changed
since, and its test half can't be scored again: today's version has no score until it has been through a second, blind
test set.

`2026-12-25-s6-shadow-isolation.json`: whether a shadow copy makes anyone wait. The widths of its intervals say how small
a delay it could have seen.

`2026-12-26-l1-cache.json`: whether the answer cache ever takes another question for the same one. `-practice.json` is the
half the rules were made on, with the two embedding models that were compared. Both are of the first version of the
rules; they are stricter since (ADR-0012).

`2026-12-26-c3-stitcher-dev.json`: how many agent runs of the first recording are put together exactly, before and after the
repairs it led to. The repairs were made while looking at these very runs, so it decides nothing.
`2026-12-28-c3-stitcher.json` does: 300 runs of a second recording, scored once with the stitcher as it was before that
recording existed. It has been repaired once more since, for what this score showed.

`2026-12-28-c4-canary.json`: whether personal details that were planted in a recording can be found in the store.
`2026-12-28-m1-miner.json`: whether the miner finds an app's jobs without being told their names. Both are of the first
recording of DocuMind's agent.

`2026-12-26-engineer-made-up.json`: whether the Engineer keeps the rules and chooses well, on 300 invented jobs in an invented
lab. No model was trained, so it is no evidence about real ones.

`2026-12-26-teacher-opinion-cases.json`: the teacher itself, asked the four must-pass cases on which people may disagree. It
passes all four, 12 times of 12, so they count for a student as well.

`2026-12-26-env-fidelity-*.json`: how often a practice environment's tools answer as they did in the recording, per tool
and per way of answering. One file is a made-up shop, the other the rehearsal's runs; neither is evidence about real ones.

`gpu-ledger.csv` has one row per Kaggle run, failed runs included. `gpu_hours` is the session's wall time with the
accelerator attached (Kaggle bills the session, not the number of cards).
