# results

From the first experiment in the ledger on, each exam is to write two files (`backend/tools/make_card.py`; no exam has
run yet). `<date>-<eval>-<model>.json` holds everything measured, with the commits, the dataset (its id covers the
goldens), the model's hash and settings, and a hash of each job's output. `cards/`, under the same name, holds the
evidence card: the answer with its confidence intervals and conditions, failures and the ledger entry. The files of
24 Dec 2026 are older and lack some of these.

The Proof page shows only cards made from these files. Home and Replay also show a rehearsal and a simulated drill, from
`frontend/web/data/`.

`2026-12-26-c4-second-set.json` scores today's scrubber on a second set that its builder had not opened: both bars met.
`2026-12-26-c4-names-that-are-words.json` is about people called Lucky or Star: **one bar of the three is missed**, for
such names in small letters. `2026-12-24-c4-scrubber.json` is the version of that day; it has changed since.

`2026-12-25-s6-shadow-isolation.json`: whether a shadow copy makes anyone wait. The widths of its intervals say how small
a delay it could have seen.

`2026-12-26-l1-cache*.json`: whether rules can tell a question in other words from one that only looks like it. `-practice` is
the half they were made on, with the two embedding models that were compared; `l1-cache` the author's own test half, with
the first rules; `-second-set` somebody else's questions, with the stricter last ones. They were safe and found almost
nothing, so they aren't in the product any more (ADR-0012).

`2026-12-26-c3-stitcher-dev.json`: how many agent runs of the first recording are put together exactly, before and after the
repairs it led to. The repairs were made while looking at these very runs, so it decides nothing.
`2026-12-28-c3-stitcher.json` does: 300 runs of a second recording, scored once with the stitcher as it was before that
recording existed. It has been repaired once more since, for what this score showed.

`2026-12-28-c4-canary.json`: whether personal details that were planted in a recording can be found in the store.
`2026-12-28-m1-miner.json`: whether the miner finds an app's jobs without being told their names. Both are of the first
recording of DocuMind's agent.

`2026-12-26-engineer-made-up.json`: whether the Engineer keeps the rules and chooses well, on 300 invented jobs in an invented
lab. No model was trained, so it is no evidence about real ones. `2026-12-28-engineer-made-up-again.json`: the same jobs once
more after a review had tightened the rules. It is no second proof, only a check that nothing got worse.

`2026-12-26-p3-judging*.json`: whether the arithmetic behind the judges holds, on made-up judges whose truth is known.
They say nothing about a real one. The first file scores the code before a review, which then found cases that nobody
had tried and that code got wrong: few conversations, and labels that had already chosen the judge. `-2` scores the
repaired code with those cases, and is the one that counts.

`2026-12-26-teacher-opinion-cases.json`: the teacher itself, asked the four must-pass cases on which people may disagree. It
passes all four, 12 times of 12, so they count for a student as well.

`2026-12-26-env-fidelity-*.json`: how often a practice environment's tools answer as they did in the recording, per tool
and per way of answering. One file is a made-up shop, the other the rehearsal's runs; neither is evidence about real ones.

`2026-12-26-chaos.json`: who still got an answer while things were broken on purpose in a small Kubernetes cluster, with
stand-in models. Its bars are met; the requests that waited or failed all the same are in it too.

`2026-12-26-gateway-overhead.json`: how much time the gateway adds, in every run there was, those on slow machines included.

`2026-12-26-serving-speeds.json`: how fast untrained models answer on one T4, served in 16 ways. Speed only. None meets the
time limit of the first slice; what follows from that is in [ADR-0025](../adr/0025-two-students-and-shorter-replies.md).

`2026-12-28-documind-rewrite-rung-2.json`: better instructions for the untrained small model. **Missed.**

`gpu-ledger.csv` has one row per Kaggle run, failed runs included. `gpu_hours` is the session's wall time with the
accelerator attached (Kaggle bills the session, not the number of cards).

`2026-12-29-s7-second-look.json` and `-2.json`: whether a second look at live answers notices a model that is wrong, on
made-up rollouts of real answers. The first rule missed two bars of three and isn't used. The second misses one by a
little: 943 of 1,000 where 950 were needed.

`2027-01-02-s7-one-in-twenty.json`: whether one wrong answer in ten or in twenty is noticed once the time in shadow says
what is usual. One in ten yes, one in twenty no: one of three bars missed.
