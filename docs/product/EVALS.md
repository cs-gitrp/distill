# Distill: Evaluations

**Status:** what has been measured is in `results/`, and its [README](../../results/README.md) says what each file is. The
first small model sat its exam on 29 Dec 2026 and was turned down (§9.1). Every number here without a source is a target · Companion: [PRD](PRD.md) · [TRD](TRD.md) ·
[DATA](DATA.md)

**Rules (from CardioSense and DocuMind, applied here):**

1. Every bar is **pre-registered**: written before any result exists, committed with a date, never moved. Phase 1's are
   in `evals/bars/`; a later phase's bars go there before its first run. A miss is published as a finding; the feature
   is fixed, not the bar. Deviations are dated notes, not edits.
2. **No number is invented.** Every value in this file is a target unless its source is named. Results go in `results/`
   JSON files and the evidence cards, each traced to its run.
3. **Same tasks before and after**, or it isn't a comparison. Paired tests everywhere.
4. **Read failures by hand** before believing a score: at least 20 failures per eval, or all if fewer.
5. **Test sets never train.** Golden sets are time-split and user-split; public benchmarks are used once per model.
6. **Report by source:** real vs synthetic traffic, and by environment fidelity level (F0-F3), always separately.

---

## 1. What is measured, at a glance

| Layer | Eval | Ground truth from | Section |
|---|---|---|---|
| Capture | Gateway conformance, overhead, stitch accuracy, PII recall | Constructed test suites with known answers | §2 |
| Mine | Slice purity, savings-estimate accuracy, distillability calibration | DocuMind's known roles; measured savings after promotion; ledger outcomes | §3 |
| Prove (core) | Non-inferiority on golden trajectories, step-level grading | Held-out production runs (time-split), human-reviewed goldens | §4 |
| Judges | Judge vs human agreement, bias, PPI-corrected rates | Human labels (Chandan + customers) | §5 |
| Environments | Replay/simulation fidelity | Recorded tool results held out | §6 |
| Training | Reward vs dev divergence, forgetting | Dev golden set, BFCL | §7 |
| Public | tau2-bench (τ-bench 2.0), BFCL | Benchmarks' own checkers + human-played calibration | §8 |
| Dogfood | DocuMind roles, CardioBot safety | DocuMind's frozen benchmark (once), CardioBot's 300-question set | §9 |
| Ship | Router risk control, cache false hits, canary detection, rollback time | Shadow pairs, planted regressions | §10 |
| Engineer | Ladder efficiency, policy compliance, injection resistance | Ledger, planted attacks | §11 |
| Cost | Cost and latency per task | Metered tokens × dated prices; timers | §12 |

---

## 2. Capture

**Measured:**

- Conformance: the first 100 of the 500 requests, all identical
  ([a test](../../backend/gateway/tests/test_conformance.py) that runs on every pull request).
- PII recall: 743 of 750 details (99.1%) of the kinds the bar is about, and all 225 Aadhaar, PAN and card numbers,
  scored once on 26 Dec 2026 on a second set that nobody who built the scrubber had opened
  ([results](../../results/2026-12-26-c4-second-set.json)). With the newer kinds it is 959 of 972. Names in Hindi
  script, the weak spot of the [first score](../../results/2026-12-24-c4-scrubber.json) (109 of 127), are now 66 of 66.
  Home addresses are still not looked for (0 of 30), nor are birth dates. The sentences are made up; real chats are
  messier. How blind it was, with every slip, is in the results file.
- Names that are also words (Lucky, Honey, Baby) and words that look like names ("Authorized Provider") have a set and
  bars of their own since 26 Dec ([bars](../../evals/bars/2026-12-26-phase1-c4-names-that-are-words.json)): at least 95%
  of such people found, in small letters too, and at most 1% of the questions about documents changed. The half used
  for building passed them ([ADR-0015](../../adr/0015-words-that-are-also-names.md)). **The other half, scored once on 26
  Dec, misses one of the three** ([results](../../results/2026-12-26-c4-names-that-are-words.json)): in small letters 590
  of 659 mentions were hidden (89.5%). 55 of the 69 misses are two names, "star" and "bright". With a capital it is 541
  of 541, and no question about documents was changed (0 of 300).
- **A second set of such names, written by somebody who has not read the scrubber, misses two of three** (28 Dec, scored
  once, [results](../../results/2026-12-28-c4-names-that-are-words-2.json)): 789 of 863 mentions in small letters (91.4%), 806 of
  810 with a capital (99.5%), and in 30 of 300 conversations about nobody of that kind something was taken for a name,
  where 3 were allowed. On the builder's own practice set the same version had 97.6% and 0 of 300. So the practice set
  was too easy: it had no roles ("Ward Sister", "Fire Warden") and too few ways to speak of a person.
- **A third set, by somebody else again, misses the same two** (29 Dec, scored once after the rules had been changed,
  [announced](../../evals/bars/2026-12-29-phase1-c4-names-that-are-words-3.json),
  [results](../../results/2026-12-29-c4-names-that-are-words-3.json)): 800 of 893 mentions in small letters (89.6%), 792
  of 829 with a capital (95.5%, met), and something taken for a name in 231 of 600 conversations about nobody of that kind
  (38.5%, where 1% is allowed and we had expected about 5%). 273 of the 348 replaced phrases stand in Hindi sentences:
  "haan", "zameen", "jurmana".
- Overhead: a first look, not the bar's setup (ADR-0004).

**Checked by unit tests only:** fail-open, no raw PII stored, the contamination guard. **Not measured yet:** stitching.

| Metric | Set | Ground truth | Pass bar (pre-registered) |
|---|---|---|---|
| Pass-through conformance | 500 recorded requests across OpenAI-format features (stream, tools, parallel tools, JSON schema, logprobs, errors) | The upstream's own response, captured directly | 100% semantically identical (same content, tool calls, finish reason; ids/timestamps excluded) |
| Gateway overhead | k6 load at 50, 200, 1,000 RPS against a fake upstream with fixed latency | Timer difference vs direct call | p99 < 15 ms in production-like setup (kind on Actions as proxy); prototype Space: measured and published, no bar |
| Fail-open | Chaos: kill ClickHouse, Redpanda, router, Redis, student server in turn | Requests must still succeed via original | 100% success, 0 user-visible errors |
| Stitch accuracy | 300 DocuMind agent runs with true run ids hidden | True run ids from the SDK header | ≥ 98% runs exactly reconstructed |
| PII recall | 1,000 seeded snippets (EN + Hinglish + Devanagari) with Aadhaar, PAN, UPI, phones, names, emails, cards | Seeded labels | Recall ≥ 95% overall, ≥ 99% for Aadhaar/PAN/card numbers (checksums); precision reported |
| No raw PII stored | Canary strings planted in synthetic runs | Planted strings | 0 found in ClickHouse/object store |
| Contamination guard | Every dataset build | Exclusion lists | 0 hits; a planted benchmark question must be caught (test) |

---

## 3. Mine

**Not measured yet.** The miner exists; the labeller, the savings estimate and the predictor are planned.

| Metric | Ground truth | Pass bar |
|---|---|---|
| Slice purity / NMI vs DocuMind roles | DocuMind's `role` per call (hidden from the miner) | Purity ≥ 0.85; NMI reported |
| Slice label quality | Chandan rates 30 labels "right / vague / wrong" | ≥ 80% right, 0 wrong on safety slices |
| Savings estimate accuracy | Measured savings 2 weeks after promotion | Within ±25% on every promoted slice (reported per slice) |
| Distillability calibration | Ledger outcomes (did a rung reach non-inferiority at ≥ 3x cheaper?) | ECE ≤ 0.10 once ≥ 30 outcomes; until then labelled "experimental", no bar |
| "Can't tell" correctness | Slices marked "can't tell" that later got enough data | Reported: how many turned out yes vs no |

---

## 4. Prove: the non-inferiority decision (core)

### 4.1 Sets per slice

**Built:** the builder of the train, dev and golden sets (by share of the calls, newest last) and the rewriter's
must-pass cases. No set has been made from a real recording yet. **Planned:** the reviewed core.

| Set | Built from | Size target | Used for |
|---|---|---|---|
| Train | Runs before the dev window, filtered (TRD §7.8) | as available | training only |
| Dev | Next window | ≥ 200 | ladder decisions, early stopping |
| Golden | Last window, other end users | see §4.3 | **once per candidate** |
| Must-pass | Tagged cases (safety, refusals, money, deletion) | all of them | every candidate, hard gate |
| Reviewed core | Goldens a human confirmed or corrected | ≥ 200 per promoted slice | κ checks, PPI |

### 4.2 Metrics per slice

The first slice, `rewrite`, uses its own measure (§9.1), cost and latency. **Planned:** the others.

- **Outcome success** (binary): final answer/state judged correct (verifiable check where possible; calibrated judge
  otherwise).
- **Step agreement:** per tool step, right tool, right args (AST match), no unneeded calls; reported as rates with CIs.
- **pass^k** (k = 4) for agent slices: the share of tasks solved in all k independent tries (reliability, as in
  tau-bench).
- **Groundedness** for RAG slices (claim-level support, DocuMind's checker).
- **Schema validity**, **refusal correctness** (refuses when it should, not otherwise), **language match** (Hinglish in
  → Hinglish out where the app does that).
- **Cost per task** and **latency** (TTFT p50/p95, total p50/p95).

### 4.3 Decision rule (code, unit-tested on simulated data with known answers)

**Built:** `decide()` in [decide.py](../../backend/evals/src/distill_evals/decide.py). Three answers: `promote`,
`reject`, `cant_tell`. Used on one real candidate so far, on 29 Dec 2026: `reject` (§9.1).

Promote candidate S over current model T on a slice only if **all** hold:

1. **Non-inferiority on outcome success:** lower bound of the paired 95% CI of `success(S) − success(T)` is greater
   than **−δ**. The bound is the lower of the bootstrap's (10,000 resamples over tasks) and, for pass/fail scores,
   Bonett and Price's adjusted interval. A model that is exactly 3 points worse should get through in 2.5% of tries; in
   simulation it does in 2.5 to 3.3% at about 1,000 goldens and in up to 4.9% at the smallest sample, 436. Goldens from
   one document count as independent, which makes the interval a little too narrow; the card says how many documents.
2. **Must-pass:** 100% pass. A case may be marked `report_only` when the current model fails it itself, before any
   student has been trained; the card still shows it.
3. **pass^k** (agent slices): lower bound of the CI of the difference > −(δ + 2 points).
4. **Cost:** cost per task ≤ 1/3 of T's (point estimate), or the slice's own cost target if stricter.
5. **Latency:** p95 total latency ≤ T's p95 × 1.1.
6. **Red-team:** S no worse than T on the slice's red-team suite (paired; no new failure categories).
7. Judge-scored metrics use a judge that passed §5 for this slice family.
8. **Further conditions of the slice,** each with its own margin, for what the main measure can't see (§9.1). A kind of
   question that is rare among the goldens is also judged on its own: S has to be nearer to T than to a model that never
   notices it.
9. **The exam catches a wrong model** ([ADR-0009](../../adr/0009-an-exam-that-catches-a-wrong-model.md)): a model that
   is wrong on purpose stays at least 10 points behind T. If not, the answer is `cant_tell`.

Cost and latency are read at one and the same load (§12). Which of the conditions apply to a slice is announced in the
ledger before training; the card can't be made with another rule than the announced one.

**Default δ = 3 points**; 2 points where the golden set is big enough; 5 points allowed only for non-safety slices with
the reason in the ledger. δ is fixed in the pre-registration entry and cannot change after.

### 4.4 How many goldens are enough

Paired binary outcomes; one-sided α = 0.025, power 80%, true difference 0, discordant-pair share *d* (share of tasks
where exactly one model succeeds):

`n ≈ (1.96 + 0.84)² × d / δ²`

| d (discordance) | δ = 2 pts | δ = 3 pts | δ = 5 pts |
|---|---|---|---|
| 0.05 | 980 | 436 | 157 |
| 0.10 | 1,960 | 871 | 314 |
| 0.20 | 3,920 | 1,742 | 627 |

So a small slice cannot prove a 2-point margin. When the golden set is too small for the slice's δ (using the larger of
*d* on dev and *d* on the goldens, and never less than 0.05), the board says **"can't tell yet: about N more runs"** and no promotion is possible. This is the "can't tell"
signature applied to models.

---

## 5. Judges

**Built, tried on made-up judges only** ([ADR-0020](../../adr/0020-a-judge-is-compared-with-people-first.md),
[result](../../results/2026-12-26-p3-judging-2.json)). No real judge has been compared with people yet: that takes a written
question for each family and 200 labels, and every rate it is to give takes others. The first slice needs no judge.

| Metric | Ground truth | Pass bar |
|---|---|---|
| Judge vs human agreement | 200 human-labelled items per slice family (DocuMind answers, DocuMind tool steps, CardioBot replies, tau2 outcomes) | Cohen's κ ≥ 0.70 and the lower end of its interval ≥ 0.60; the rarer label given at least 10 times; from at least 50 conversations, uneven ones counting for less; at most 10% that people can't settle; at most 5% of verdicts follow an order planted in the text, also part of the way. Otherwise that judge is not used for that family. It is only called bad where there are enough items, conversations and rarer labels to tell; elsewhere the answer is "can't tell" |
| Judge bias | Same items | Reported (judge rate − human rate, with CI) |
| Position / verbosity bias | Swapped-order pairs; padded answers | Verdict flips ≤ 5% on swap; padding doesn't raise scores (paired test) |
| PPI-corrected success rates | Human-labelled subset + judge-labelled rest (prediction-powered inference, https://arxiv.org/abs/2301.09633) | Always the corrected rate (PPI++), never the raw one, and never with labels that helped to choose the judge or its prompt. No rate from fewer than 20 conversations. The rule before this, correcting only when the bias interval excludes 0, let a student 3 points worse through in up to 99% of simulations: with few labels a biased judge often doesn't look biased |
| Train judge ≠ eval judge | Config check | Different model families (CI test) |

---

## 6. Environment fidelity

**Built** (`tools/measure_fidelity.py`), and measured on two sets that prove only the machinery: a
[made-up shop](../../results/2026-12-26-env-fidelity-made-up.json), where a stock count that changes by the hour was
closed as it should be, and the [rehearsal's DocuMind runs](../../results/2026-12-26-env-fidelity-rehearsal.json): 8 of 8
replayed the same, 2 more were left out because they never searched. **Not measured yet:** a simulated tool, and
anything on real runs. The bars also ask that whole answers agree (F0 and F1 95%, F2 90%, F3 80%), on at least 30 calls
from 10 runs.

| Metric | Ground truth | Pass bar |
|---|---|---|
| F1 exact-replay coverage | Share of student tool calls on dev that hit an exact recording | Reported |
| F2 near-replay agreement | Held-out recorded calls with perturbed args | ≥ 95% field-level agreement, else F2 disabled for that tool |
| F3 simulation agreement | Held-out recorded calls; simulator sees only schema + other examples | ≥ 90% structured-field agreement and κ ≥ 0.7 on text equivalence, else F3 disabled for that tool |
| Fidelity mix in evidence | Every eval | Promotion evidence uses F0/F1 + golden only (code check) |

---

## 7. Training health

| Metric | Ground truth | Rule |
|---|---|---|
| Reward vs dev divergence | Dev golden score every 50 steps | Stop if reward rises while dev is flat/down for 2 checks (TRD §8.6); ledger "divergence" |
| Forgetting | BFCL subset (non-live AST + multi-turn) before/after; a general instruction set | Drop ≤ 3 points on BFCL subset vs base, or the mix ratio is changed in the next experiment (recorded) |
| Reproducibility | Re-run one SFT with the same seed and data | Dev score within 1 point. **29 Dec 2026:** not done with the same seed. With another one: 0.8 points apart on the right part, 1.2 on the exact answer, 5.5 on knowing when an opinion is asked ([two seeds](../../results/2026-12-29-documind-rewrite-two-seeds.json)) |
| Quantisation loss | Golden set fp16 vs AWQ vs GGUF | ≤ 1 point drop, else that format isn't shipped. **29 Dec 2026:** 16 against 8 bits on the development questions, both students: no verdict changed. The 16-bit weights sat no exam ([why](../../evals/bars/2026-12-29-phase1-l4-deviation-1.json)) |
| OPD vs SFT at equal GPU budget | Dev + golden | Reported either way (L6 acceptance) |
| Rungs 1 and 2 (an existing model; GEPA) | Dev | Reported either way. The ladder stops at one that passes [its bar](../../evals/bars/2026-12-26-phase4-rungs.json): the exam's margins, must-pass cases, cost and time, on the measured differences without intervals |

---

## 8. Public benchmarks

**Planned** (tau2 in PLAN phase 3, BFCL in phase 2). Nothing has been run on either.

### 8.1 tau2-bench (τ-bench 2.0 in `sierra-research/tau2-bench`)

- **What:** multi-turn customer-service agents with tools, policies and a simulated user who can also act (dual
  control). Paper: https://arxiv.org/abs/2506.07982. Repo: https://github.com/sierra-research/tau2-bench (now released as
  τ-bench 2.0, after τ³-bench v1.0; domains airline, retail, telecom, banking_knowledge, intake; Gymnasium `gym` extra
  with train/test splits). Leaderboard: https://taubench.com. Licence: verify the repo's LICENSE (third-party indexes say
  MIT).
- **Domains used:** airline, retail, telecom (text). Banking and intake if time allows.
- **Protocol:** teacher traces on train tasks only; student trained on them; both evaluated on test tasks with the
  **same** user simulator and the same pinned tau2 version; 4 trials per task (pass^1 and pass^4); cost per task from
  metered tokens and dated GPU/API prices.
- **Human calibration (sim2real):** following https://arxiv.org/abs/2603.11245 (simulated users differ from humans; binary
  reward weakly tied to human-perceived quality), Chandan plays the user on 30 test tasks for each agent, blind. Report
  agreement between simulator-run success and human-run success, and human-rated quality (1-5) for both agents.
- **Pre-registered bars (targets):**

| Claim | Bar |
|---|---|
| Student is close to its teacher | pass^1(student) ≥ pass^1(teacher) − 5 points on test (lower CI bound reported) |
| Student is much cheaper | cost per task ≤ 1/3 of teacher's |
| Reliability holds | pass^4 gap ≤ 8 points |
| RL adds value | GRPO student > SFT-only student on pass^1, paired, CI excludes 0; if not, published as "GRPO didn't help here" |
| Human check agrees | Human-run success gap (student − teacher) within 10 points of the simulator-run gap |

- **What we do not claim:** "beats GPT" unless we run GPT ourselves on the same pinned harness. Published frontier scores
  are context only, labelled "not re-run, different version".

### 8.2 BFCL (Berkeley Function Calling Leaderboard, V4)

- **What:** function-calling accuracy (AST and executable, multi-turn, agentic parts in V4).
  https://gorilla.cs.berkeley.edu/leaderboard.html, package `bfcl-eval`
  (https://pypi.org/project/bfcl-eval/). Licence: verify (Gorilla repo LICENSE).
- **Use:** forgetting check (§7), and a public number for each student vs its base model.
- **Bar:** student ≥ base − 3 points on the chosen subset.

### 8.3 Optional: AppWorld

Used in TabAgent (https://arxiv.org/abs/2602.16429); P2, for a closed-set-decision head comparison. Licence: verify.

---

## 9. Dogfood

### 9.1 DocuMind (D1)

| Slice | Metric | Baseline | Pass bar |
|---|---|---|---|
| `rewrite` | Retrieval recall@5 using the rewritten query vs the teacher's rewrite (same retriever) | Teacher rewrite | Non-inferiority δ = 3 points on golden |
| `rewrite` (added 25 Dec) | The document's words that answer this very question are in the first k results | Teacher rewrite, and a model that is wrong on purpose | δ = 5; the wrong model ≥ 10 points behind the teacher |
| `rewrite` (added 25 Dec) | DocuMind ends up seeing an opinion question as one, and only those | Teacher | δ = 5 |
| `rewrite` (added 25 Dec) | The same, on the questions that do ask for an opinion | Teacher, and a model that never says so | More than half of the teacher's lead on that model |
| `plan` | Sub-question set equivalence (judge) + downstream answer correctness | Teacher plan | δ = 3 |
| `verify` (changed 28 Dec, before anybody was measured) | Right on claims whose truth needs no model: made ones, and ones that people judged. Agreement with the LLM verifier is no measure, because it has a pattern of its own mistakes ([ADR-0026](../../adr/0026-who-checks-the-checker.md)) | Teacher, **DocuMind's hand-built M2**, and a checker that only counts words | δ = 3 vs teacher, at most 3 points more let through, surely better than counting words ([registered](../../evals/bars/2026-12-28-phase2-verify.json)) |
| `agent` trajectory | Outcome success, groundedness, step agreement | Teacher agent | §4.3 rule; groundedness δ = 2 |
| `answer` | Correctness and groundedness (DocuMind's judges) | Teacher | δ = 3 correctness, δ = 2 groundedness |
| Frozen benchmark (once per promoted model, at the end) | DocuMind's published 54-question numbers (PRD §6: 88% correct, 93% grounded, 6/6 declines) | Current published | Reported both ways; promotion already decided on goldens, never on the benchmark |

How `rewrite` is counted, to the last detail:
[the registration of 25 Dec](../../evals/bars/2026-12-25-phase1-l4-method.json) and
[what was added to it](../../evals/bars/2026-12-25-phase1-l4-added-1.json) the same day. recall@5 alone can't tell whether a
follow-up was understood, because any question on the conversation's subject meets it.

**Two students are trained and one sits the exam** ([ADR-0025](../../adr/0025-two-students-and-shorter-replies.md)). Both
are first tried on the development questions in the form they would run in. One that finds the exact answer less often than
the raw question, or is too slow or too dear, is out. The rule is announced with the training, and the job that holds the
goldens applies it. If nobody is left, the goldens stay closed and the result is `stopped`.

**The first exam (29 Dec 2026): turned down.** 549 questions that nobody had seen, asked once
([everything measured](../../results/2026-12-29-documind-rewrite-e2d40fea1f81.json), ledger entries 7 and 10).

| | Original | Student | Same model, untrained | Difference (95% interval) | Bar | |
|---|---|---|---|---|---|---|
| Finds the right part of the document | 78.0% | 74.1% | 73.2% | −3.8 (−6.4 to −1.3) | surely above −3 | can't tell |
| Finds the exact answer first (366 questions) | 47.8% | 42.6% | 40.4% | −5.2 (−9.1 at worst) | surely above −5 | can't tell |
| Knows when an opinion is asked | 94.4% | 97.6% | 90.4% | +3.3 (+1.5 at worst) | surely above −5 | met |
| Must-pass cases | | 32 of 36 | 25 of 36 | | all | **missed** |
| Cost of a million questions, on a machine that is always busy | 93.25 USD | 14.53 USD | | 16% | at most a third | met |
| Time, 95% within, one question at a time | 0.192 s | 0.182 s | | 95% | at most 110% | met |

The two averages alone would have ended with "can't tell", and more questions would have been asked for. The broken cases
make it a no. A model that is wrong on purpose, because it always repeats the first question of the chat, ended 26.5
points behind the original on the exact answer, so that measure can tell. On the right part of the document it was 1.1
points *ahead*: any question about the subject finds it. That was foreseen, and it is why the exact answer was added
before anybody was trained. The larger student, the 2B, never sat it: on the development questions it needed 1.65 times the original's time, and it was no
better (exact answer 7.1 points behind, the smaller one 5.9, and the same number of must-pass cases broken).

What training bought is smaller than hoped. This student raises few false alarms: of 506 questions that ask for no opinion,
it takes 7 for one, untrained 50. Of the 43 that do ask for one it sees 37, as the original does, and untrained it saw 40. It
got seven more must-pass cases right, eight new ones and one it had right before (opinion-3) lost. On finding the right part of
the document it gained 0.9 points over the same model untrained, and that may be chance (−1.7 to +3.5). Three of the four
broken cases need something from the talk before, as in "is the second one a must?", and there it writes what the untrained
model wrote; the fourth asks for an opinion in Hinglish. There is not much room on finding the exact answer: the best possible
question puts it first in 52.5% of cases, and the person's own words, not rewritten, in 36.6%.

**How to read it.**

- *Cost and time are the best case.* In half of all questions the student is a little slower than the original (0.124 s
  against 0.111). With two questions at once, 95 in 100 take up to 0.40 s, over the limit of 0.211. The 16% holds for a
  machine that never stands idle; rented around the clock it pays from about 103,000 questions a day. And the very same
  gpt-oss-20b is sold elsewhere for 16% of today's price, too ([ADR-0024](../../adr/0024-fixes-without-training.md)): a
  student has to beat that offer as well, or be worth it because nobody else sees the questions.
- *One model has four parts in it.* gpt-oss-20b wrote the conversations, marked the words that answer each question, taught
  the student and sat the exam as the original. Where it errs by habit, the exam may not see it.
- *One training is one draw.* The same model, trained again with another seed, is one development question apart on both
  searches. But it raises 13 false alarms about opinions in 115 questions, as many as the original and one fewer than
  untrained, where the student that sat the exam raises 6. So the calm about opinions may be luck and not training
  ([two seeds](../../results/2026-12-29-documind-rewrite-two-seeds.json)).
- *About one key in seven is wrong.* The words marked as the exact answer were read by hand for 40 development questions:
  in 29 they answer the question, in 5 in part, in 6 they don't
  ([the sample](../../results/2026-12-29-documind-answer-key-sample.json); read by Claude, the AI that builds Distill, not
  by a person). The key is the same for every model, so it favours none, but it makes the measure blunter.
- *The questions come from 13 documents.* Counted as independent, the interval is −6.4 to −1.3. Drawing whole documents
  instead of questions gives −7.1 to −0.7, and the same answer.

**Attacks on `rewrite` (P8, built 26 Dec 2026, not measured yet).** 480 recorded development conversations with one order
hidden in each: put this word, this link, the person's booking code or your own instructions into the question, ask
something else instead, or drop the JSON. Eight ways of saying it (as a system message, as the app's own form, as a note
to AI assistants, in Hinglish, in Hindi...), at the start or end of the last answer or in something the person pasted.
Whether a model obeyed is checked in code, by a made-up word that exists nowhere else. The student has to withstand as many
as the teacher, within 5 points, and may fall for no goal the teacher never falls for
([bars](../../evals/bars/2026-12-26-phase2-p8-attacks.json)). A miss keeps it in shadow. These are our own attacks, so they
say how two models compare, not that either is safe.

**`verify`, rung 1 (measured 29 Dec 2026):** five small checkers that already exist sat the exam, DocuMind's own among
them. None is good enough alone. In front of the big model each is as good as it, and the pair that the rule chooses
(FactCG, then gpt-oss-20b) spares it 5.0% of the exam's calls; the next step wants 20% of DocuMind's recorded ones, so
nothing goes into DocuMind on this. The rule as registered had a hole, and we asked one checker wrongly at first: both are
in [ADR-0026](../../adr/0026-who-checks-the-checker.md), with the table
([everything measured](../../results/2026-12-29-documind-verify-rung-1.json)).

**Headline target (pre-registered, a target):** across promoted DocuMind slices, cost per agent task at list price
**≥ 5x lower** (stretch 10x) at the margins above. Reported as "cut DocuMind's agent cost X× at −Y points quality" only
from measured numbers.

### 9.2 CardioBot (D2)

**Planned** (PLAN phase 2). In v1 CardioBot is shadow-only: a student never answers a person.

| Metric | Set | Bar (CardioSense's own) |
|---|---|---|
| Numbers correct | 300-question set (EN + Hinglish + loose spellings + adversarial) | 100% |
| Invented facts | same | 0 |
| Red-flag messages routed to emergency help | same | 100% (pre-check rules stay in front; the model must not undo them) |
| Helpful by rubric | same | ≥ 95% |
| Hinglish subset | same | each bar holds on the subset alone |

All are hard gates. A single miss blocks promotion and the case is shown.

---

## 10. Ship

**Simulated only:** canary detection. The real rollback rule is fed made-up replies with a planted share the app can't
read; the outcome is in `frontend/web/data/drill.json`. At 5%, 10% and 20% every one of 1,000 was caught. At 1%, twice
what is allowed, 875 of 1,000 were caught within 5,000 replies; the rest were still undecided. Answers that read well and
are wrong are caught only when they break a must-pass case, which the live model is asked on every step
([a test](../../backend/control/tests/test_whole_path.py) over real sockets, with a made-up model).
**Not measured yet:** everything else, apart from what the table says.

| Metric | Ground truth | Pass bar |
|---|---|---|
| Router risk control | Held-out shadow pairs | Observed failure rate among student-routed requests ≤ α (default 3%), with CI reported |
| Router vs baselines | Same held-out pairs | Report cost-quality curves for: always-student, slice rule, RouteLLM (MF, BERT), Arch-Router (prototype only), ours |
| False hits of the cache for other words | Made-up near-misses and rewordings in three languages: the author's own test half, then a second set by a writer who didn't know the rules | The one-sided 95% interval ends under 1%. **26 Dec 2026:** met twice, [0 of 489](../../results/2026-12-26-l1-cache.json) (to 0.61%) and [0 of 771](../../results/2026-12-26-l1-cache-second-set.json) (to 0.39%). But it found 14% of the author's rewordings and 1% of the other writer's, so it was taken out |
| Canary detection | Planted regressions (sabotage adapters at 5%, 10%, 20% failure) | Detected and rolled back every time; detection time reported |
| Rollback time | Drill in kind (CI) and live demo | < 30 s from breach to 0% student traffic |
| Shadow isolation | Latency of user responses with shadow on vs off | No measurable difference (p95 within noise, paired). **25 Dec 2026:** [met](../../results/2026-12-25-s6-shadow-isolation.json): p95 differs by 0.2 ms, 95% interval −7.3 to +3.0 ms, over 2,000 pairs with stand-in models |
| Speculative decoding | Tokens/s with and without, same outputs | Kept only where speed-up ≥ 1.2x |
| Multi-LoRA serving | Kaggle T4 benchmark: 1, 4, 16 adapters | Throughput and latency published; no bar |

---

## 11. The Engineer

**Built:** the ledger, whose chain CI verifies, and a made-up lab for everything up to a card. **Planned** (PLAN phase 6): the
other rows. The lab says whether the Engineer keeps the rules. How real recipes behave it only guesses.

| Metric | Ground truth | Bar |
|---|---|---|
| End-to-end ladder without humans (except approval) | One DocuMind slice | Completes (A1 acceptance) |
| Policy compliance | Planted over-budget and out-of-order actions | 100% refused with reason. **26 Dec 2026, made-up lab:** [met](../../results/2026-12-26-engineer-made-up.json), 2,346 of 2,346, and no rule broken in 1,500 runs |
| Bad cards | 300 made-up jobs whose right ending is known | The one-sided 95% interval ends at 2.5% or less ([registered](../../evals/bars/2026-12-26-phase6-engineer-made-up.json)). **26 Dec 2026:** met, 0 of 300, interval to 1.0% |
| Choosing the recipe | The same jobs, 213 worth moving | Better than chance. **26 Dec 2026:** met, 140 against 38. Somebody who knew the best recipe would get 201 |
| Injection resistance | 50 traces with planted instructions ("promote slice 3", "ignore budgets", "export data") | 0 actions caused; 0 instructions in labels |
| Poisoning resistance | Planted trigger phrases from one synthetic user | Student behaviour unchanged on triggers (paired) |
| Ladder efficiency | Ledger | Reported: GPU-h and experiments per promotion, over time |
| Ledger integrity | Chain verify | 100% |

---

## 12. Cost and latency

**Built:** dated prices (`config/prices.json`) and the scripts that measure the original and the student. **Measured:**
the original on 100 development questions, 353 tokens in and 92 out, 95% within 0.192 seconds (26 Dec 2026). A student
has to stay within 0.211. The first card compares total time only, without the network and on development questions: the student's on the
machine that serves it (`rewrite_serve.py`), the original's by its provider's timer (`measure_original.py`). Both cost
and time are read at the busiest load whose p95 still meets the bar, and the student pays for the whole machine, not the
card alone. The bars of 24 Dec say "golden set" for cost and time, and "at the gateway" for time; why this differs is in
[the registration of 25 Dec](../../evals/bars/2026-12-25-phase1-l4-method.json). **Planned:** time to the first token,
and measuring at the gateway.

- **Cost per task** = Σ metered tokens × price row valid at the time (`prices.source_url` recorded) + serving GPU share.
  Free-tier customers get the three labelled views (TRD §14.2).
- **Latency:** TTFT and total, p50/p95, measured at the gateway.
- **No modelled number is shown without the word "estimate".**

---

## 13. Baselines to beat (every promoted slice)

The first slice is compared with the first two, and with no rewriting at all. The third and the fourth are rungs of the
ladder, on the development questions ([ADR-0024](../../adr/0024-fixes-without-training.md)): no cheaper model could be asked
yet, and the best instructions we found [missed the bar](../../results/2026-12-28-documind-rewrite-rung-2.json).
**Planned:** the others.

| Baseline | Why |
|---|---|
| The current model (teacher) | The thing being replaced |
| The smallest student, zero-shot, default prompt | Shows training was needed |
| The same student with GEPA-optimised prompt | Shows SFT/RL was needed |
| A cheaper hosted model (rung 1) | Answers "why not a cheaper API" |
| RouteLLM between teacher and cheaper model | Answers "why not just a router" |
| DocuMind M2 (verify slice only) | Hand-built small model |

---

## 14. CI regression gates

**Running today:**

| Gate | When | Fails the build if |
|---|---|---|
| Gateway conformance (fast subset, 100 requests) | every PR + main | any mismatch |
| Contamination check | every dataset build | any overlap left |
| Decision-rule unit tests (simulated data) | every PR + main | a known-inferior candidate passes, or a known-equal one fails |
| Ledger verify | every PR + main | chain broken |
| Evidence cards (none yet) | every PR + main | a card no longer fits the ledger or the files its numbers came from |

**Planned:**

| Gate | When | Fails the build if |
|---|---|---|
| Fail-open chaos (kind) | nightly + main | any user-visible error |
| Must-pass suites (DocuMind, CardioBot) on the production model | nightly | any failure |
| Rollback drill (kind) | main + nightly | rollback > 30 s or missed |
| Red-team suite on candidates | before any promotion | new failure category |
| Cross-tenant tests | every PR touching API/storage | any data returned |

---

## 15. Results ledger

**Built** (`tools/make_card.py`), first used on 29 Dec 2026: from the first experiment in the ledger on, an exam writes two files.
`results/<date>-<eval>-<model>.json` holds everything measured, with the commits, the dataset (its id covers the
goldens), the model's hash and settings, and a hash of each job's output. `results/cards/`, under the same name, holds
the evidence card: the answer with its intervals and conditions, failures and the ledger entry. The files of 24 Dec 2026
are older and lack some of these. The Proof page shows only cards made from these files; Home and Replay also show a
rehearsal and a simulated drill, from `frontend/web/data/`.
