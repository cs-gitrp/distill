# Distill: Product Requirements

**Status:** phase 1 (the first slice) is being built; no small model has been trained on recorded work or promoted yet ·
25 Dec 2026 · **Owner:** Chandan · **Companion docs:** [TRD](TRD.md) (how) · [PLAN](PLAN.md) (when) · [EVALS](EVALS.md)
(how we know) · [DATA](DATA.md) (what we use) · [DEFENSE](DEFENSE.md) (interviews) · [DESIGN](DESIGN.md) (how it looks)
· [ADR](../../adr/) (decisions)

**How to read it:** this document describes the finished product. What exists today is in the **Built** lines of
sections 5 and 6; whatever they don't name is planned.

Items marked **(added in planning)** were not in the original discussion; everything else was.

## 1. Vision

Companies now run AI agents in production on frontier models (GPT, Claude, Gemini). Most of those calls are the same
few jobs done again and again: rewrite a query, pick a tool, fill a form, check a claim. A frontier model is overkill
for most of them, and it is billed like it isn't.

**Distill is to be an agent that makes other AI agents up to 10x cheaper.** 10x is the stretch goal and 5x the target;
the bar a small model has to clear on one job, fixed before any result, is at most a third of the original's cost
(section 7). It watches an agent in production, finds the jobs a small model could take over, trains that small model,
proves it is as good on the company's own work, and swaps it in safely, step by step, with an automatic way back. Humans
approve every promotion.

Distill is itself an autonomous agent: an **AI post-training engineer**. It plans experiments, decides data mixes,
runs training, reads evals, and rolls back when quality drops. It tries the cheapest fix first and only trains when a
cheaper fix is not enough.

> **Watch it work. Train the small one. Prove it. Swap it in. Keep watching.**

Three things set it apart, and every feature protects them:

1. **Proof before promotion.** No small model takes traffic until it beats a pass bar that was written down before the
   result existed, on the company's own held-out work, with a confidence interval. "Can't tell yet" is a valid answer,
   and it blocks promotion.
2. **Agents, not single calls.** It distils whole multi-step runs with tools (plan, call tools, read results, answer),
   not only one prompt and one reply. It trains inside environments rebuilt from real runs.
3. **Safe by construction.** Shadow first, then a small canary, then more; automatic rollback on any quality or
   latency regression; the gateway falls back to the original model if anything in Distill fails.

## 2. The problem, with evidence

- **Cost and routing are now a named job.** Razorpay's Lead AI Engineer role "handles intelligent model routing, cost
  optimization, and quality observability across all of Razorpay's agentic products", with "routing rules based on
  input/output token pricing" and "per-team spend attribution"
  (https://portfoliojobs.tcv.com/companies/razorpay/jobs/73615773-lead-ai-engineer, read 24 Dec 2026).
- **Small models can do narrow agent jobs.** Agent distillation transfers whole task-solving behaviour (retrieval and
  code tools) into 0.5B-3B models that compete with larger CoT-distilled models (Kang et al., NeurIPS 2025 spotlight,
  https://arxiv.org/abs/2505.17612). TabAgent replaces closed-set agent decisions with small classifiers trained on
  traces, keeping task success on AppWorld while cutting latency about 95% and cost 85-91%
  (https://arxiv.org/abs/2602.16429). A fine-tuned 350M model reached 77.55% on ToolBench against much larger
  baselines (https://arxiv.org/abs/2512.15943).
  - **Correction to our earlier note:** we had "a 4B agent at 79.6 on tau2" against arXiv 2512.15943. That paper is the
    350M ToolBench result above; it does not report tau2 numbers. **Verify** where the 79.6 figure came from before
    using it anywhere.
- **On-policy distillation is cheap and strong.** The student samples, the teacher grades every token (reverse KL),
  which gives dense feedback at a fraction of RL's cost (https://thinkingmachines.ai/blog/on-policy-distillation/).
- **Often you don't need to train at all.** Reflective prompt evolution (GEPA) beat GRPO by 6% on average, up to 20%,
  with up to 35x fewer rollouts (https://arxiv.org/abs/2507.19457; ICLR 2026 oral). So the right product tries prompt
  fixes before training.
- **Measuring agents honestly is hard.** tau2-bench tests agents in a dual-control setting where a simulated user also
  acts (https://arxiv.org/abs/2506.07982). But LLM-simulated users differ from real ones: the best simulator scored 76.0
  on the User-Sim Index against 92.9 for humans, and tau-bench's binary reward is "largely orthogonal" to
  human-perceived quality (https://arxiv.org/abs/2603.11245). Any claim needs a human-calibrated check.
- **The market is real and consolidating.** CoreWeave bought OpenPipe (agent RL, Sept 2025,
  https://techcrunch.com/2025/09/03/coreweave-acquires-agent-training-startup-openpipe/). Rubrik bought Predibase
  (fine-tuning and serving, June 2025, https://techcrunch.com/2025/06/25/rubrik-acquires-predibase-to-accelerate-adoption-of-ai-agents/).
  CoreWeave now has a private-preview Model Distillation product: proxy, collect, SFT, compare, gradual rollout
  (https://docs.coreweave.com/model-distillation/overview). AWS publishes guidance for distilling agents on SageMaker
  (https://aws.amazon.com/blogs/machine-learning/build-efficient-agents-with-knowledge-distillation-on-amazon-sagemaker-ai/).
- **The gap.** A search on 24 Dec 2026 found no open pipeline that captures production agent traces, rebuilds RL
  environments from them, trains with SFT + GRPO + on-policy distillation, proves non-inferiority with intervals, and
  shows the result on a public agent benchmark like tau2. The closest open piece is OpenPipe's ART (GRPO for agents,
  Apache-2.0, https://github.com/OpenPipe/ART), which is a training library, not the full loop.

## 3. Users

| Persona | Who | What they need most |
|---|---|---|
| **Priya, the AI platform lead** | Owns the LLM bill at a 40-person AI startup; three agents in production | One number she trusts ("we saved ₹X this month at no quality loss"), with proof she can show her CTO; nothing breaks |
| **Arjun, the agent engineer** | Builds the support agent; on call for it | One-line integration, a trace explorer that shows why a run failed, a replay he can compare, and a big red rollback button |
| **Neha, the ML engineer** | The only ML person; no time to run fine-tuning by hand | Experiments run for her with sensible defaults; a ledger of what was tried and why; reproducible datasets and models |
| **Vikram, the CTO / buyer** | Signs the contract | Cost per task trend, savings share pricing that only charges on real savings, tenant isolation and DPDP answers |
| **Chandan, dogfooding** | Runs DocuMind and CardioSense on free tiers | Free-tier quota relief, faster answers, and an honest case study |
| **Another agent** (A2A / MCP) | A coding agent or an ops agent | "Make this agent cheaper" as a delegable task; status and evidence as structured data |

## 4. Product principles

1. **Cheapest fix first.** Cache, then a cheaper existing model, then a better prompt, then SFT, then RL, then on-policy
   distillation. Each rung must fail its bar before the next is tried.
2. **Measured, not claimed.** Every savings number comes from metered tokens times a dated price table. Every quality
   number comes from a held-out set with an interval. Targets are labelled as targets.
3. **Pre-register, never move a bar.** The pass bar for an experiment is written in the ledger before training starts.
   A miss is a finding, not a reason to rerun.
4. **Humans own the promotion.** The agent may propose, prepare and run; only a named human approves traffic.
5. **Fail open to the original.** If Distill is slow, down or unsure, the customer's request goes to the model it
   would have used anyway.
6. **The customer's data trains only the customer's models.** No pooling across tenants, ever.
7. **Show the machinery.** Every decision (why this slice, why this rung, why this rollback) is one click away, in plain
   words.

## 5. Features

Priority: **P0** must ship in v1 · **P1** should ship · **P2** if time allows. IDs are used in the TRD, PLAN and EVALS.

### 5.1 Capture: record every agent run

**Built:** C1 (the first 100 of the 500 test requests come back identical), C4 (what it doesn't find yet: TRD §7.4), C8,
and C7 but for deletion by run and by date: a deletion reaches the models as well, tried with made-up records only (TRD §7.14). C9 recorded DocuMind's agent on 26 Dec. **Built, not scored yet:** C3.
C6 is there on Distill's side; no app sends outcomes yet. C2 in Python, without spans; C5 for JSON lines, OpenTelemetry
(JSON) and Langfuse exports, without scores; both tried on made-up data only. **Planned:** the rest of C2 and C5, and deletion by run and by date.

| ID | Feature | Pri | What the user gets | Acceptance |
|---|---|---|---|---|
| C1 | **OpenAI-compatible gateway** | P0 | Change one base URL; every call is recorded and proxied to the original provider with the customer's own key (BYOK). Streaming, tools, JSON mode all pass through. | Byte-identical responses in pass-through mode on a 500-request conformance suite; overhead p99 < 15 ms excluding upstream (production target; prototype measured and reported); fails open to the upstream if Distill's own store is down. |
| C2 | **SDKs (Python, TypeScript) with OTel GenAI** | P0 (Py) / P1 (TS) | `distill.run("support")` groups calls, tool calls and tool results into one run; spans follow OTel GenAI semantic conventions so existing tracing keeps working. | Spans validate against the GenAI semconv attribute list (`gen_ai.operation.name`, `gen_ai.usage.*`, `invoke_agent`, `execute_tool`); works alongside Langfuse. |
| C3 | **Run stitching** (added in planning) | P0 | Calls that belong to one agent run are joined even without the SDK, from a run header or by matching message-history prefixes. | ≥ 98% of runs stitched correctly on a labelled set of DocuMind agent runs. |
| C4 | **PII scrubbing** | P0 | Names, phones, emails, Aadhaar, PAN, UPI IDs, card numbers are replaced before storage: realistic surrogates for training, tags for display. | Recall ≥ 95% on a seeded PII set (EN, Hinglish, Devanagari); no raw PII in the store in a canary-string test. |
| C5 | **Importers** | P1 | Bring history from Langfuse, any OTLP source, or JSONL, so training can start on day one. | DocuMind's existing Langfuse history imports with runs and scores intact. |
| C6 | **Outcome signals** | P0 | `POST /v1/runs/{id}/outcome` (success, score, thumbs, business event) links real results to runs. | Outcomes join to runs; DocuMind's thumbs (its R1 feature) flow in. |
| C7 | **Retention and deletion** | P0 | Per-tenant retention, never more than 90 days for anything that holds traces of people, training sets included; delete by user, run or date range; models trained on deleted data are flagged and retrained. | Erasure completes in ≤ 7 days (target) including dataset rebuild; a lineage report shows which models were touched. |
| C8 | **Contamination guard** (added in planning) | P0 | Exclusion lists (hashes of benchmark questions, test documents) so test data never enters training. | Zero overlap between any training set and any registered eval set, checked at every build (today by words; the embedding check for paraphrases is planned). |
| C9 | **Traffic synthesiser** (added in planning) | P1 | For low-traffic apps (like DocuMind), drive the real agent with generated questions on non-test data; synthetic runs are labelled and kept apart in evals. | Every metric is reported separately for real and synthetic traffic. |

### 5.2 Mine: find what a small model can take over

**Built:** a first M1 without names for the slices (97.8% of DocuMind's calls in a slice of their own job, the bar is 85%).
**Built, not scored yet:** M4 without the review queue. M2 has its engine and no screen. M5 on made-up jobs: no real job
that touches health or money has gone through it. **Planned:** M3.

| ID | Feature | Pri | What the user gets | Acceptance |
|---|---|---|---|---|
| M1 | **Task slices** | P0 | Calls are grouped into task types, by the app's own repeated wording first and by embeddings for the rest, and named in plain words ("rewrite a follow-up question"). | Cluster purity ≥ 0.85 against DocuMind's known roles (rewrite, plan, verify, answer...). |
| M2 | **Opportunity board** | P0 | Each slice shows share of traffic, current cost per task, expected cost with a small model, and the chance it works. | Savings estimate within ±25% of the measured savings after promotion (checked on every promoted slice). |
| M3 | **Distillability predictor** | P1 | A learned score for "a small model can match this slice", with an interval; says **"can't tell yet: need about N more runs"** when unsure. | Calibrated (ECE ≤ 0.1) once ≥ 30 slice outcomes exist; before that it is labelled "experimental" and uses a documented heuristic. |
| M4 | **Golden set builder** | P0 | Held-out runs per slice, split by time (train on earlier weeks, test on later), plus a human review queue to confirm or fix goldens. | No run appears in both train and test; ≥ 200 reviewed goldens per promoted slice (or the slice's δ is widened, see EVALS). |
| M5 | **Safety tags** (added in planning) | P0 | Jobs that touch health, money, a loss (something deleted or cancelled for good) or access are tagged, by a list of words or by the app's owner. Such a job needs cases of its own, and one wrong answer in them blocks promotion. | Hard-gate slices never promote with a failed must-pass case (CI test with a planted failure). |

### 5.3 Train: the cheapest-first ladder

**Built:** L1, L8, L9 and L10, and L7 in part; L2 and L3 for one slice, with their results in the ledger: no cheaper model
may be asked yet, and better instructions alone missed the bar
([ADR-0024](../../adr/0024-fixes-without-training.md)). The training job of L4 is built and not yet run for real.
**Planned:** L5 and L6.

| ID | Feature | Pri | What the user gets | Acceptance |
|---|---|---|---|---|
| L1 | **Rung 0: cache** | P1 | Gives an earlier answer again when the same person sends the same request. Not when it is worded differently: what we tried was safe and found 1% of the rewordings, so it was left out (ADR-0012). | False-hit rate < 1% on a paraphrase / near-miss set, for anything that takes other wordings. |
| L2 | **Rung 1: cheaper existing model** (added in planning) | P0 | Before any training, look at cheaper hosted models: what each would cost on this slice, who would see the questions, what its terms say. Those that are left are tried. Often the answer to "why not just a cheaper API?" is "we looked there first". | Every ladder run records this rung's result. |
| L3 | **Rung 2: prompt optimisation (GEPA)** | P0 | Better instructions for a small model, no training. Only the app's own words change, and never by copying from somebody's conversation. | Runs within a token budget; result in the ledger either way. |
| L4 | **Rung 3: SFT (LoRA)** | P0 | Fine-tune a small model on good runs (filtered by outcome, deduped, capped per end user). | Reproducible from dataset hash + config; model card generated. |
| L5 | **Rung 4: GRPO in an environment** | P0 | RL inside an environment rebuilt from the slice's traces, with verifiable rewards. | Reward on a held-out env split rises and the golden set does not fall; reward-hacking checks pass (TRD §8.6). |
| L6 | **Rung 5: on-policy distillation** | P1 | The student samples; a teacher grades every token. Uses an open "tutor" model when the frontier teacher gives no token probabilities. | Beats or matches SFT at equal GPU budget on at least one slice, or the ledger records that it didn't. |
| L7 | **Environment builder** | P0 | Each slice becomes an RL environment: tools replayed from recordings, simulated, or run live where safe; each env states its fidelity. | Replay fidelity measured (TRD §8.4); every eval reports results by fidelity level. |
| L8 | **Reward library** | P0 | Tool-call correctness, final-state checks, schema validity, outcome signals, rubric rewards (Rubrics-as-Rewards) from a calibrated judge, cost/length penalty. | Each reward has unit tests with known-good and known-bad trajectories. |
| L9 | **Experiment ledger** | P0 | Every experiment is pre-registered (hypothesis, data hash, eval hash, pass bar) before it runs; results appended after; hash-chained. | Ledger verify command shows that no entry was edited on its own (a rewrite of everything after it shows in the public history); the evidence card shows pre-registration time before result time. |
| L10 | **Teacher licence gate** (added in planning) | P0 | Distill checks the teacher model's terms before training on its outputs; blocked teachers are listed with the reason. | No dataset is built from a teacher marked "outputs may not train models" without a tenant-signed override. |

### 5.4 Prove: show it is as good

**Built:** P4, tested on simulated models, and for the first slice the code of P1, P6 (total time, not TTFT) and P7. No
candidate has been measured yet. The machinery of P2 and P3 is built and tried on made-up judges; it waits for a written
question, 200 labels by people to admit a judge, and others for each rate it gives. **Planned:** P5 and P8.

| ID | Feature | Pri | What the user gets | Acceptance |
|---|---|---|---|---|
| P1 | **Golden-trajectory regression suite** | P0 | The student and the current model run the same held-out tasks; final outcome and every step are compared. | Runs in CI on every candidate; results JSON stored with the model. |
| P2 | **Step-level grading** | P0 | Each tool call graded (right tool, right arguments, needed or not), not only the final answer. | Step agreement reported per slice with intervals. |
| P3 | **Calibrated judge** | P0 | An LLM judge checked against human labels; its bias is corrected with a small human set (prediction-powered inference, added in planning). | Cohen's κ ≥ 0.7 vs humans on ≥ 200 items per slice family, or the judge isn't used for that slice. |
| P4 | **Non-inferiority decision** | P0 | Promote only if the lower bound of the 95% interval of (student − current) is above −δ, with δ fixed in advance. | The decision rule is code, tested on simulated data with known answers. |
| P5 | **Public benchmarks** | P0 (tau2) / P1 (BFCL) | tau2-bench (now released as τ-bench 2.0 in the same repo) for multi-turn tool agents with simulated users, calibrated with a small human-played set; BFCL to check general tool calling didn't regress. | Pre-registered bars in EVALS; results published whatever they are. |
| P6 | **Cost and latency per task** | P0 | Measured cost per task (₹ and $), TTFT, total latency, for both models. | Every number traced to metered data and a dated price table. |
| P7 | **Evidence card** | P0 | One page per candidate: what was tried, the pre-registered bar, the result with intervals, cost, latency, safety gates, failures to read. | Every number on it links to its source row. |
| P8 | **Red-team the student** (added in planning) | P1 | Injection, jailbreak and leakage tests (promptfoo / PyRIT) run on the student as on the teacher. | Student is no worse than the teacher on the red-team suite (paired). |

### 5.5 Ship: swap it in safely

**Built:** S7; S6 without grading the pairs; S8 with simulated replies; of S4 a fixed route per task that hands back to
the original. The canary watches whether the app can read an answer, errors, hand-backs and speed, and by a second look
whether the answers are as much like the original's as in the exam. No judge says yet whether one is right.
**Planned:** S2, S3, S5, the learned router, and S1 beyond a rehearsed packing job.

| ID | Feature | Pri | What the user gets | Acceptance |
|---|---|---|---|---|
| S1 | **Export and quantise** | P0 | LoRA merged or kept; AWQ for GPUs, GGUF for CPU. | Quantised quality within 1 point of fp16 on the golden set, or not shipped. |
| S2 | **Serving (vLLM multi-LoRA)** | P0 (design) / P1 (prototype on Kaggle bench) | One base model serves many adapters; prefix caching; per-tenant cache salt. | Throughput and latency published from a Kaggle T4 benchmark; production design in TRD. |
| S3 | **Speculative decoding and structured output** | P1 | EAGLE-3 where it helps; XGrammar so tool-call JSON is always valid. | Schema validity 100%; speed-up measured, and dropped where it doesn't help. |
| S4 | **Learned router with escalation** | P0 | Per request: cache, student, cheaper API, or frontier. Low-confidence requests escalate. Compared with RouteLLM and Arch-Router. | Router keeps risk ≤ α on held-out data (conformal risk control, added in planning). |
| S5 | **Answer cache** | P1 | Instant answers for repeats, with guards. | See L1. |
| S6 | **Shadow traffic** | P0 | The student answers a copy of real traffic; users see the original; outputs are compared. | Shadow never affects the user's response or latency (tested). |
| S7 | **Canary with automatic rollback** | P0 | 1% → 5% → 25% → 50% → 100%, each step gated by online checks; rollback in seconds on regression. | Rollback within 30 s of a breached rule in the drill (target). |
| S8 | **Sabotage drill** (added in planning) | P0 | A button that swaps in a deliberately broken adapter to prove rollback works, live. | Drill passes in CI and in the demo. |

### 5.6 Keep learning

**Built:** K3 without its screen; the approver has no name yet, and no real model is in it. **Planned:** the rest.

| ID | Feature | Pri | What the user gets | Acceptance |
|---|---|---|---|---|
| K1 | **Drift detection (Evidently)** | P1 | Alerts when a slice's inputs or quality signals shift. | Planted drift detected within one day of traffic in a test. |
| K2 | **Retraining triggers** | P1 | Drift, new slices or falling online scores start a new ladder run (still needs approval to promote). | Trigger → ledger entry → candidate, end to end in a test. |
| K3 | **Model registry and lineage** | P0 | Every model links to its dataset, its traces, its eval, its approver. | Lineage query answers "which models used this user's data". |
| K4 | **FinOps dashboard** | P0 | Cost per task, per slice, per team; savings vs what it would have cost. | Counterfactual method documented (TRD §14.2). |
| K5 | **Weekly report** | P1 | Email/Slack: savings, promotions, rollbacks, drift. | Sent from n8n or a webhook. |

### 5.7 The Engineer: Distill as an agent

**Planned.** **Built:** of A1, everything up to the card for one job, tried in a made-up lab and not yet with real training;
of A3, a separate approver's key without which no rollout starts; of A4, budgets per job; of A6, looking and rolling back.

| ID | Feature | Pri | What the user gets | Acceptance |
|---|---|---|---|---|
| A1 | **Distill Engineer** | P0 | Plans experiments, picks data mixes, runs training, reads evals, proposes promotions, rolls back. Bounded loops and budgets. | Runs the full ladder for one slice with no human step except the approval. |
| A2 | **Durable workflows (Temporal)** | P0 | Long jobs survive restarts; every step is visible. | Killing the worker mid-training resumes without duplicate GPU jobs. |
| A3 | **Human approval gate** | P0 | Promotion beyond shadow, and any spend above a threshold, wait for a named human. | No code path promotes without an approval row (test). |
| A4 | **Budgets and policy (OPA)** | P0 | GPU hours, judge tokens and experiments per slice are capped per tenant. | Over-budget actions are refused with a reason. |
| A5 | **Memory: the ledger as lessons** | P1 | The Engineer reads past experiments ("GRPO collapsed at this LR on this slice") before planning. | Measured: fewer failed runs per promotion over time (reported, not promised). |
| A6 | **MCP server (spec 2026-07-28)** | P0 | Tools: list slices, savings, start, status, rollback; the evidence card as an MCP App inside chat clients. Approval stays human. | Passes the protocol's conformance scenarios that apply; no tool can approve or start. OAuth 2.1 + CIMD with B2, the card as an app once the API serves cards. |
| A7 | **A2A agent card** | P1 | Other agents can delegate "make this agent cheaper". | Card validates; a sample client delegates a task. |
| A8 | **Live activity (AG-UI)** | P1 | The Engineer's steps stream to the web app as they happen. | Timeline updates under 1 s after each step. |
| A9 | **Distill distils itself** (added in planning) | P2 | The Engineer's own planner calls go through the gateway and become a slice. | Reported as a case study, not a promise. |

### 5.8 Product, business and integrations

**Planned.** **Built:** of B4, a Slack-style webhook that hears of every move of a rollout.

| ID | Feature | Pri | What the user gets | Acceptance |
|---|---|---|---|---|
| B1 | **Multi-tenancy** | P0 | Isolation of data, adapters, caches and keys per tenant. | Cross-tenant tests return 404 / empty everywhere (API, ClickHouse row policies, adapters, cache). |
| B2 | **Accounts, RBAC, API keys** | P0 | OIDC sign-in, roles (owner, engineer, viewer, approver), scoped keys. | Role matrix tested. |
| B3 | **Billing** | P1 | Stripe metered usage (tokens served, GPU hours) or a savings share. Razorpay for Indian customers (shared platform). | Test-mode invoices match metered rows to the paisa. |
| B4 | **Alerts and automations** | P1 | Slack, n8n community node, signed webhooks for every event. | Webhook signatures verified; retries with backoff. |
| B5 | **DPDP and privacy** | P0 | Processor terms, retention, erasure, India data region option, audit log. | Privacy page matches behaviour (checked in review). |
| B6 | **Docs and an Agent Skill** (added in planning) | P1 | Docs site, quickstarts, and a `SKILL.md` so coding agents can wire Distill into a repo. | A fresh Claude Code session integrates the SDK into a sample repo using only the skill. |
| B7 | **WebMCP on the dashboard** (added in planning) | P2 | Browser agents can read slices and evidence through `document.modelContext` (Chrome, experimental). Approval still needs a human click. | Read-only tools only; tested in Chrome with the flag. |

### 5.9 Signature UI (see [DESIGN](DESIGN.md))

**Built:** four pages: Home, Replay (U3, the original's side only), Proof (U4 and U7, with no result to show yet) and
Logbook. Until the real recording exists they show a rehearsal and a simulated drill. **Planned:** U1, U2, U5, U6, U8.

| ID | Feature | Pri | What the user gets |
|---|---|---|---|
| U1 | **Live cost meter** | P0 | What the agent would have cost next to what it did cost, in real time. The gap is the saving. |
| U2 | **Trace explorer** | P0 | Runs as readable timelines: messages, tool calls, results, outcome, cost per step, PII shown as tags. |
| U3 | **Side-by-side replay** | P0 | The same task replayed by the current agent and the distilled one, step aligned, differences marked, cost and time per lane. |
| U4 | **The promotion moment** | P0 | The evidence card, the pre-registered bar drawn before the result, the approve button, then shadow → canary steps playing out live. |
| U5 | **Opportunity board** | P0 | Slices as fractions of the whole traffic, each with savings and chance of success. |
| U6 | **Engineer timeline** | P1 | What the agent is doing and why, in plain words, with the ledger. |
| U7 | **Public proof page** | P0 | The tau2 and dogfood results, methods, intervals and failures, readable by anyone. |
| U8 | **One-line connect** | P0 | Onboarding that ends with the first live trace on screen. |

### 5.10 Dogfooding (the first two customers)

**Built:** DocuMind's side of D1, off by default. **Planned:** the rest. In v1 CardioBot is shadow-only: a student is
compared with it and never answers a person.

| ID | Feature | Pri | Acceptance |
|---|---|---|---|
| D1 | **DocuMind** | P0 | DocuMind's router sends through Distill with automatic fallback (TRD §15.1); its frozen benchmark is excluded from training and used once per promoted model at the end. |
| D2 | **CardioSense CardioBot** | P1 | CardioBot's Groq path goes through Distill; its 300-question safety set is a hard gate (100% red flags, 100% numbers correct, 0 invented facts). |
| D3 | **tau2 public run** | P0 | A student trained from teacher traces on tau2 train tasks, measured on test tasks with pass^k and a human-played calibration set. |

## 6. Wow moments

**Built:** number 4, with simulated answers (Home page). **Planned:** the others, which need a trained model or a later
phase.

1. **"It found the money."** Connect DocuMind; within minutes the opportunity board shows that query rewriting is a
   large share of calls and is a good candidate, with the ₹ figure next to it.
2. **"Same answer, a fraction of the cost."** The side-by-side replay plays both agents on the same question; the
   distilled lane finishes first and its meter reads a fraction of the other.
3. **"It wrote the bar before it knew the answer."** The evidence card shows the pass bar's timestamp before the
   training run's.
4. **"Break it."** Press Sabotage: a broken adapter goes in at 5% canary; within seconds the online checks catch it,
   traffic goes back, Slack gets the message, the cost meter dips and recovers.
5. **"It says no."** On a CardioBot safety slice the Engineer refuses to promote because one red-flag case regressed,
   and shows that case.
6. **"Ask it from your chat app."** In Claude or another MCP client: "how much did Distill save us this week?" returns the
   evidence card as an MCP App.

## 7. Success metrics (targets, not results)

| Area | Metric | Target |
|---|---|---|
| Headline | DocuMind agent cost per task at list prices | **≥ 5x lower** on promoted slices, stretch 10x, at a pre-registered non-inferiority margin (δ = 2-3 points). The registered bar for a single slice is at most a third of the original's cost |
| Quality | Promoted slices passing non-inferiority on golden sets | 100% (by construction; otherwise not promoted) |
| Quality | Online quality during canary (sampled judge, feedback) | No breach that wasn't rolled back automatically |
| Public | tau2 student vs teacher (pass^1, test split) | Within 5 points of the teacher at ≥ 3x lower cost per task (pre-registered in EVALS) |
| Safety | CardioBot hard gates on the 300-question set | 100% red flags routed, 100% numbers correct, 0 invented facts |
| Reliability | Gateway overhead p99 | < 15 ms (production); measured and published for the prototype |
| Reliability | Rollback time in the drill | < 30 s |
| Savings accuracy | Predicted vs measured savings | within ±25% |
| Cost to run (prototype) | Monthly spend | ₹0 |

## 8. Non-goals for v1

- Training or serving frontier-size models. Students are 0.8B-9B.
- Pooling data across tenants or training a shared "Distill model" on customer data.
- Promoting anything without a human approval.
- Replacing the customer's observability tool. Distill imports from Langfuse/OTel and works beside it.
- Image, audio or video agents (text and tool calls first; Gemma 4's audio input is a later idea).
- Guaranteeing a savings number in advance. Distill estimates, then measures.
- Any feature that needs a third party (a provider, a regulator, a bank) to act for it to work.

## 9. Constraints

- **Cost:** ₹0 for the prototype: Kaggle T4 (30 h/week shared across all projects), GitHub Actions/Codespaces for
  anything with Docker or Kubernetes, free LLM tiers behind a router, GitHub Pages, free Hugging Face Spaces. Production
  costs are stated separately in TRD §13.
- **PC:** no Docker, GT 730, 4 threads, keep 700 MB RAM free. Nothing heavy runs locally.
- **Honesty:** no invented results; targets are labelled; failures are published.
- **Licences:** prototype may use non-commercial or restricted items; DATA.md says what production would need.
- **Teacher terms:** some frontier providers forbid using outputs to build competing models; L10 enforces a policy.

## 10. Release phases (summary; days in [PLAN](PLAN.md))

| Phase | Theme | Features |
|---|---|---|
| 0 | Spikes and foundations | ADRs, student/T4 spike, teacher logprob spike, repo, CI |
| 1 | **The 60-second demo slice** | C1, C3, C4, C5, C8, C9, M1 (basic), M4, L4, L9, P1, P4, P6, P7, S1 (GGUF), S4 (static), S6, S7, S8, U1, U3, U4, D1 (rewrite role) |
| 2 | Prove it properly | C6, P2, P3, P5 (BFCL), P8, S7 (sampled judge), M5, L10, D2 |
| 3 | Environments and RL | L7, L8, L5, D3 (tau2) |
| 4 | Ladder complete | L1/S5, L2, L3, L6, M1 (embeddings), C8 (paraphrases), M2, M3 |
| 5 | Serving at scale | S1 (AWQ), S2, S3, S4 (learned) |
| 6 | The Engineer | A1-A8, U6 |
| 7 | Platform and ops | K1-K4, infra (Kubernetes, Argo, Redpanda, ClickHouse) |
| 8 | SaaS | B1-B7, C2, C7, K5, U2, U5, U8 |
| 9 | Public proof and launch | U7, case study, v1.0.0 |

## 11. Roadmap after v1

- **Distill for judges and classifiers:** distil the customer's LLM-as-judge and guard models too (TabAgent-style heads
  for closed-set decisions).
- **Edge students:** Gemma 4 E2B/E4B on phones and browsers (WebGPU) for offline agents.
- **Multimodal slices:** document-reading and voice agents.
- **Cross-provider arbitrage:** the router also picks the cheapest hosted provider for the same open model.
- **Bring-your-own-cloud:** the data plane (gateway, store, trainer, serving) in the customer's VPC; only the control
  plane is shared.
- **Marketplace of environment templates:** reusable envs for common agent jobs (support, SQL, RAG), with no customer
  data in them.

## 12. Competitors and what each lacks

| Product | What it does | What it lacks for this job | Source |
|---|---|---|---|
| CoreWeave Model Distillation (private preview) | Proxy collects examples, SFT candidates, compare, gradual rollout with rollback | Docs mention SFT only (no RL or OPD), say nothing about multi-turn agents or tool environments; closed; needs CoreWeave | https://docs.coreweave.com/model-distillation/overview |
| OpenPipe (now CoreWeave) + ART | Agent RL (GRPO), RULER judge rewards; open ART library | ART is a training library: no gateway, slice mining, non-inferiority gate or canary/rollback loop | https://techcrunch.com/2025/09/03/coreweave-acquires-agent-training-startup-openpipe/ · https://github.com/OpenPipe/ART |
| Predibase (now Rubrik) | Fine-tuning and LoRA serving | Not an autonomous loop from traces to promotion; future focus is Rubrik's platform | https://techcrunch.com/2025/06/25/rubrik-acquires-predibase-to-accelerate-adoption-of-ai-agents/ |
| Together AI / Fireworks fine-tuning | Hosted SFT, some RL fine-tuning, serving | You bring the dataset and the eval; no capture, mining, proof or rollout | https://docs.together.ai/docs/fine-tuning-overview · https://docs.fireworks.ai/fine-tuning/fine-tuning-models (verify both pages) |
| AWS SageMaker distillation guidance | A how-to for distilling agents | A guide, not a product; you build the loop | https://aws.amazon.com/blogs/machine-learning/build-efficient-agents-with-knowledge-distillation-on-amazon-sagemaker-ai/ |
| OpenAI stored completions + distillation | Distil a bigger OpenAI model into a smaller OpenAI model | Locked to one provider's models; no open-weight student you own | https://openai.com/index/api-model-distillation/ (verify) |
| Routers (RouteLLM, Arch-Router, commercial routers) | Pick a model per request | Route between existing models; don't create a cheaper one | https://github.com/lm-sys/RouteLLM · https://arxiv.org/abs/2506.16655 |
| Observability (Langfuse, others) | Traces, evals, prompts | Show the cost; don't remove it | https://clickhouse.com/blog/clickhouse-acquires-langfuse-open-source-llm-observability |
