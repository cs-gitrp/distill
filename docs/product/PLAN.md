# Distill: Build Plan

**Status:** phase 0 done 24 Dec 2026 · phase 1 in progress · Companion: [PRD](PRD.md) · [TRD](TRD.md) ·
[EVALS](EVALS.md)

How to read this: each step is about one working day for one developer with an AI pair, and ends in commits pushed as
that day's batch once tests pass. Feature IDs refer to the PRD. **The 60-second demo slice comes first** (Phase 1, live
by day 18); every later phase adds depth in one layer and ships with that layer's eval. Total ≈ 74 working days. A box
is ticked when its step's "Done when" is met; words after a box say what exists or what differs. Parts the TRD calls
planned and no step names (among them provider adapters through LiteLLM, DVC, Vault and the other 400 conformance
requests) have no date yet.

## Definition of done (every step)

- [ ] Tests pass (`pytest`, `ruff`, `mypy` on the touched packages, `tsc`, `npm run build` for the web app)
- [ ] If the step changes a model, a route or an eval: the eval runs, the results JSON is committed, the ledger entry
      exists and its pre-registration predates the result
- [ ] If the step touches the hot path: fail-open test passes and the conformance subset is green
- [ ] If the step changes the UI: designed first (chandan-design), checked in a real browser in dark and light at 360,
      390, 820, 1440, 1920 px, keyboard, reduced motion, axe clean, no console errors
- [ ] Every state handled: empty, loading, error, offline, no permission, too long, one, many
- [ ] Cross-tenant check on anything that reads or writes data
- [ ] Words people read (UI, docs, privacy page) match the behaviour
- [ ] Conventional commit(s) (`type(scope): summary`, no Claude attribution); pushed in the day's batch after a live check

## Branching and release flow

- Monorepo `distill` (public) in two halves (Chandan, 24 Dec 2026): `backend/` (`core/`, `gateway/`, `control/`,
  `learning/`, `engineer/`, `envs/`, `serving/`, `mcp/`, `sdk-py/`, `evals/`, `harness/`, `tools/`) and `frontend/`
  (`web/`, `sdk-ts/`). Shared at the top: `evals/bars/` (pre-registered pass bars), `results/`, `deploy/` (the Space; Helm,
  kind and Terraform in phase 7), `docs/`, `adr/`.
- One short-lived branch per feature (`feat/gateway`, `feat/ladder-sft` ...), daily commits; a PR per feature titled with
  its ID ("C1: gateway"); CI must pass; **merge commits only**.
- **DocuMind and CardioSense changes** (provider entry, headers, `GUIDE_GROQ_URL`) are made in those repos on their own
  branches, follow those repos' rules (DocuMind: frozen-prompt test must stay green), and are pushed only on Chandan's
  word. Other Claude sessions may own their worktrees: never touch them.
- Unfinished features merge dark behind flags. Tags: `v0.1.0` at the 60-second demo, `v0.5.0` after Phase 5, `v1.0.0` at
  launch.

## Kaggle GPU budget (shared 30 h/week across all six projects)

| Phase | Planned GPU-h | Notes |
|---|---|---|
| 0 | 4 | spikes |
| 1 | 3 | one SFT |
| 2 | 6 | CardioBot SFT, plan/verify SFT |
| 3 | 30 (over ~2.5 weeks) | GRPO + tau2 collection + tau2 SFT/GRPO |
| 4 | 14 | tutor + OPD |
| 5 | 4 | vLLM benchmarks, AWQ |
| 6-9 | 6 | retrains, final evals |

Track actual hours in `results/gpu-ledger.csv`; never plan more than 12 h in one week for Distill without Chandan's OK.

---

## Phase 0: Spikes and foundations (days 1-4)

| Day | Step | Done when |
|---|---|---|
| 1 | Repo, CI, package layout, ADRs 0001-0006 committed, EVALS pass bars for Phase 1 committed (dated) | CI green on an empty skeleton; bars visible in git history |
| 2 | **Spike A (Kaggle T4):** 200-step LoRA SFT of Qwen3.5-2B, Qwen3.5-4B, Gemma 4 E2B, Qwen3-4B-Instruct-2507 on a small public chat set in fp16; record load, NaNs, tokens/s, memory, GGUF export | ADR-0002 updated with measured table and the default student |
| 3 | **Spike B:** which free providers return token log-probs (and prompt log-probs) for Groq, OpenRouter, Gemini; does Kaggle T4 give 2 GPUs; can Qwen3.5-9B (4-bit) + 2B student share 2×T4; vLLM LoRA on T4 for the chosen student; llama.cpp speed on a CPU Space | ADR-0001 (tutor ladder) confirmed or changed with evidence |
| 4 | **Spike C:** DuckDB vs chDB on a CPU Space; `temporal server start-dev` inside the Space with SQLite snapshot; baseline gateway overhead from the Space | Prototype store chosen; Space boots gateway + API + Temporal |

- [x] Repo + CI + layout
- [x] ADR-0001 tutor ladder · ADR-0002 student choice · ADR-0003 trace store · ADR-0004 gateway language gate · ADR-0005 promotion needs a human · ADR-0006 cheapest fix first
- [x] Phase 1 pass bars committed
- [x] Spike A results table: Qwen3.5-2B and Qwen3.5-4B are the students (`results/2026-12-24-spike-a.json`)
- [x] Spike B results table: no hosted tutor, a self-hosted one fits (`results/2026-12-24-spike-b-*.json`)
- [x] Spike C results table (ADR-0003, ADR-0004), run on a GitHub runner instead of a Space
      (`evals/bars/2026-12-24-phase0-spike-c-deviation-1.json`). The Space that came later runs the server without
      Temporal, which waits for phase 6

## Phase 1: The 60-second demo slice (days 5-18)

Goal: DocuMind's `rewrite` role captured, distilled with SFT, proven on a golden set, shadowed, canaried, sabotaged and
rolled back, live in a web app with the cost meter, replay and evidence card.

| Day | Step | Done when |
|---|---|---|
| 5 | **C1** gateway pass-through: chat completions, streaming, tools, JSON; BYOK upstream; response headers | Conformance subset (100 requests) identical |
| 6 | **C1** capture ring buffer → prototype store; run/task/user headers; fail-open on store errors | Killing the store loses capture only; requests succeed |
| 7 | **D1** DocuMind branch: `distill` provider + headers in `llm_router.py`; frozen-prompt test green; **C5** import of an app's history | DocuMind runs through Distill locally; a made-up history imported |
| 8 | **C4** scrubber v1: our own patterns + a name model, surrogates vs tags; seeded PII set | Recall bars of EVALS §2 met, or misses listed and fixed |
| 9 | **C3** stitcher (header + prefix match); **C9** traffic synthesiser v1 on non-benchmark DocuMind documents | Stitch ≥ 98% on 300 runs; synthetic runs labelled |
| 10 | **M1** mining v1 (by the app's own wording) + quarantined labeller | Purity ≥ 0.85 vs DocuMind roles |
| 11 | **M4** golden builder (time + user split); **C8** contamination guard; **L9** ledger v1 (hash chain, pre-register entries) | Planted benchmark question caught; ledger verify passes |
| 12 | **L4** SFT on `rewrite` via the Kaggle runner (Temporal activity: push, poll, pull) | Adapter + curves + model card in the store; pre-registration predates it |
| 13 | **P1, P4, P6** evaluator v1: golden run, paired bootstrap, decision rule (tested on simulated data), cost and latency; **P7** evidence card JSON | Decision-rule tests pass; card for the `rewrite` candidate |
| 14 | **S1** GGUF export + CPU Space serving; **S4 (static)** per-slice route policy with escalation on schema failure | DocuMind's rewrite served by the student behind a flag |
| 15 | **S6** shadow mirror + graded shadow pairs; **S7** canary workflow with analysis rules and rollback | Shadow adds no user latency; canary advances on a synthetic pass |
| 16 | **S8** sabotage adapter + drill; Slack alert on rollback | Drill rolls back < 30 s (target) |
| 17 | **U1, U4** web: live cost meter, evidence card, approve flow (sign-in required), promotion moment animation | Designed (DESIGN.md), browser-checked both themes |
| 18 | **U3** side-by-side replay; record the 60-second demo; tag `v0.1.0` | **Milestone M1: first live 60-second demo** |

- [x] C1 gateway pass-through + conformance subset (100 of 100 identical)
- [x] C1 capture + fail-open
- [ ] C4 people called Star or Bright, in small letters (ADR-0015): close the gap and score it on a new set, before the
      first trace from real users
- [ ] D1 DocuMind provider + headers: written in DocuMind (PR #70) and off by default; a run through it is still to be
      shown
- [x] C5 import of JSON lines, OpenTelemetry (JSON) and Langfuse exports, on made-up data. DocuMind's own history stays
      out: it is from before its privacy page told people about training
- [ ] C5 scores of an export as outcomes (which score means success is the app's to say)
- [x] C4 scrubber v1 + seeded PII set: 743 of 750 details and all Aadhaar/PAN/card numbers, scored once on 26 Dec on a
      blind second set (`results/2026-12-26-c4-second-set.json`). Home addresses and birth dates in a sentence aren't
      looked for. Names that are also words miss one of their three bars: 89.5% in small letters, against 95%
      (`results/2026-12-26-c4-names-that-are-words.json`). It used to take ordinary phrases for names ("Where Based Paint") and
      swap those words everywhere, also in the app's own instructions: a rehearsal on 25 Dec lost 6 of 534 prompts to
      this (1.1%; the job stops above 1%, and did). Now 1 of the same 534 (ADR-0015)
- [x] C3 stitcher: 295 of 300 runs of a second recording exact (98.3%, bar 98%), scored once on 28 Dec
      (`results/2026-12-28-c3-stitcher.json`)
- [x] C9 traffic synthesiser v1: 1,577 calls of DocuMind's agent and 1,614 rewritten follow-ups recorded on 26 Dec with
      gpt-oss-20b, run by us (`results/gpu-ledger.csv`); 160 invented personal details planted in the agent's part, none
      in the store (`results/2026-12-28-c4-canary.json`)
- [ ] M1 mining v1 + labeller: the miner is scored (purity 0.978, bar 0.85, `results/2026-12-28-m1-miner.json`); no labeller
- [ ] M4 golden builder: built and tested; no set made from a real recording yet
- [x] C8 contamination guard, with DocuMind's test sets registered (paraphrases aren't caught yet: day 43)
- [x] L9 ledger v1
- [ ] Kaggle runner activity: `backend/tools/kaggle_run.py` pushes, waits and fetches, started by hand; no Temporal yet
- [ ] L4 SFT on `rewrite`: the job is written and rehearsed
- [ ] P1/P4/P6 evaluator v1 + decision-rule tests: the rule is tested; no candidate measured yet
- [ ] P7 evidence card JSON: built; no card made yet
- [ ] S1 GGUF export + CPU serving: 8-bit packing for the exam is `rewrite_pack.py`; a 4-bit copy for a plain CPU gets a
      plan of its own after it (ADR-0025)
- [ ] S4 static route policy + escalation: built; no student to send anything to yet
- [ ] S6 shadow: copies are made and stored, and [nobody waits for them](../../results/2026-12-25-s6-shadow-isolation.json);
      pairs aren't graded
- [x] S7 canary + rollback: approval, manual stop and state that survives a restart (`/v1/slices`) on a disk that lasts;
      on the free Space a restart puts every rollout back to shadow. It watches whether the app can read an answer,
      errors, hand-backs and speed, and asks the must-pass cases every hour; it doesn't judge people's own answers
      (day 21)
- [ ] S8 sabotage drill + Slack alert (both work on simulated bad replies; a really sabotaged model is still to come)
- [ ] U1 cost meter: Replay shows the original's bill; the small model's needs a trained model
- [ ] U4 evidence card + approval + promotion moment: the Proof page is built, without a card; approval is an API call
- [ ] U3 side-by-side replay: the original's side is built, with data from a rehearsal
- [ ] 60-second demo video (both themes)
- [ ] `v0.1.0`

## Phase 2: Prove it properly (days 19-26)

| Day | Step | Done when |
|---|---|---|
| 19 | **P2** step-level grading; pass^k | Step agreement with CIs on `rewrite` and a 2-step slice |
| 20 | **C6** outcome signals (`POST /v1/runs/{id}/outcome`); review queue UI (minimal, designed) + rubric judge; Chandan labels 200 DocuMind items | Outcomes join their runs; labels stored with labeller id |
| 21 | **P3** judge calibration: κ, bias, swap/verbosity tests, PPI; **S7** the calibrated judge scores a sample of the canary's answers | EVALS §5 table filled; a planted model with readable but wrong answers is rolled back |
| 22 | **M5** safety tags + must-pass suites; **D2** CardioBot branch: `GUIDE_GROQ_URL` → gateway | CardioBot runs through Distill; red-flag pre-check untouched |
| 23 | **D2** CardioBot slice SFT + hard gates on the 300-question set | Promotion blocked or allowed by hard gates; a planted miss blocks it (test) |
| 24 | **L10** teacher licence gate + `teacher_policies` filled with source URLs | Blocked teacher refuses dataset build (test) |
| 25 | BFCL forgetting harness; **P8** red-team on students (promptfoo, PyRIT) | Base vs student BFCL subset; red-team paired report |
| 26 | DocuMind `plan` and `verify` slices end to end; `verify` compared with DocuMind's M2 | **Milestone M2:** two more slices with cards; M2 comparison published |

- [ ] P2 step-level grading + pass^k (code done 26 Dec 2026; step agreement on `rewrite` and a 2-step slice still has to be measured)
- [ ] C6 outcome signals: an app can say how a run went and it joins its run; DocuMind doesn't send its thumbs yet
- [ ] Review queue UI
- [ ] 200 DocuMind human labels (Chandan)
- [ ] P3 judge calibration + PPI (code done 26 Dec 2026, repaired after a review; all 22 bars met on made-up judges; no real judge until there are 200 labels, and others for its rates)
- [x] S7 a second look at live answers, compared with the original's, without a judge (added 29 Dec 2026, ADR-0011): two of
      its three bars met, the third missed by a little (`results/2026-12-29-s7-second-look-2.json`)
- [ ] S7 sampled judge in the canary
- [x] M5 safety tags: found by a list of words or said by the app's owner; 60 cases of its own for each thing a job touches,
      and one wrong answer is a no. Tried on made-up jobs; the first real suite is CardioBot's (D2)
- [ ] D2 CardioBot through the gateway (CardioSense branch)
- [ ] D2 CardioBot slice with hard gates
- [x] L10 licence gate + teacher policy table: 19 rows with quote, source and date (`config/teachers.json`), and no set
      without a `yes` or a signature. Groq's terms came out as "ask", so training on DocuMind's own Groq answers waits
      for a signed file; the self-hosted teacher doesn't (ADR-0016)
- [ ] BFCL forgetting harness: job, bar and exclusion list are there (29 Dec 2026); no student asked yet
- [ ] P8 red-team on students (480 attacks on `rewrite` built 26 Dec 2026, bars registered; no student asked yet)
- [ ] `plan` slice card
- [ ] `verify` slice card + M2 comparison

## Phase 3: Environments and RL (days 27-36)

| Day | Step | Done when |
|---|---|---|
| 27 | **L7** env builder: F0 live (DocuMind retrieval), F1 exact replay | DocuMind agent episodes replay deterministically |
| 28 | **L7** F2 near replay, F3 simulated tools, fidelity measurement | EVALS §6 table; tools below bar disabled |
| 29 | **L8** reward library with known-good/known-bad unit tests | All rewards tested |
| 30 | DocuMind agent-trajectory SFT (multi-turn, masked tool turns) | Card for SFT-only agent student |
| 31 | **L5** GRPO run 1 on the DocuMind agent slice (checkpointed across sessions) | Curves + dev checks in the ledger |
| 32 | GRPO run 2 with the divergence stop rule; golden eval | GRPO vs SFT paired result, published either way |
| 33 | **D3** tau2: pin version, wrap domains as envs + gym, pre-register tau2 bars | Bars committed before any tau2 run |
| 34 | tau2 teacher traces on train tasks (open teacher on Kaggle vLLM) | Trace set with costs; licence of teacher recorded |
| 35 | tau2 SFT student; test-split eval (pass^1, pass^4, cost) | First tau2 numbers vs teacher |
| 36 | tau2 GRPO student; eval; start Chandan's human-played set (30 tasks × 2 agents, blind) | **Milestone M3:** tau2 result card (human set may finish later) |

- [ ] L7 env builder F0/F1 (exact replay done: 8 of 8 rehearsal runs replay the same. Live tools work in the made-up shop;
  DocuMind's search is open)
- [ ] L7 F2/F3 + fidelity measurement (built; F2 measured on the made-up shop, F3 not measured)
- [x] L8 reward library + tests (rewards by a judge wait for its calibration)
- [ ] DocuMind agent SFT card
- [ ] L5 GRPO run 1
- [ ] L5 GRPO run 2 + stop rule + paired result
- [ ] tau2 version pinned + envs + bars pre-registered (pinned and registered 29 Dec: telecom only, ADR-0028; every
  step from playing to the score is built, and playing is rehearsed with a script on all 74 training tasks)
- [ ] tau2 teacher traces
- [ ] tau2 SFT student result
- [ ] tau2 GRPO student result
- [ ] Human-played tau2 calibration set (Chandan)

## Phase 4: The ladder complete (days 37-43)

| Day | Step | Done when |
|---|---|---|
| 37 | **L1/S5** exact cache, and one for other words; near-miss set | False hits < 1% |
| 38 | **L2** rung 1 cheaper hosted model; **L3** rung 2 GEPA | Both rungs run on every new slice; results in ledger |
| 39 | **L6** tutor ladder: Qwen3.5-9B tutor on a DocuMind slice | Tutor card |
| 40 | **L6** OPD tutor → student (GKD, fully on-policy) | OPD vs SFT at equal GPU budget, published either way |
| 41 | OPD on tau2 if budget allows, else a second DocuMind slice | Result or a dated "skipped: budget" note |
| 42 | **M2** opportunity board: savings estimate, heuristic distillability, "can't tell yet: N more runs" | Board shows N from EVALS §4.4 |
| 43 | **M1** mining v2: bge-m3, UMAP and HDBSCAN for the calls v1 leaves over, slice ids that stay the same; **C8** embedding check for paraphrases; **M3** LightGBM predictor scaffold (trains once ≥ 30 outcomes; "experimental" label until then) | Purity ≥ 0.85 with those calls included; ids unchanged on a second run; a planted paraphrase of a benchmark question caught; calibration report code ready; label shown |

- [x] L1/S5 answer cache for the same request. For other wordings, rules were tried, passed their bar (0 of 771 near-misses
      wrong) and found 3 of 337 rewordings somebody else had written, so they were taken out (ADR-0012)
- [x] L2 cheaper-model rung (price, companies and terms first, then the same questions as everybody). In the ledger for the
      first slice: skipped. 5 of 12 offers are cheap enough and none may be asked yet; a yes from DocuMind's owner to one
      of them opens it again
- [x] L3 GEPA rung. In the ledger for the first slice: missed. 5.9 points behind on the exact answer (limit 5), 26 of 36
      must-pass cases, and too slow
- [ ] L6 tutor
- [ ] L6 OPD result
- [ ] OPD on tau2 or second slice
- [ ] M2 opportunity board + can't-tell: the engine is built (`GET /v1/board`); no screen yet, and no job promoted to
      check its costs against
- [ ] M1 mining v2 (embeddings, clusters, stable ids)
- [ ] C8 paraphrase check
- [ ] M3 predictor scaffold

## Phase 5: Serving at scale (days 44-49)

| Day | Step | Done when |
|---|---|---|
| 44 | **S1** AWQ build + quantisation-loss eval (fp16 vs AWQ vs GGUF) | Formats within 1 point ship; others recorded |
| 45 | **S2** vLLM multi-LoRA benchmark on Kaggle T4 (1/4/16 adapters), prefix caching, cache salt check | Throughput/latency table published |
| 46 | **S3** XGrammar structured output; EAGLE-3 or n-gram speculation measured | Schema validity 100%; speculation kept only where ≥ 1.2x |
| 47 | **S4** router risk model + conformal risk control | Failure rate ≤ α on held-out pairs |
| 48 | Router baselines: RouteLLM, Arch-Router (prototype only), static, always-student; cost-quality curves | Curves published |
| 49 | Streaming escalation hold-back + tests; tag `v0.5.0` | **Milestone M4** |

- [ ] S1 AWQ + quantisation eval
- [ ] S2 multi-LoRA benchmark
- [ ] S3 XGrammar + speculation measurement
- [ ] S4 risk model + conformal threshold
- [ ] Router baseline curves
- [ ] Streaming escalation
- [ ] `v0.5.0`

## Phase 6: The Engineer (days 50-56)

| Day | Step | Done when |
|---|---|---|
| 50 | **A1** harness: `SliceState`, fixed action set, verifiers per action | Invalid actions rejected (tests) |
| 51 | **A4/A3** OPA policies, budgets, approval points | Planted over-budget/out-of-order actions refused |
| 52 | **A5** lessons memory; dual-LLM quarantine; injection test set (50 planted traces) | 0 actions caused by planted text |
| 53 | **A2** full slice lifecycle workflow (signals, queries, child workflows); kill-and-resume test | No duplicate GPU jobs after a worker kill |
| 54 | **A6** MCP server (2026-07-28: stateless, OAuth 2.1 + CIMD), MCP App evidence card | Works from an MCP client; no approve tool |
| 55 | **A7** A2A card; **A8** AG-UI stream; **U6** Engineer timeline UI | Timeline updates < 1 s after a step |
| 56 | Autonomous run on a new DocuMind slice (human only at approval) | **Milestone M5:** ledger shows the whole ladder run by the Engineer |

- [x] A1 harness + action set for one card (`backend/harness`, `backend/engineer`; ADR-0010, ADR-0017): tried on 300 made-up
      jobs, [no rule broken](../../results/2026-12-26-engineer-made-up.json)
- [ ] A1 a lab that starts real Kaggle jobs, after the first real run was done by hand; then the other rungs
- [ ] A3/A4 policies, budgets, approvals: budgets, approvals and the order of things are in code; no rules per tenant yet
- [ ] A5 memory + quarantine + injection tests
- [ ] A2 lifecycle workflow + resume test
- [x] A6 MCP server: look and roll back (26 Dec 2026)
- [ ] A6 card as an MCP App, savings, start, OAuth (after B2)
- [ ] A7 A2A card
- [ ] A8 AG-UI + U6 timeline
- [ ] Autonomous slice run

## Phase 7: Platform and operations (days 57-62)

| Day | Step | Done when |
|---|---|---|
| 57 | Helm charts; kind cluster in Actions/Codespaces; ArgoCD apps | `helm install` + ArgoCD sync green in CI |
| 58 | Argo Rollouts for gateway and a CPU model server; rollback drill in CI | Drill job green on main |
| 59 | Redpanda + ClickHouse in kind; store driver swap tests (DuckDB ↔ ClickHouse) | Same tests pass on both |
| 60 | Chaos Mesh fail-open suite; k6 overhead tests | EVALS §2 fail-open + overhead rows filled |
| 61 | **K1/K2** Evidently drift + retrain triggers; **K3** MLflow registry + lineage | Planted drift triggers a ledger entry |
| 62 | **K4** FinOps + counterfactual accounting; Grafana dashboards; SLO alerts | Savings in three labelled views for DocuMind |

- [x] Helm + kind (26 Dec 2026, ADR-0014)
- [ ] ArgoCD
- [x] Rollback drill in CI (4.0 s, stand-in models)
- [ ] Argo Rollouts
- [ ] Redpanda + ClickHouse + driver tests
- [x] Chaos + k6 (26 Dec 2026: every chaos bar met; overhead met at 50 a second, 6 of 9 times at 200, missed at 1,000)
- [x] Records written many at a time, and before their text is scrubbed (28 Dec 2026, ADR-0014: under half of the processor time at 150 calls a second, and four long texts a second no longer hold up the counts)
- [ ] The recorder as a process of its own (what 1,000 a second need next: ADR-0014)
- [ ] K1/K2 drift + triggers
- [ ] K3 registry + lineage (engine done 26 Dec 2026, in the trace store instead of MLflow: ADR-0022; its screen and the first real model are left)
- [ ] K4 FinOps + dashboards + SLO alerts

## Phase 8: SaaS (days 63-69)

| Day | Step | Done when |
|---|---|---|
| 63 | **B1** multi-tenancy: RLS, row policies, adapter binding, cache salts; cross-tenant test suite | Every endpoint returns nothing cross-tenant |
| 64 | **B2** OIDC, RBAC, API keys; **U8** one-line connect onboarding | First trace on screen from a fresh account |
| 65 | **B3** Stripe metered + savings share (test mode) | Test invoices match metered rows |
| 66 | **B4** webhooks (signed), Slack app, n8n community node; **K5** weekly report | Signature verify test; node triggers |
| 67 | **C7/B5** retention, deletion workflow, lineage report; privacy page | Deletion completes with report; planted user's rows gone |
| 68 | **C2** Python and TS SDKs; OTLP + JSONL ingest; **B6** Agent Skill + docs | Fresh coding agent integrates via the skill |
| 69 | **U2/U5** trace explorer + opportunity board full design pass; **B7** WebMCP (P2, read-only) | Browser-checked; WebMCP tools in Chrome with flag |

- [ ] B1 multi-tenancy + cross-tenant suite
- [ ] B2 auth + RBAC + keys
- [ ] U8 onboarding
- [ ] B3 billing (test mode)
- [ ] B4 webhooks + Slack + n8n
- [ ] K5 weekly report
- [ ] C7/B5 retention + deletion + privacy page (retention, deletion and its report done 26 Dec 2026, deletion of a run and of all since a moment 29 Dec; DocuMind's page needs one more sentence before a model learns from real records)
- [ ] C2 spans and `run.tool`, which need a place on the server (Python and TypeScript SDKs, OTLP/JSONL ingest done 26 Dec 2026)
- [ ] B6 Agent Skill + docs (both written 28 Dec 2026; the exam is still to come: fresh agents that have only the skill connect sample apps)
- [ ] U2 trace explorer
- [ ] U5 opportunity board
- [ ] B7 WebMCP (P2)

## Phase 9: Public proof and launch (days 70-74)

| Day | Step | Done when |
|---|---|---|
| 70 | DocuMind frozen benchmark, once per promoted model; headline "X× at −Y points" computed from measured numbers | Both numbers published |
| 71 | **U7** public proof page rendered only from `results/` | Every number links to its file |
| 72 | Independent reviewer agents (given code, not opinions) on gateway, decision rule, tenancy, Engineer; fix findings | Findings and fixes listed |
| 73 | Case study: what was measured, what changed, what failed; fill DEFENSE numbers and failures | Linked from README |
| 74 | `v1.0.0`: release notes, README showcase, demo video in both themes, architecture diagram | **Milestone M6: launch** |

- [ ] DocuMind frozen benchmark (once per model)
- [ ] Headline number from measurements
- [ ] U7 proof page (the page exists since phase 1; the tau2 and dogfood results don't)
- [ ] Independent review + fixes
- [ ] Case study
- [ ] DEFENSE numbers + failures filled
- [ ] `v1.0.0` + showcase

---

## Milestones

| ID | Day | What |
|---|---|---|
| M1 | 18 | Live 60-second demo: capture → SFT → prove → shadow → canary → sabotage → rollback, in the web app |
| M2 | 26 | Three DocuMind slices with cards; CardioBot hard gates working |
| M3 | 36 | tau2 student vs teacher result (simulator), human set under way |
| M4 | 49 | Full ladder + serving + learned router |
| M5 | 56 | The Engineer runs a slice end to end by itself |
| M6 | 74 | v1.0.0 with public proof page and case study |

## What Chandan does

1. Approve the Kaggle share for Distill (≤ 12 GPU-h/week in heavy phases).
2. Create free accounts when their phase starts (Neon or Supabase, Upstash, Stripe test mode, Slack workspace); keys go
   only into `.env` files on E: or Space secrets, never into chat.
3. Say "push" for the DocuMind and CardioSense integration branches (Distill's own daily batches need no asking).
4. Label about 200 DocuMind items (day 20) and about 200 CardioBot items (day 23), which lets a judge in, and other
   items for every rate that judge is to give (ADR-0020). Play the user on 30 tau2 tasks for each agent, blind (from day
   36; about 3-4 hours in total).
5. Be the approver for every promotion in the demo and dogfood.
6. Check the Hinglish behaviour of the CardioBot student by ear.
7. Decide the open questions below.

## Open questions for Chandan

Answered 24 Dec 2026: Kaggle up to 12 GPU-h/week; public repo from day 1; the name stays Distill; DocuMind's privacy page
states the training use (its promises bind every ingest, see `CLAUDE.md`); CardioBot is shadow-only in v1; the prototype
runs on the `cs-hug/distill` Space ([ADR-0007](../../adr/0007-prototype-host.md)).

Still open:

1. **Teacher terms:** for the public demo, use only open-weight teachers (cleanest, the default until decided), or also
   show a frontier-teacher run under the licence gate?
2. **The 79.6-on-tau2 claim:** the cited paper (arXiv 2512.15943) is a 350M ToolBench result. Until a source is found it
   stays out of every document.
