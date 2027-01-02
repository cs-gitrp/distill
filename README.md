# Distill

**An agent being built to make other AI agents much cheaper, and to prove it before it touches traffic.** The target is
at least 5x on the jobs a small model takes over; the stretch goal is 10x. The bar for each job, fixed before any
result: at most a third of the original's cost, and at most 3 points worse.

**Status: phase 1 of 9, the first slice** (29 Dec 2026, [plan](docs/product/PLAN.md)). The first small model has been
trained and has sat its exam, and **it was turned down**: it breaks 4 of the 36 cases that nobody may miss. On quality
alone the answer would have been "can't tell yet": it finds the right part of the document 3.8 points less often (95%
interval: 1.3 to 6.4; the bar wants it surely under 3). Asked one question at a time it is as quick as the original (95 in
100 answers within 0.18 s), and on a machine that never stands idle a question would cost 16% as much
([everything measured](results/2026-12-29-documind-rewrite-e2d40fea1f81.json),
[what it says](docs/product/EVALS.md)). So there is no saving to show yet. Every other saving, quality or speed number in
these documents is a target unless its source is named.

## The idea

A company's agent runs on frontier models (GPT, Claude, Gemini) and costs too much, because most of its calls are the
same small jobs repeated. Distill sits in front of the agent and records every run.

The full plan: find the jobs a small model could take over and try the cheapest fix first: a cache, a cheaper model, a
better prompt, and only then training (SFT, then RL in environments rebuilt from the recorded runs, then on-policy
distillation). The small model takes an exam on held-out work whose pass mark was written down first. Then it gets one
question in a hundred, then more, and the original takes over again the moment something breaks. A person approves every
promotion.

The first customer will be Chandan's own app [DocuMind](https://github.com/cs-gitrp/documind-backend): the link is
written and off by default. CardioSense and a public result on tau2-bench come later.

## What works today

- **The gateway.** Change one URL and an OpenAI-style app goes through Distill: [100 of 100 recorded
  requests](backend/gateway/tests/test_conformance.py) come back identical to a direct call. If Distill's store, router
  or small model fails, the original model still answers.
- **The memory.** Calls are joined into runs, and the personal details it finds are replaced before anything is stored.
  In a blind test on 26 Dec it found [743 of 750](results/2026-12-26-c4-second-set.json) of them, in made-up sentences.
  It still misses some people whose name is also a word, like Joy or April, when it is in small letters: a third blind
  test on 29 Dec found [89.6% of those mentions, and the bar is 95%](results/2026-12-29-c4-names-that-are-words-3.json).
  It also takes ordinary words for people, mostly in Hindi: it changed something in 231 of 600 conversations that were
  written to mislead it. Home addresses and birth dates in a sentence aren't looked for yet. Records go after 90 days at most, or at once when a person, conversation or document is
  deleted.
- **The exam.** A decision rule that answers yes, no or "can't tell yet", an evidence card, a guard that keeps test
  questions out of training, and a hash-chained [logbook](results/ledger.jsonl).
- **The hand-over.** Shadow copies, then 1% → 5% → 25% → 50% → 100%, with automatic rollback. It watches whether the app
  can read an answer, errors, hand-backs and speed, and asks the live model some thirty questions it must get right, on
  every step and then every hour. An answer somebody got that reads well and is wrong goes **unnoticed** for now.
- **The web app**, where you play the small model. It has no public address yet: `cd frontend/web`, `npm install`,
  `npm run dev`.

**How it got there.** The [cheaper steps](adr/0024-fixes-without-training.md) came first. Of the ready-made models that
are cheap enough, none might be asked (two may be since 29 Dec, once somebody pays for the questions), and better instructions for an untrained small one weren't enough: 26 of 36 must-pass cases right, where all are
needed. Then two small models were trained on DocuMind's follow-up questions, and the one that was quick enough sat the
exam once ([how it is picked](adr/0025-two-students-and-shorter-replies.md)).

**Next:** a second round with better lessons and new exam questions. The first student still hands on questions like "when do they
do that?" as they came. The untrained model did the same, word for word, and training didn't cure it.

## The 60-second demo (the goal)

| Time | What you will see | Today |
|---|---|---|
| 0-10 s | A film from one bead (a million parameters) to a giant of [20,915](docs/product/DESIGN.md), the original model. You are the small one, with 873. | Works |
| 10-20 s | The jobs: "rewrite a follow-up question" is a big share of calls, and this is the ₹/month a small model could save. | Not built |
| 20-32 s | The logbook: what was tried, what failed, what passed. Each test announced before its result. | Works: ten entries, the first student's exam among them |
| 32-42 s | The replay: every token the original reads rains on its head and the bill grows on its belly. Then the small model answers the same question, with its own bill. | The original's half |
| 42-50 s | The proof: the bar hangs first and can't be pulled down, then the small model jumps. A person says yes. | Works, and the first one to jump didn't make it |
| 50-60 s | Break it: a broken model goes in at 5%, is caught and sent off, and the giant takes over. | Works, with simulated answers |

## Why it matters

- Model routing and cost are now a named job: Razorpay's Lead AI Engineer role covers "intelligent model routing, cost
  optimization, and quality observability" (https://portfoliojobs.tcv.com/companies/razorpay/jobs/73615773-lead-ai-engineer).
- Small models can take over narrow agent work: agent distillation into 0.5-3B models
  (https://arxiv.org/abs/2505.17612), and trace-trained classifiers that cut agent cost 85-91% on AppWorld
  (https://arxiv.org/abs/2602.16429).
- The market is consolidating: CoreWeave bought OpenPipe, Rubrik bought Predibase, and CoreWeave has a private-preview
  distillation product that documents SFT and gradual rollout but not agent environments or RL
  (https://docs.coreweave.com/model-distillation/overview).
- A search on 24 Dec 2026 found no open pipeline doing the whole loop (traces → RL environments → SFT/GRPO/OPD → proven
  non-inferiority → canary with rollback) with a public tau2-bench result. That is the gap Distill aims at.

## The documents

They describe the whole product; "Built" and "Planned" lines say which part exists.

| File | What's in it |
|---|---|
| [PRD.md](docs/product/PRD.md) | Vision, evidence, personas, principles, every feature with ID/priority/acceptance, wow moments, metrics, competitors |
| [TRD.md](docs/product/TRD.md) | Architecture (diagrams), every component, models and training, agent design, data model, APIs, MCP/A2A, infra, observability, security/DPDP, billing, risks |
| [PLAN.md](docs/product/PLAN.md) | 74 day-level steps in 10 phases, the 60-second demo first (day 18), tick boxes, milestones, what Chandan does, open questions |
| [EVALS.md](docs/product/EVALS.md) | Every metric, pre-registered pass bars, the non-inferiority rule and sample sizes, judges, tau2/BFCL protocol, CI gates |
| [DATA.md](docs/product/DATA.md) | Every dataset, model, teacher, dependency and API with licence and production implications |
| [DEFENSE.md](docs/product/DEFENSE.md) | 30-second pitch, original vs reused, the 15 hardest questions with answers, numbers to fill, what failed, glossary |
| [DESIGN.md](docs/product/DESIGN.md) | Visual identity (two creatures made of beads, at true scale), the pages, motion, every state |
| [adr/](adr/) | 0001 tutor ladder · 0002 student choice · 0003 trace store · 0004 gateway language · 0005 human approval · 0006 cheapest first · 0007 prototype host · 0008 what an approval covers · 0009 an exam that catches a wrong model · 0010 the agent harness |

## Stack

**In the code today:** Python 3.12, FastAPI, httpx, DuckDB, numpy · GLiNER (names) · TRL + PEFT, vLLM and llama.cpp in
Kaggle T4 jobs · Qwen3.5-0.8B and 2B as students, gpt-oss-20b as the teacher · Next.js 16 / React 19 and plain WebGL · GitHub
Actions · one free Hugging Face Space. It costs ₹0 to run.

**Planned:** Temporal · OPA · ClickHouse · Postgres + pgvector · Redis · Redpanda · bge-m3 + HDBSCAN · Unsloth,
GRPO, GKD · Inspect AI · multi-LoRA serving, XGrammar, EAGLE-3, AWQ ·
Evidently · tau2-bench + BFCL · MCP, A2A, AG-UI · OpenTelemetry → Prometheus/Grafana/Tempo/Loki, Langfuse · Kubernetes,
Helm, Terraform, ArgoCD, Argo Rollouts, Chaos Mesh, k6 · Stripe · Slack, n8n, webhooks.

To run the checks: `cd backend && uv sync`, then `bash tools/check.sh`. How the repo is laid out:
[AGENTS.md](AGENTS.md).

Distill builds the first pieces of Meridian, a platform to be shared by Chandan's projects: the gateway, the eval runner
and the training pipeline live here first and move out when a second project needs them.
