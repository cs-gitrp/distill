# Distill

**An agent that makes other AI agents about 10x cheaper, and proves it before it touches traffic.**

**Status: Phase 0, foundations** (plan written 24 Dec 2026; progress in [PLAN](docs/product/PLAN.md)). Every number in these documents is a target unless it
links to a results file.

## The pitch

A company's agent runs on frontier models (GPT, Claude, Gemini) and costs too much, because most of its calls are the
same small jobs repeated. Distill sits in front of the agent as an OpenAI-compatible gateway and records every run. It
groups the runs into task types, finds the ones a small model could take over, and climbs a cheapest-first ladder:
cache, a cheaper existing model, a better prompt (DSPy GEPA), then training: SFT, GRPO inside RL environments rebuilt
from the recorded runs, and on-policy distillation. It proves the small model is not worse on held-out real work with a
pass bar written before training, then shadows it, canaries it and rolls back automatically if quality slips. Distill
is itself an autonomous agent (an "AI post-training engineer") running on durable Temporal workflows; a human approves
every promotion. Its first two customers are Chandan's own apps, DocuMind and CardioSense, and its public proof is
tau2-bench.

## The 60-second demo

| Time | What you see |
|---|---|
| 0-10 s | The still room: DocuMind's live traffic flows through copper pipes; two brass gauges show "would have cost" and "did cost". |
| 10-20 s | The cuts: "rewrite a follow-up question" is a big share of calls; its vial is nearly full (likely distillable), with the ₹/month it could save. |
| 20-32 s | The Engineer's logbook types itself: cheaper model tried (failed bar), prompt optimisation tried (failed), SFT run on Kaggle (passed). Each entry stamped PRE-REGISTERED before RESULT. |
| 32-42 s | Side-by-side replay: the same question through the original and the distilled agent; same steps, same answer, the distilled lane finishes first and its meter stops far lower. |
| 42-50 s | The proof sheet: δ line first, then the interval settles above it; must-pass cases tick; the approver turns the key; shadow → 1% → 5%. |
| 50-60 s | Pull the sabotage lever: a broken model goes in at 5%; the valve turns red, swings back by itself within seconds; Slack pings; the gauges dip and recover. |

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
  non-inferiority → canary with rollback) with a public tau2-bench result.

## The documents

| File | What's in it |
|---|---|
| [PRD.md](docs/product/PRD.md) | Vision, evidence, personas, principles, every feature with ID/priority/acceptance, wow moments, metrics, competitors |
| [TRD.md](docs/product/TRD.md) | Architecture (diagrams), every component, models and training, agent design, data model, APIs, MCP/A2A, infra, observability, security/DPDP, billing, risks |
| [PLAN.md](docs/product/PLAN.md) | 74 day-level steps in 10 phases, the 60-second demo first (day 18), tick boxes, milestones, what Chandan does, open questions |
| [EVALS.md](docs/product/EVALS.md) | Every metric, pre-registered pass bars, the non-inferiority rule and sample sizes, judges, tau2/BFCL protocol, CI gates |
| [DATA.md](docs/product/DATA.md) | Every dataset, model, teacher, dependency and API with licence and production implications |
| [DEFENSE.md](docs/product/DEFENSE.md) | 30-second pitch, original vs reused, the 15 hardest questions with answers, numbers to fill, glossary |
| [DESIGN.md](docs/product/DESIGN.md) | Visual identity (the still house), signature screens, motion, every state |
| [adr/](adr/) | 0001 tutor ladder · 0002 student choice · 0003 trace store · 0004 gateway language · 0005 human approval · 0006 cheapest first · 0007 prototype host (open) |

## Stack at a glance

Python 3.12 / FastAPI gateway and control plane · Temporal · OPA · ClickHouse (DuckDB in the prototype) · Postgres +
pgvector · Redis/RedisVL · Redpanda · Presidio · bge-m3 + HDBSCAN · TRL + Unsloth (SFT, GRPO, GKD) · Prime Intellect
`verifiers` · DSPy GEPA · Inspect AI · vLLM multi-LoRA, llama.cpp GGUF, XGrammar, EAGLE-3, AWQ · MLflow · Evidently ·
Qwen3.5 / Gemma 4 students · tau2-bench (τ-bench 2.0) + BFCL · Next.js 16 / React 19 · MCP (2026-07-28) + A2A + AG-UI ·
OTel GenAI → Prometheus/Grafana/Tempo/Loki + Langfuse · Kubernetes, Helm, Terraform, ArgoCD, Argo Rollouts, Chaos Mesh,
k6 · Stripe metered billing · Slack, n8n, webhooks. Prototype runs for ₹0 on Kaggle T4, GitHub Actions, free Spaces,
free LLM tiers and Vercel.

Distill builds the first pieces of Meridian, a platform shared by Chandan's projects: the gateway, the eval runner and
the training pipeline live here first and move out when a second project needs them.
