# Distill: Data, Models, APIs and Licences

**Status:** planned · 24 Dec 2026 · "Verify" means not confirmed from a primary source in this planning pass; check the
LICENSE file or model card before first use and update this table.

**Rule:** non-commercial or restricted items are fine for the prototype only. Each row says what production would need.

## 1. Data Distill trains or evaluates on

| Data | Source / link | Licence | Size | Used for | Production implication |
|---|---|---|---|---|---|
| DocuMind agent traces (real) | Captured by the Distill gateway; Langfuse history import | Chandan's own data; users' content under DocuMind's privacy page | small (personal project traffic) | D1 slices, goldens | DocuMind's privacy page must say traces may train DocuMind's own models; scrubbed before storage |
| DocuMind traces (synthetic) | Traffic synthesiser (`backend/learning/kaggle/documind_traffic.py`) driving the real agent on 13 US government documents that no DocuMind benchmark or training set uses; gpt-oss-20b self-hosted | own | as needed (budgeted by GPU hours) | D1 volume | Labelled synthetic; reported separately |
| DocuMind frozen benchmark (54 questions + corpus) | `documind-backend/evals/benchmark` | own | 54 questions | **Exclusion list**; final once-per-model check | Never trained on |
| CardioBot traces | Distill gateway on CardioBot's Groq path | own; CardioSense users' chat text | small | D2 | CardioSense privacy page update; health text is sensitive: scrub, short retention |
| CardioBot 300-question eval set | `cardiosense_ml/guide/eval` | own | 300 | Must-pass golden | Never trained on |
| tau2-bench tasks, tools, policies, user simulator | https://github.com/sierra-research/tau2-bench (τ-bench 2.0) | verify (third-party indexes say MIT) | airline/retail/telecom + new domains; task counts: verify per pinned version | D3 train/test, gym env | If MIT, fine; respect train/test split |
| BFCL V4 | https://gorilla.cs.berkeley.edu/leaderboard.html · `bfcl-eval` on PyPI | verify (Gorilla repo) | thousands of function-calling cases | Forgetting check, public number | Eval only |
| General tool-use / instruction mix for SFT | Candidates: a permissively licensed function-calling dataset (e.g. Salesforce xLAM-60k: verify licence, it has had CC-BY-NC terms), Glaive function calling v2 (verify), NVIDIA/HF open instruction sets (verify) | **verify each** | 10-60k rows | 10-20% mix to limit forgetting | Production needs a commercially usable mix; prefer Apache/MIT/CC-BY sets |
| Seeded PII set | Constructed: Faker `en_IN` + hand-written Hinglish and Devanagari snippets | own | 1,000 | C4 recall test | none |
| Paraphrase / near-miss cache set | Constructed from DocuMind questions with numbers/entities swapped | own | 500 pairs | Cache false-hit test | none |
| Human labels | Chandan (DocuMind, CardioBot, tau2 human-played set) | own | ~200 per family + 30 tau2 tasks × 2 agents | Judge calibration, PPI, sim2real | Customers label their own in the review queue |
| AppWorld (optional) | https://appworld.dev (verify) | verify | — | P2 comparison | Eval only |

## 2. Models

| Model | Link | Licence | Role | Production implication |
|---|---|---|---|---|
| Qwen3.5-0.8B / 2B / 4B (+ Base) | https://huggingface.co/Qwen/Qwen3.5-2B (and siblings) | Apache-2.0 (0.8B card confirmed; others per release coverage, verify each card) | Students | Fine commercially; keep NOTICE |
| Qwen3.5-9B | https://huggingface.co/Qwen/Qwen3.5-9B | Apache-2.0 (verify card) | Tutor for OPD | Fine |
| Gemma 4 E2B / E4B | https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/ | Apache-2.0 (from Gemma 4 on) | Second student family | Fine |
| Qwen3-4B-Instruct-2507 | Hugging Face `Qwen/Qwen3-4B-Instruct-2507` (verify) | Apache-2.0 (verify) | Fallback student | Fine |
| bge-m3 | Hugging Face `BAAI/bge-m3` | MIT (verify) | Signature embeddings (mining, router, cache) | Fine |
| GLiNER multi PII v1 | https://huggingface.co/urchade/gliner_multi_pii-v1 | Apache-2.0 (card read 24 Dec 2026) | Finds names in English, Hinglish and Devanagari; chosen by a comparison of 8 models (`results/2026-12-24-name-models.json`) | Fine |
| Arch-Router-1.5B | https://huggingface.co/katanemo/Arch-Router-1.5B | **Custom Katanemo licence** ("other"; commercial use outside Katanemo's own Apache-2.0 products appears to need a separate licence: verify the official LICENSE) | Router baseline comparison only | Not shipped in production without a licence |
| RouteLLM routers | https://github.com/lm-sys/RouteLLM | Apache-2.0 (verify) | Router baselines | Fine |
| EAGLE-3 draft heads | per base model (e.g. vLLM's `qwen3_eagle3` support: https://docs.vllm.ai/en/latest/api/vllm/model_executor/models/qwen3_eagle3/) | per draft (verify) | Speculative decoding | Train our own drafts if licences unclear |

## 3. Teachers (models whose outputs we learn from)

| Teacher | Where | Weights licence | Output-use terms | Distill policy |
|---|---|---|---|---|
| gpt-oss-120b / 20b | Groq free tier (DocuMind's main) | Apache-2.0 | Groq's [services agreement](https://console.groq.com/docs/legal/services-agreement) (22 Jun 2026, read 24 Dec 2026): outputs belong to the customer and training on them isn't ruled out, but §6.3(e) forbids using the service to "directly or indirectly, develop or improve products, services, or other offerings that are similar or compete with the Cloud Services" | `yes`, only for a model that runs inside the tenant's own app and is never published or offered as a model service. Anything wider uses the self-hosted path |
| gpt-oss-20b, self-hosted | llama.cpp on Kaggle | Apache-2.0 | none beyond the licence | `yes`. Used for DocuMind's synthetic traffic, so nothing public depends on a provider's terms |
| Qwen3.8-27B | Groq (DocuMind, CardioBot) | verify (Qwen3.8 licence) | Groq: as above | `unknown` until its licence is read |
| Gemini 3.5 flash-lite | Google AI Studio free tier | closed | Google's API terms restrict using outputs to develop competing models (verify current wording); free tier may use prompts to improve Google products (noted in DocuMind's router) | **blocked by default** in the licence gate |
| Nemotron, Gemma via OpenRouter `:free` | OpenRouter | NVIDIA Open Model Licence / Apache-2.0 (verify) | OpenRouter + upstream terms: verify | per model |
| GPT / Claude / Gemini (customers' frontier) | Customer's own keys | closed | OpenAI, Anthropic and Google terms each restrict using outputs to build competing models (verify current wording) | **blocked by default**; tenant override records their legal basis (e.g. narrow internal task model), shown on every model card |

## 4. Software dependencies

| Dependency | Licence | Use |
|---|---|---|
| FastAPI, uvicorn, httpx, pydantic | MIT / BSD | gateway, API |
| LiteLLM (as a library, for provider translation) | MIT (verify; enterprise folder separate) | gateway adapters |
| TRL | Apache-2.0 | SFT, GRPO, GKD/GOLD (experimental namespace) |
| Unsloth | Apache-2.0 (verify) | memory-efficient training on T4 |
| PEFT, Transformers (v5 for Qwen3.5) | Apache-2.0 | LoRA |
| OpenPipe ART (alternative GRPO path) | Apache-2.0 | agent RL, credited if used |
| Prime Intellect `verifiers` | MIT (PyPI classifier; verify repo) | environments |
| OpenEnv | verify (maintainer and licence) | env interop |
| DSPy (GEPA) | MIT | prompt optimisation |
| Inspect AI | MIT | eval harness |
| promptfoo / PyRIT | MIT / MIT | red team |
| vLLM | Apache-2.0 | serving |
| SGLang | Apache-2.0 | serving alternative |
| XGrammar | Apache-2.0 | structured output |
| llama.cpp | MIT | GGUF CPU serving |
| AutoAWQ / llm-compressor | MIT / Apache-2.0 (verify which is maintained) | AWQ quantisation |
| HDBSCAN, UMAP-learn | BSD-3 | mining |
| LightGBM | MIT | distillability predictor |
| scikit-learn, numpy, scipy | BSD | stats, router baseline |
| Evidently | Apache-2.0 | drift |
| MLflow | Apache-2.0 | registry |
| DVC | Apache-2.0 | dataset versioning |
| Temporal (server, Python SDK) | MIT | workflows |
| OPA | Apache-2.0 | policy |
| ClickHouse / chDB | Apache-2.0 | trace store |
| DuckDB | MIT | prototype store |
| Postgres + pgvector | PostgreSQL / PostgreSQL | control plane |
| Redis / RedisVL | Redis licence changed in 2024-25 (RSAL/SSPL, then AGPL option for Redis 8: verify); RedisVL MIT | cache, limits; Valkey (BSD) is the drop-in if licence matters |
| Redpanda | BSL 1.1 (source-available; verify) | event bus; Apache Kafka (Apache-2.0) is the alternative |
| Langfuse | MIT core (ClickHouse-owned since Jan 2026) | Engineer's own traces |
| OpenTelemetry SDKs, Collector | Apache-2.0 | telemetry |
| Prometheus, Grafana, Tempo, Loki | Apache-2.0 / AGPL-3.0 (Grafana, Tempo, Loki: verify) | observability; AGPL is fine for internal use, matters only if we modify and offer as a service |
| Kubernetes, Helm, ArgoCD, Argo Rollouts, Kueue, Chaos Mesh, k6 | Apache-2.0 (k6: AGPL-3.0, verify) | infra |
| Terraform | BSL 1.1 (OpenTofu MPL-2.0 is the alternative) | IaC |
| Vault | BSL 1.1 (OpenBao MPL-2.0 alternative) | secrets |
| Next.js 16, React 19 | MIT | web app |
| MCP Python/TS SDKs | MIT (verify) | MCP server |
| A2A SDK, AG-UI | Apache-2.0 / MIT (verify) | agent interop |
| Faker | MIT | surrogates |
| Stripe SDK | MIT | billing |

## 5. APIs and accounts

| Service | Tier | Card needed? | Used for |
|---|---|---|---|
| Kaggle | free, ~30 GPU-h/week shared across projects | no | training, benchmarks |
| Groq, Gemini (AI Studio), OpenRouter `:free` | free | no | judges, labeller, Engineer planner, GEPA reflection, rung 1 |
| Hugging Face (Spaces, private datasets, Hub) | free | no | gateway/API host, CPU serving, snapshots, model hosting |
| Vercel | hobby | no | web app |
| Neon or Supabase | free | no | Postgres |
| Upstash | free | no (verify) | Redis |
| GitHub Actions / Codespaces | free (public repos; Codespaces monthly quota) | no | kind cluster, CI, drills |
| Grafana Cloud / Langfuse Cloud | free | no | observability |
| Stripe | test mode | no | billing prototype |
| Slack | free workspace | no | alerts |

## 6. Data handling rules

- Customer data is scrubbed before storage; training text uses surrogates; display text uses tags.
- Scrubbed datasets pushed to Kaggle are **private** Kaggle datasets and contain only Chandan's own (DocuMind,
  CardioSense, synthetic, tau2) data in the prototype. No third-party customer data goes to Kaggle, ever; production
  trains in the tenant's region on Distill's own GPUs.
- Every dataset has a card: source, window, filters, hashes, licence, exclusions applied.
