# Distill: Data, Models, APIs and Licences

**Status:** the list for the whole product; each section says what is in use today · 25 Dec 2026 · "Verify" means not
confirmed from a primary source yet; check the LICENSE file or model card before first use and update this table.

**Rule:** non-commercial or restricted items are fine for the prototype only. Each row says what production would need.

## 1. Data Distill trains or evaluates on

**In use:** the synthetic traffic (recorded on 26 Dec 2026), DocuMind's test sets as an exclusion list,
the seeded PII set and spike A's chat set. **Planned:** the other rows. No trace of a real person has been taken in.

| Data | Source / link | Licence | Size | Used for | Production implication |
|---|---|---|---|---|---|
| DocuMind agent traces (real) | Captured by the Distill gateway; Langfuse history import | Chandan's own data; users' content under DocuMind's privacy page | small (personal project traffic) | D1 slices, goldens | DocuMind's privacy page has said since 24 Dec 2026 that traces may train DocuMind's own models, and its promises bind every use: scrubbed before storage, kept at most 90 days, deletions honoured, models never published |
| DocuMind traces (synthetic) | Traffic synthesiser (`backend/learning/kaggle/documind_traffic.py`) driving the real agent on 27 US government documents that no DocuMind benchmark or training set uses: 13 for every kind of question, 14 more for follow-ups, the last of which are only in the goldens. A document that fails to download is skipped, so the final count comes from the recording; gpt-oss-20b self-hosted | own | as needed (budgeted by GPU hours) | D1 volume | Labelled synthetic; reported separately |
| DocuMind's test sets: the frozen benchmark (54 questions + corpus) and its other eval questions | `documind-backend/evals` | own | 454 texts and the documents, registered as hashes | **Exclusion list**; the benchmark is also the final once-per-model check | Never trained on |
| CardioBot traces | Distill gateway on CardioBot's Groq path | own; CardioSense users' chat text | small | D2 | CardioSense privacy page update; health text is sensitive: scrub, short retention |
| CardioBot 300-question eval set | `cardiosense_ml/guide/eval` | own | 300 | Must-pass golden | Never trained on |
| tau2-bench tasks, tools, policies, user simulator | https://github.com/sierra-research/tau2-bench (τ-bench 2.0) | verify (third-party indexes say MIT) | airline/retail/telecom + new domains; task counts: verify per pinned version | D3 train/test, gym env | If MIT, fine; respect train/test split |
| BFCL V4 | https://gorilla.cs.berkeley.edu/leaderboard.html · `bfcl-eval` on PyPI | verify (Gorilla repo) | thousands of function-calling cases | Forgetting check, public number | Eval only |
| General tool-use / instruction mix for SFT | Candidates: a permissively licensed function-calling dataset (e.g. Salesforce xLAM-60k: verify licence, it has had CC-BY-NC terms), Glaive function calling v2 (verify), NVIDIA/HF open instruction sets (verify) | **verify each** | 10-60k rows | 10-20% mix to limit forgetting | Production needs a commercially usable mix; prefer Apache/MIT/CC-BY sets |
| Seeded PII set | Constructed: our own name lists + hand-written English, Hinglish and Devanagari sentences | own | 1,000 | C4 recall test; its test half is used up; a second, blind set was scored once on 26 Dec and is used up too | none |
| Names that are words | Constructed: conversations about people called Lucky, Honey or Baby, and questions about terms that look like names | own | 600 | C4, the scrubber's two mistakes; half for building, half scored once (26 Dec) and used up | none |
| Common words, by how many people are called that | SCOWL (Debian `wamerican`, `wbritish` and their `-small` lists, 2020.12.07); counts of names from Wikidata, among them 102,038 people from 18 countries in Africa, the US census of 1990 and the names of children in the USA since 1880 (R package `babynames` 1.0.1); how often a word is used as one from Open English WordNet 2024 | SCOWL's own free licence (notice in the file), CC0, public domain, CC0, CC BY 4.0 | 65,179 words | Part of the scrubber (ADR-0015) | None; the notice travels with the file |
| Names that are more a name than a word in Hindi written in Latin letters ("suman") | Names: as above, Wikidata, the census and babynames. Which of them are listed was decided by how often a word is written: Hindi subtitles (OpenSubtitles 2018, counted by https://github.com/hermitdave/FrequencyWords), read through the English Wiktionary; news in Latin letters (COMI-LINGUA, https://huggingface.co/datasets/LingoIITGN/COMI-LINGUA); posts (PHINC, https://zenodo.org/records/3605597); the training part of Hinglish-TOP | CC0 and public domain; **CC BY-SA 4.0**, CC BY-SA 4.0, CC BY 4.0, CC BY 4.0, Apache-2.0 | 51,743 names | Part of the scrubber (ADR-0015) | The list is under CC BY-SA 4.0 (notice in the file). Only word counts were taken from the texts, no sentence is in the repo |
| Words for people by what they do or are ("policyholder") | Open English WordNet 2024, https://en-word.net | CC BY 4.0 (notice in the file) | 6,790 words | Part of the scrubber (ADR-0015) | Name the source |
| Hindi words in Latin letters | English Wiktionary, extracted by https://kaikki.org (file of 30 Oct 2026), their English meanings looked up in Open English WordNet | **CC BY-SA 4.0** (notice in the file), CC BY 4.0 | 72,946 forms | Part of the scrubber (ADR-0015) | The list itself stays under CC BY-SA: whoever gets the file gets it under that licence. The code that reads it is not affected |
| Lines people wrote to assistants, with the people in them marked | MASSIVE 1.1 (https://github.com/alexa/massive), Hinglish-TOP (https://github.com/google-research-datasets/Hinglish-TOP-Dataset) | CC BY 4.0, Apache-2.0 | 16,432 English and 9,822 Hinglish lines | Only to measure the scrubber's rules while building; nothing of it is in the repo | None |
| Small public chat set | https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k | verify | about 2,000 conversations | Spike A only: does each candidate train on a T4? | Not used for any model we keep |
| Questions for the cache | Written by hand: rewordings, and near-misses with another number, name, person or order (`evals/cache/`) | own | 1,423 pairs in English, Hinglish and Hindi, and 1,110 in a second set by another writer | Test of false hits (EVALS §10) | None |
| WiCE | https://github.com/ryokamoi/wice at `ddeb6c1` | labels ODC-BY 1.0, the Wikipedia text CC BY-SA (its README, read 28 Dec 2026) | 1,316 test claims on 355 pages, 1,298 dev | Exam for claim checking; its dev part chooses the cuts (ADR-0026) | Eval only. Named as the source wherever a number of it is shown; its texts are never republished |
| DocuMind's made and hand-labelled claims | `documind-backend/training/m2_verifier/data` | own; the documents are public | 775 made, 72 labelled by hand, 900 of the training pairs for the cuts | The same exam | None |
| Human labels | Chandan (DocuMind, CardioBot, tau2 human-played set) | own | ~200 per family to admit a judge, others for each rate it gives, + 30 tau2 tasks × 2 agents | Judge calibration, PPI, sim2real | Customers label their own in the review queue |
| AppWorld (optional) | https://appworld.dev (verify) | verify | — | P2 comparison | Eval only |

## 2. Models

**In use:** GLiNER (the scrubber), gpt-oss-20b (the original, and the teacher) and Qwen3.5-0.8B and 2B (the first two
students, trained on recorded work on 28 Dec 2026; the 0.8B was turned down). Spike A also
tried Qwen3.5-4B, Gemma 4 E2B and Qwen3-4B-Instruct-2507, spike B Qwen3.5-9B. **Planned:** the others.

| Model | Link | Licence | Role | Production implication |
|---|---|---|---|---|
| Qwen3.5-0.8B / 2B / 4B (+ Base) | https://huggingface.co/Qwen/Qwen3.5-2B (and siblings) | Apache-2.0 (0.8B card confirmed; others per release coverage, verify each card) | Students | Fine commercially; keep NOTICE |
| Qwen3.5-9B | https://huggingface.co/Qwen/Qwen3.5-9B | Apache-2.0 (verify card) | Tutor for OPD | Fine |
| Gemma 4 E2B / E4B | https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/ | Apache-2.0 (from Gemma 4 on) | Second student family, still open: vLLM couldn't serve E2B on a T4 (ADR-0002) | Fine |
| Qwen3-4B-Instruct-2507 | Hugging Face `Qwen/Qwen3-4B-Instruct-2507` (verify) | Apache-2.0 (verify) | Fallback student | Fine |
| bge-m3 | Hugging Face `BAAI/bge-m3` | MIT (verify) | Signature embeddings (mining, router) | Fine |
| GLiNER multi PII v1 | https://huggingface.co/urchade/gliner_multi_pii-v1 | Apache-2.0 (card read 24 Dec 2026) | Finds names in English, Hinglish and Devanagari; chosen by a comparison of 8 models (`results/2026-12-24-name-models.json`) | Fine |
| MiniCheck (Flan-T5-Large, DeBERTa-v3-Large) | https://huggingface.co/lytang/MiniCheck-Flan-T5-Large (and sibling) | MIT (cards read 28 Dec 2026) | Checks claims: rung 1 of `verify` | Fine |
| FactCG-DeBERTa-v3-Large | https://huggingface.co/yaxili96/FactCG-DeBERTa-v3-Large | MIT (card read 28 Dec 2026) | The same | Fine |
| HHEM-2.1-Open | https://huggingface.co/vectara/hallucination_evaluation_model | Apache-2.0 (card read 28 Dec 2026) | The same | Runs code from its own repository, so its revision is pinned |
| Arch-Router-1.5B | https://huggingface.co/katanemo/Arch-Router-1.5B | **Custom Katanemo licence** ("other"; commercial use outside Katanemo's own Apache-2.0 products appears to need a separate licence: verify the official LICENSE) | Router baseline comparison only | Not shipped in production without a licence |
| RouteLLM routers | https://github.com/lm-sys/RouteLLM | Apache-2.0 (verify) | Router baselines | Fine |
| EAGLE-3 draft heads | per base model (e.g. vLLM's `qwen3_eagle3` support: https://docs.vllm.ai/en/latest/api/vllm/model_executor/models/qwen3_eagle3/) | per draft (verify) | Speculative decoding | Train our own drafts if licences unclear |

## 3. Teachers (models whose outputs we learn from)

**In use:** gpt-oss-20b, self-hosted, and the gate that enforces this table (L10). The gate reads
[config/teachers.json](../../config/teachers.json), which has the exact quote, the page and the date for each row; this
is the short version. All pages were read on 26 Dec 2026.

`yes`: the terms allow it and leave nothing to check. `no`: they forbid it. `ask`: it depends on something a person has
to vouch for, or the terms weren't read. `no` and `ask` need a file signed by the tenant, and a teacher that isn't in
the table is refused ([ADR-0016](../../adr/0016-who-may-teach.md)).

| Teacher | Where | Weights licence | What the terms say about training on outputs | Policy |
|---|---|---|---|---|
| gpt-oss-20b / 120b | self-hosted (llama.cpp on Kaggle) | Apache-2.0 | nothing | `yes`. Used for DocuMind's synthetic traffic, so nothing public depends on a provider's terms |
| Qwen3 0.6B to 8B, Qwen3.5 0.8B to 9B, Qwen3.8-27B (ten cards read) | self-hosted | Apache-2.0 | nothing | `yes` |
| DeepSeek-R1; V3-0324, V3.2, V4 Pro and Flash | self-hosted | MIT | R1's card allows "distillation for training other LLMs"; the others say nothing | `yes` |
| Mistral 7B v0.3, Small 3.2, Ministral 3 8B | self-hosted | Apache-2.0 | nothing | `yes` |
| Ministral 8B 2410 | self-hosted | Mistral AI Research License | outputs for non-commercial research only | `no` |
| Llama 3.1, 3.2, 3.3, 4 | self-hosted | Llama Community License | allowed, but the name of a model that is distributed or made available has to begin with "Llama" | `ask` |
| Llama 3 | self-hosted | Meta Llama 3 Community License | outputs may not improve any other language model | `no` |
| gpt-oss, Qwen3.8-27B | Groq (DocuMind, CardioBot) | Apache-2.0 | Groq's [services agreement](https://console.groq.com/docs/legal/services-agreement) (22 Jun 2026): outputs belong to the customer and training on them isn't ruled out, but §6.3(e) forbids using the service to "directly or indirectly, develop or improve products, services, or other offerings that are similar or compete with the Cloud Services" | `ask`: somebody signs that the model stays inside the tenant's own app and is never published or offered as a service. Anything wider uses the self-hosted path |
| Llama 3.1, 3.3 | Groq | Llama Community License | Groq's terms and Llama's | `ask` |
| OpenAI's models | OpenAI's API | closed | no models that compete with OpenAI's; private classifiers and fine-tuning at OpenAI are exempt | `no` |
| Claude | Anthropic's API | closed | no training on outputs without Anthropic's permission | `no` |
| Gemini | Gemini API, free and paid | closed | no models that compete with the service; on the free tier Google also uses prompts and answers itself | `no` |
| Gemini | Google Cloud | closed | output may not replace the use of a Google model or improve a similar one | `no` |
| DeepSeek | DeepSeek's API | MIT for the open versions | "training other models (such as model distillation)" is a named use | `yes` |
| Mistral | Mistral's API, commercial terms | differs by model | outputs are the customer's; only image outputs are limited | `yes` (text) |
| anything (Nemotron, Gemma `:free`, …) | OpenRouter | differs by model | its own terms forbid a competing service; the model's and the host's count too and weren't read | `ask` |

## 4. Software dependencies

**In use:**

| Dependency | Licence | Use |
|---|---|---|
| FastAPI, uvicorn, httpx, pydantic | MIT / BSD | gateway, API |
| DuckDB | MIT | prototype store |
| numpy | BSD | statistics |
| PyTorch, GLiNER | BSD / Apache-2.0 (verify) | finding names |
| TRL | Apache-2.0 | SFT; later GRPO, GKD/GOLD (experimental namespace) |
| PEFT, Transformers (v5 for Qwen3.5) | Apache-2.0 | LoRA |
| vLLM | Apache-2.0 | serving the student on a T4 (Kaggle jobs) |
| gepa | MIT | better instructions for the small model, in one Kaggle job; nothing in the workspace needs it |
| llama.cpp | MIT | the self-hosted teacher; GGUF serving on a CPU |
| Next.js 16, React 19 | MIT | web app |

Temporal and chDB were tried in spike C only.

**Planned:**

| Dependency | Licence | Use |
|---|---|---|
| LiteLLM (as a library, for provider translation) | MIT (verify; enterprise folder separate) | gateway adapters |
| Unsloth | Apache-2.0 (verify) | memory-efficient training on T4 |
| OpenPipe ART (alternative GRPO path) | Apache-2.0 | agent RL, credited if used |
| Prime Intellect `verifiers` | MIT (PyPI classifier; verify repo) | an adapter for our environments, run in GitHub Actions only |
| Inspect AI | MIT | eval harness |
| promptfoo / PyRIT | MIT / MIT | red team |
| SGLang | Apache-2.0 | serving alternative |
| XGrammar | Apache-2.0 | structured output |
| AutoAWQ / llm-compressor | MIT / Apache-2.0 (verify which is maintained) | AWQ quantisation |
| HDBSCAN, UMAP-learn | BSD-3 | mining |
| LightGBM | MIT | distillability predictor |
| scikit-learn, scipy | BSD | router baseline |
| Evidently | Apache-2.0 | drift |
| DVC | Apache-2.0 | dataset versioning |
| Temporal (server, Python SDK) | MIT | workflows |
| OPA | Apache-2.0 | policy |
| ClickHouse | Apache-2.0 | trace store |
| Postgres + pgvector | PostgreSQL / PostgreSQL | control plane |
| Redis | Licence changed in 2024-25 (RSAL/SSPL, then AGPL option for Redis 8: verify) | limits, and a cache for several gateways; Valkey (BSD) is the drop-in if licence matters |
| Redpanda | BSL 1.1 (source-available; verify) | event bus; Apache Kafka (Apache-2.0) is the alternative |
| Langfuse | MIT core (ClickHouse-owned since Jan 2026) | Engineer's own traces |
| OpenTelemetry SDKs, Collector | Apache-2.0 | telemetry |
| Prometheus, Grafana, Tempo, Loki | Apache-2.0 / AGPL-3.0 (Grafana, Tempo, Loki: verify) | observability; AGPL is fine for internal use, matters only if we modify and offer as a service |
| Kubernetes, Helm, ArgoCD, Argo Rollouts, Kueue, Chaos Mesh, k6 | Apache-2.0 (k6: AGPL-3.0, verify) | infra |
| Terraform | BSL 1.1 (OpenTofu MPL-2.0 is the alternative) | IaC |
| Vault | BSL 1.1 (OpenBao MPL-2.0 alternative) | secrets |
| MCP Python/TS SDKs | MIT (verify) | MCP server |
| A2A SDK, AG-UI | Apache-2.0 / MIT (verify) | agent interop |
| Stripe SDK | MIT | billing |

## 5. APIs and accounts

**In use:** Kaggle, GitHub Actions and one Hugging Face Space; Groq, Gemini and OpenRouter only for tests (recorded
requests, spike B). The workflow for GitHub Pages exists. **Planned:** the others.

| Service | Tier | Card needed? | Used for |
|---|---|---|---|
| Kaggle | free, ~30 GPU-h/week shared across projects | no | training, benchmarks |
| Groq, Gemini (AI Studio), OpenRouter `:free` | free | no | judges, labeller, Engineer planner; rung 1, if one of their models qualifies |
| Hugging Face (Spaces, private datasets, Hub) | free | no | gateway/API host, CPU serving, snapshots, model hosting |
| GitHub Pages | free | no | web app |
| Neon or Supabase | free | no | Postgres |
| Upstash | free | no (verify) | Redis |
| GitHub Actions / Codespaces | free (public repos; Codespaces monthly quota) | no | kind cluster, CI, drills |
| Grafana Cloud / Langfuse Cloud | free | no | observability |
| Stripe | test mode | no | billing prototype |
| Slack | free workspace | no | alerts |

## 6. Data handling rules

- Customer data is scrubbed before storage; training text uses surrogates; display text uses tags. What the scrubber
  doesn't find yet, home addresses and birth dates in a sentence among it, is in TRD §7.4.
- Anything that holds traces of people is kept for at most 90 days: the store, training sets made from it, and copies on
  Kaggle.
- Data on Kaggle is **private** and contains only Chandan's own (DocuMind, CardioSense, synthetic, tau2) data in the
  prototype. No third-party customer data goes to Kaggle, ever; production trains in the tenant's region on Distill's
  own GPUs.
- Every dataset comes with a report (source, settings, what was removed and why) and a hash. Planned: its window and
  licence.
