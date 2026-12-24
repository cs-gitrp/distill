# Distill: How to Defend It

**For interviews.** Plain answers first, detail after. Numbers marked *(to fill)* come only from real runs in
`results/`; never say a number that isn't there.

## 1. The 30-second pitch

"Companies run their AI agents on frontier models, and most of those calls are the same small jobs repeated. Distill
sits in front of the agent as an OpenAI-compatible gateway, records every run, finds the jobs a small model could do,
and tries the cheapest fix first: a cache, a cheaper model, a better prompt, and only then training: SFT, then RL inside
environments rebuilt from the real runs, then on-policy distillation. It proves the small model is not worse on
held-out real work using a pass bar written before training, with confidence intervals. Then it shadows, canaries and
rolls back automatically if quality drops. A human approves every promotion. I dogfooded it on my own two apps,
DocuMind and CardioSense, and measured it publicly on tau2-bench."

**One line:** "An AI post-training engineer that makes other agents cheaper, and proves it before it touches traffic."

## 2. What is original and what is reused

| Part | Reused (credited) | What I built |
|---|---|---|
| Gateway | LiteLLM's provider translation (MIT), FastAPI/httpx | Capture, BYOK, run stitching, slice lookup, routing, shadow mirror, fail-open, metering |
| PII | Microsoft Presidio (MIT), Faker | India recognisers (Aadhaar checksum, PAN, UPI, IFSC), surrogate-vs-tag design, seeded test set |
| Mining | bge-m3, UMAP, HDBSCAN | Call signatures, stable incremental slices, quarantined labeller, distillability score with "can't tell" |
| Environments | Prime Intellect `verifiers` format, tau2's gym | Building envs from production traces with fidelity levels F0-F4 and measured replay fidelity |
| Training | TRL (SFT, GRPO, GKD), Unsloth, PEFT; ART as an alternative | The ladder, reward library, tutor ladder for closed teachers, Kaggle runner on Temporal, stop rules |
| Prompt optimisation | DSPy GEPA | Using it as a rung with the slice's reward |
| Evals | Inspect AI, promptfoo, PyRIT, tau2-bench, BFCL | Non-inferiority decision rule, golden builder, judge calibration with PPI, the evidence card, contamination guard |
| Serving | vLLM, llama.cpp, XGrammar, EAGLE-3 | Per-tenant adapter binding, cache salts, escalation, risk-controlled router |
| Rollout | Argo Rollouts, Temporal | Slice-level canary with analysis rules, sabotage drill |
| The Engineer | Shared harness, Temporal, OPA | Action set, budgets, ledger memory, dual-LLM isolation, approval points |
| Ideas | Thinking Machines OPD, Rubrics-as-Rewards, GEPA, Arch-Router, RouteLLM, conformal risk control, PPI, TabAgent, Agent Distillation | Putting them into one loop that runs by itself and refuses to promote without proof |

## 3. The hardest questions

**1. "Why not just use a cheaper API model?"**
Often you should, and Distill checks that first: rung 1 of the ladder tries cheaper hosted models on the slice before
any training, and the result is kept. Training wins when the job is narrow and high-volume: a 2-4B model that only
does "rewrite this follow-up" can match a large model on that job, runs on a cheap GPU or even a CPU, and is yours (no
price changes, no rate limits, no data leaving). The evidence card shows the cheaper-API baseline next to the student,
so the answer is measured per slice, not argued.

**2. "How do you know the small model is as good?"**
Four things. (a) Held-out real work: the golden set is the latest week of runs from other end users, never trained on.
(b) A non-inferiority test: the lower bound of the 95% paired-bootstrap interval of (student − current) must be above
−δ, with δ written in the ledger before training. (c) Must-pass cases (safety, money) must all pass, regardless of the
average. (d) Then shadow and canary on live traffic with automatic rollback. If the golden set is too small to prove the
margin, it says "can't tell yet" and won't promote. I can show the sample-size table: proving a 3-point margin with 10%
disagreement needs about 870 tasks.

**3. "What about reward hacking?"**
Expected, so it's designed for. The training judge and the evaluation judge are different model families, and the eval
judge is calibrated against human labels (κ ≥ 0.7). Rewards are mostly verifiable (right tool, right arguments, final
state, schema). There's a length/cost penalty so verbosity doesn't pay. Every 50 steps I check the dev golden set; if
reward rises while dev quality is flat or falling twice, training stops and keeps the best checkpoint. And promotion
never relies on the training reward: only on goldens and live checks.

**4. "What if traces contain PII?"**
Scrubbed before anything is stored. Presidio plus Indian recognisers (Aadhaar with its checksum, PAN, UPI IDs, phone
numbers). Two versions: tags for display, realistic fake values for training, so the model learns natural text and never
sees the real values. Raw events live only in memory and a 24-hour encrypted queue. Each tenant's data trains only that
tenant's models. Deletion walks a lineage graph and retrains or retires any model that used the data; I don't claim
"unlearning".

**5. "Tool replay is unrealistic."**
Agreed, which is why every environment says how real it is. Read-only tools run live (DocuMind's retrieval runs for
real). Exact replays are used when the student calls the tool exactly as recorded. Near replays and simulated tools are
used only where I've measured they agree with held-out real results, and those episodes count less. Promotion evidence
uses only live and exact-replay episodes plus the golden set, never simulated-only results. Then live shadow traffic is
the final check.

**6. "Isn't this just fine-tuning with extra steps?"**
Fine-tuning is one rung. The product is the loop: finding what to distil from live traffic, refusing to train when a
prompt fix is enough, training agents inside environments built from their own runs, proving non-inferiority with a
pre-registered bar, and rolling out with automatic rollback. OpenPipe/ART, Predibase and CoreWeave each cover parts;
CoreWeave's new distillation product documents SFT and gradual rollout but says nothing about multi-turn agents or RL
environments.

**7. "Training on GPT or Claude outputs breaks their terms."**
It can. Those terms restrict using outputs to build competing models. Distill has a licence gate: teachers marked "no"
are blocked unless the tenant signs an override with their legal basis, and that's printed on the model card. My public
results use open-weight teachers (gpt-oss, Qwen), which are clean. For closed teachers there's a second path: train an
open 9B tutor first, then distil from the tutor.

**8. "On-policy distillation needs teacher log-probs. Frontier APIs don't give them."**
Right. That's why the tutor ladder exists: SFT and GRPO an open 9B model of the same family as the student, then do
token-level on-policy distillation from that tutor, which I host and can score exactly. With an open teacher, I host it
and skip the tutor.

**9. "tau2 uses simulated users. Aren't your numbers inflated?"**
They can be: the 2026 sim2real paper found the best simulator is well below humans on realism, and tau-bench's binary
reward is weakly tied to human-judged quality. So I report teacher and student under the same pinned simulator, and I
also played the user myself on 30 tasks per agent, blind, and report how far the human result differs from the
simulator's. I don't claim "beats GPT" unless I ran GPT on the same harness.

**10. "DocuMind runs on free tiers. What did you save?"**
Honestly: real spend was ₹0 before and after. I report three labelled views: savings at the list price of the models
DocuMind uses, at a frontier-equivalent price, and the real benefit today, which is free-tier quota freed (fewer rate
limits, more room for users). The headline is stated at list prices and labelled that way.

**11. "Why does the pipeline need to be an agent? A script would do."**
The decisions in between are judgement under a budget: which slice next, what data mix, which rung, when to stop. A
script does the same thing for every slice; the Engineer adapts and reads past experiments. But it can't decide
pass/fail (code does), can't invent actions (a fixed list), can't exceed budgets (OPA), and can't promote (a human
does). It's an agent where judgement helps and a rulebook where safety matters.

**12. "Small models need GPUs. Isn't an API cheaper at low traffic?"**
Often yes, and the opportunity board accounts for it: the savings estimate includes serving cost, so low-volume slices
come out "not worth it". Multi-LoRA lets many slices and tenants share one base model on one GPU, which makes serving
cheap per adapter. Short jobs like query rewriting run fine on a CPU as GGUF, which is how DocuMind's student runs.

**13. "What happens when the small model meets a case it can't handle?"**
The router gives each request a risk score and sends risky ones to the original model. The threshold is set by
conformal risk control so the expected failure rate among student-handled requests stays under a chosen α on held-out
data. Schema failures and timeouts escalate automatically. And canary rules roll the whole slice back if online checks
slip.

**14. "Could someone poison your training data or hijack your agent through traces?"**
Both are threats I designed against. The Engineer never reads raw trace text; a separate model with no tools writes slice
labels into short, checked fields. Every action is policy-checked and promotion needs a human. Against poisoning: no end
user can be more than 2% of a slice's training data, only good-outcome runs train, near-duplicates are removed, and
planted trigger phrases must not change the student's behaviour before promotion.

**15. "How do you isolate tenants when one GPU serves everyone's adapters?"**
Adapter names are bound to the tenant at the gateway; clients can't name an adapter. Prefix caching uses a per-tenant
salt so one tenant's cached prefix can't speed up (and so reveal) another's. Data is separated by row-level security in
Postgres, row policies in ClickHouse, per-tenant encryption keys, and a cross-tenant test suite runs on every change.

**Backup questions:** Why GRPO over PPO/DPO? (No value model to train, which matters on a T4; works with verifiable
group rewards; DPO needs preference pairs and is offline.) Why ClickHouse? (Append-heavy analytical scans for mining and
FinOps; compression; Langfuse runs on it too.) Why Temporal? (Training jobs run hours across sessions; crash-resume
without duplicate GPU spend.) How do you stop forgetting? (General data in the mix, BFCL check before and after, LoRA
instead of full fine-tuning.)

## 4. Numbers to have ready *(to fill from `results/`)*

| Number | Value | Source file |
|---|---|---|
| DocuMind headline: cost per agent task, before vs after (list price) | *(to fill)* | |
| DocuMind quality change on promoted slices (with CI) | *(to fill)* | |
| DocuMind frozen benchmark before vs after (once) | *(to fill)* | |
| `verify` slice vs DocuMind's M2 | *(to fill)* | |
| tau2 pass^1 / pass^4: teacher vs SFT student vs GRPO student | *(to fill)* | |
| tau2 cost per task: teacher vs student | *(to fill)* | |
| tau2 human-played vs simulator gap | *(to fill)* | |
| BFCL subset: base vs student | *(to fill)* | |
| Judge κ vs humans per family | *(to fill)* | |
| Gateway overhead p99 (kind) and on the Space | *(to fill)* | |
| Rollback time in the drill | *(to fill)* | |
| PII recall on the seeded set | *(to fill)* | |
| Router: failure rate at α, share sent to student | *(to fill)* | |
| GPU hours spent per promotion | *(to fill)* | |
| CardioBot hard gates (numbers, invented facts, red flags, helpful) | *(to fill)* | |

## 5. What failed and why *(to fill as it happens)*

Keep one line per failure: what was tried, what happened, what changed. Examples of the kind of entries expected: a rung
that didn't help, a judge that failed calibration, a slice that stayed "can't tell", a replay tool that failed fidelity.

| Date | What | Result | What changed |
|---|---|---|---|
| | | | |

## 6. Explain it: glossary in plain words

| Term | Plain words |
|---|---|
| **Agent** | A program where a language model decides steps: call a tool, read the result, decide again, answer. |
| **Frontier model** | The biggest, most capable (and most expensive) models from OpenAI, Anthropic, Google. |
| **Distillation** | Teaching a small model to do what a big model does, using the big model's work as examples or as a grader. |
| **Teacher / student** | The big model being copied / the small model learning. |
| **Tutor** | A middle-sized open model trained first, so the small one can learn from a teacher whose scores we can read. |
| **Gateway** | A middleman server with the same API as OpenAI's; the app just changes one URL. |
| **BYOK** | Bring your own key: Distill calls the original provider with the customer's own API key. |
| **Trace / run** | The record of one agent job: every message, tool call, tool result, and how it ended. |
| **Run stitching** | Joining separate API calls back into the one job they belonged to. |
| **PII scrubbing** | Finding personal details and replacing them before storing anything. |
| **Surrogate** | A realistic fake value (a made-up name) put in place of a real one. |
| **Slice** | A group of similar jobs (for example, "rewrite a follow-up question"). |
| **HDBSCAN** | A clustering method that finds groups of different sizes and leaves odd ones out. |
| **Embedding** | A list of numbers that captures what a text means, so similar texts are close together. |
| **Distillability** | How likely it is that a small model can take over a slice. |
| **Ladder** | Trying fixes from cheapest to most expensive, stopping at the first that works. |
| **Semantic cache** | Reusing an earlier answer for a question that means the same, with checks so numbers and names match. |
| **GEPA** | A method that improves prompts by reflecting on failures and keeping the best variants. |
| **SFT** | Supervised fine-tuning: show the model good examples and train it to produce them. |
| **LoRA** | Training a small add-on to a model instead of the whole model; cheap and swappable. |
| **RL / GRPO** | Reinforcement learning: the model tries, gets a score, and learns to score higher. GRPO compares several tries at once instead of training a separate critic. |
| **On-policy distillation (OPD)** | The student writes its own answer and the teacher grades every word of it. |
| **Reverse KL** | The measure of how far the student's word choices are from the teacher's, counted on the student's own words. |
| **Environment** | A practice world for the agent: tools, state and a scorer, rebuilt from real runs. |
| **Replay / simulation** | Answering a tool call with a recorded result / with a model that imitates the tool. |
| **Fidelity level** | How real an environment's tool answers are (live, exact replay, near replay, simulated). |
| **Reward** | The score a training episode gets (right tool, right answer, right final state...). |
| **Rubrics-as-Rewards** | Scoring with a checklist written for each task, judged item by item. |
| **Reward hacking** | The model finding a way to score high without actually doing the job well. |
| **Judge** | A model that grades answers; must agree with humans before we trust it. |
| **Cohen's κ** | Agreement between two graders beyond chance (1 = perfect, 0 = chance). |
| **PPI** | Prediction-powered inference: correcting a judge's numbers using a small human-graded sample. |
| **Golden set** | Held-out real jobs with known good answers, used to test, never to train. |
| **Must-pass case** | A test that must pass every time (safety, money), regardless of averages. |
| **Non-inferiority** | Proving "not worse by more than δ", rather than "better". |
| **δ (margin)** | The most quality we accept losing, set before the test. |
| **Bootstrap interval** | Resampling the test set many times to see how much the score could vary. |
| **pass^k** | Share of tasks the agent solves in all k tries: a reliability measure. |
| **Pre-registration** | Writing the pass bar down before seeing results, so it can't be moved. |
| **Ledger** | The append-only record of every experiment, hash-chained so edits show. |
| **tau2-bench** | A public benchmark where agents serve simulated customers using tools and policies. |
| **Sim2real gap** | The difference between how agents do with simulated users and with real people. |
| **BFCL** | A public benchmark for how well models call functions. |
| **vLLM** | A fast server for running open models. |
| **Multi-LoRA** | One server running one base model with many LoRA add-ons, picked per request. |
| **Prefix caching / cache salt** | Reusing work for repeated prompt beginnings / a per-tenant tag so tenants never share that cache. |
| **Speculative decoding (EAGLE-3)** | A small draft guesses the next words and the model checks several at once: faster output. |
| **XGrammar** | Forces output to follow a schema, so JSON is always valid. |
| **Quantisation (AWQ, GGUF)** | Storing weights in fewer bits so the model is smaller and faster; AWQ for GPUs, GGUF for CPUs. |
| **Router** | Picks, per request, the cache, the student, a cheaper model or the original. |
| **Conformal risk control** | A way to set the router's threshold so the error rate stays under a chosen level, with a guarantee on similar data. |
| **Escalation** | Sending a request back to the original model when the student looks unsure or wrong. |
| **Shadow** | The student answers a copy of real traffic in secret; users still get the original. |
| **Canary** | Giving the student a small share of real traffic, then more, if checks pass. |
| **Rollback** | Putting the original back, automatically, when a check fails. |
| **Sabotage drill** | Deliberately shipping a broken model to prove rollback works. |
| **Drift** | When the jobs coming in change over time, so a trained model may fall behind. |
| **Evidently** | A tool that measures drift. |
| **MLflow registry** | A catalogue of model versions and which one is live. |
| **Lineage** | Which data made which model, so deletions and audits can be traced. |
| **Temporal** | Runs long jobs as workflows that survive crashes and restarts. |
| **OPA** | A policy engine: rules like "no training over budget" checked on every action. |
| **MCP** | A standard way for AI apps to call tools on a server; Distill offers its tools through it. |
| **MCP App** | A small UI an MCP server can show inside a chat app (the evidence card). |
| **A2A** | A standard for agents to delegate tasks to other agents; the agent card describes what Distill can do. |
| **AG-UI** | A standard for streaming an agent's steps to a web UI. |
| **OTel GenAI** | OpenTelemetry's naming rules for recording LLM calls, agents and tools. |
| **ClickHouse** | A fast database for large append-only logs and analytics. |
| **Redpanda** | A Kafka-compatible queue that buffers events. |
| **Argo Rollouts** | Kubernetes tool for gradual rollouts with automatic analysis and rollback. |
| **DPDP** | India's data protection law; Distill acts as a processor for its customers. |
| **Kaggle T4** | Free cloud GPUs (NVIDIA T4) used for all training in the prototype. |
