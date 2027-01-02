# Distill: How to Defend It

**For interviews.** Plain answers first, detail after. The present tense is only for what exists today; what is planned
is said as planned. Numbers marked *(to fill)* come only from real runs in `results/`; never say a number that isn't
there. On 29 Dec 2026 the first small model has sat its exam and was turned down, so there is a quality result to quote and
still no saving.

## 1. The 30-second pitch

"Companies run their AI agents on frontier models, and most of those calls are the same small jobs repeated. I'm
building Distill. It sits in front of the agent as an OpenAI-compatible gateway and records every run. It will find the
jobs a small model could do and try the cheapest fix first: a cache, a cheaper model, a better prompt, and only then
training: SFT, then RL inside environments rebuilt from the real runs, then on-policy distillation. The small model has
to prove it is not worse on held-out work, against a pass bar written before training, with confidence intervals. Then
come shadow, canary and automatic rollback, and a human approves every promotion. Today the gateway, the scrubber, the
decision rule and the rollback work. The first small model, for my own app DocuMind, was trained and sat the exam, and the
exam turned it down: it broke 4 of 36 cases nobody may miss. A second round is on its way. RL, CardioSense and a public
tau2-bench result come later."

**One line:** "I'm building an AI post-training engineer that makes other agents cheaper, and proves it before it
touches traffic."

## 2. What is original and what is reused

"Later" marks what isn't there yet, in every column.

| Part | Reused (credited) | What I build | Built today? |
|---|---|---|---|
| Gateway | FastAPI/httpx; later LiteLLM's provider translation (MIT) | Capture, BYOK, run stitching, a route per task, shadow copies, an answer cache, fail-open; later metering | Yes; stitching not scored yet |
| PII | GLiNER multi PII (Apache-2.0) for names | Patterns for Indian IDs (check digits for Aadhaar and cards), tags for display and stand-ins for training, seeded test set | Yes |
| Mining | Nothing yet; later bge-m3, UMAP, HDBSCAN | Grouping calls by the app's own repeated wording; later stable slices, a quarantined labeller, a distillability score with "can't tell" | A first version, not scored |
| Environments | Adapters for TRL and Prime Intellect's `verifiers`; later tau2's gym | Building environments from recorded runs with fidelity levels F0-F4, each measured per tool, and rewards that can't be farmed | Yes; nothing has been trained in one |
| Training | TRL, PEFT; later Unsloth, ART as an alternative | The first SFT job and a Kaggle runner; later the ladder, reward library, tutor ladder for closed teachers, stop rules | SFT: two students trained, one examined and turned down |
| Prompt optimisation | The `gepa` library | Using it as a rung with the slice's own score, changing only the app's words, and a check that throws out text copied from a conversation | Yes; run once, missed its bar |
| Evals | numpy; later Inspect AI, promptfoo, PyRIT, tau2-bench, BFCL | Non-inferiority decision rule, golden builder, evidence card, contamination guard, ledger; later judge calibration with PPI | Yes; one candidate measured, and turned down |
| Serving | vLLM, llama.cpp; later XGrammar, EAGLE-3 | Handing back to the original when the student fails; later adapters per tenant, cache salts, a risk-controlled router | The hand-back; nothing is served live |
| Rollout | Nothing yet; later Argo Rollouts, Temporal | Canary per task with statistical stop rules, rollback that survives a restart, a drill with simulated replies | Yes; on the free Space, whose disk is wiped, a restart puts everything back to shadow |
| The Engineer | Its harness is written here, to be shared with other projects; later Temporal, OPA | Harness, action set, budgets, goldens that are used up in the ledger, a made-up lab to try it in; later ledger memory, dual-LLM isolation | Up to a card, in the made-up lab only |
| Ideas | Thinking Machines OPD, Rubrics-as-Rewards, GEPA, Arch-Router, RouteLLM, conformal risk control, PPI, TabAgent, Agent Distillation | Putting them into one loop that runs by itself and refuses to promote without proof | In progress |

## 3. The hardest questions

**1. "Why not just use a cheaper API model?"** Often you should, and the ladder checks that first. Rung 1 takes the
slice's own token counts and a dated price list, throws out every model that can't cost a third of today's, then asks
who would see people's questions and what the terms say. Who is left gets the same questions as everybody; if nobody is,
the logbook has the reason for each. Rung 2 looks for better instructions for the untrained small model. For the first
slice both are done: nobody cheap enough might be asked (two may be since 29 Dec 2026, once somebody pays for the
questions), and the best instructions got 26 of 36 must-pass cases right, where all are needed. The price list holds an
uncomfortable fact: the same gpt-oss-20b is sold elsewhere for 0.03 and 0.14 USD per million tokens, against 0.17 and
0.36 at Groq (26 Dec 2026). That is 16% of today's cost, exactly what our first student would cost at best. So the reason
to train isn't price alone: it is that no other company sees the questions. Training should win when the job is narrow and
high-volume: a 2-4B model that only does "rewrite this follow-up" may match a large model on that job, can run on a
cheap GPU or even a CPU, and is yours (no price changes, no rate limits, no data leaving). The answer is to be measured
per slice, not argued.

**2. "How do you know the small model is as good?"** The first one isn't, and the test said so: it broke 4 of 36 cases
that nobody may miss. On quality alone it would have been "can't tell": 3.8 points behind, 95% interval 1.3 to 6.4, and 3
allowed. It was as quick, one question at a time, and at best 16% of the cost. On a demo it would have looked fine. The
test has four parts.
(a) Held-out work: the golden set is the newest calls, from other end users, never trained on. For the first slice those
are made-up conversations run through my real app. (b) A non-inferiority test: the lower end of the 95% interval of
(student − current) must be above −δ, with δ written in the ledger before training. (c) Must-pass cases must all pass,
regardless of the average. (d) Then shadow and canary on live traffic with automatic rollback, which today notices
answers the app can't read, errors and slowness, but not a well-formed wrong answer. If the golden set is too small to
prove the margin, it says "can't tell yet" and won't promote. The rule is code, tested on simulated models before it met
a real one. I can show
the sample-size table: proving a 3-point margin with 10% disagreement needs about 870 tasks.

**3. "What about reward hacking?"** Expected, so it's designed for; no RL has run yet. The training judge and the
evaluation judge will be different model families, and the eval judge calibrated against human labels (κ ≥ 0.7, and the
lower end of its interval at least 0.6). Its verdicts never count raw: people's labels take its mistakes out of every
rate, and not the labels that chose the judge, since a judge picked for agreeing with those looks better on them than it
is. I simulated the shortcut most people take, correcting only when the judge looks biased, and it let a worse student
through in up to 99% of runs. Rewards will be mostly verifiable (right tool, right arguments, final state, schema), with
a length/cost penalty so verbosity doesn't pay. Every 50 steps I'll check the dev golden set; if reward rises while dev
quality is flat or falling twice, training stops and keeps the best checkpoint. And promotion never relies on the
training reward: only on goldens and live checks.

**4. "What if traces contain PII?"** Scrubbed before anything is stored: my own patterns, with check digits for Aadhaar
and cards, plus an open model (GLiNER) for names in English, Hinglish and Hindi. Two versions: tags for display,
realistic made-up values for training, so the model learns from natural text. Raw text lives only in the server's memory
and is never written down, and records go after 90 days at most. In a blind test on 26 December it found 743 of 750
details, and every Aadhaar, PAN and card number. In a second test it missed its bar: people called Poppy or Cash, in
small letters, are found 91.4% of the time, and I want 95%. My own practice set had said 97.6%, which is why somebody
else writes the test. It doesn't look for home addresses or birth dates in a
sentence yet. Each tenant's data trains only that tenant's models. Deletion removes the records and keeps them out of
every later training set.

*"And the model that already learned from them?"* It has to be replaced within seven days, or the original model answers
again. Before a training starts, the store notes for every person in it a hash with that model's own salt: a list that
can be asked and not read. A deletion is matched against those lists, so it finds the models even after the records
themselves are long gone, and it only counts as done when somebody confirmed that the last file is deleted. A model that
learned from people and isn't on the list can't be started at all. I don't claim "unlearning": the new model is trained
without them. So far this has run on made-up records only.

**5. "Tool replay is unrealistic."**
Agreed, which is why every environment will say how real it is. None is built yet. Read-only tools will run live
(DocuMind's retrieval can). Exact replays will be used when the student calls the tool exactly as recorded. Near replays
and simulated tools only where I've measured that they agree with held-out real results, and those episodes count less.
Promotion evidence will use only live and exact-replay episodes plus the golden set, never simulated-only results. Live
shadow traffic is the final check.

**6. "Isn't this just fine-tuning with extra steps?"**
Fine-tuning is one rung. The product is the loop: finding what to distil from live traffic, refusing to train when a
prompt fix is enough, training agents inside environments built from their own runs, proving non-inferiority with a
pre-registered bar, and rolling out with automatic rollback. The proving and the rolling out are built; the rest is on
its way. OpenPipe/ART, Predibase and CoreWeave each cover parts; CoreWeave's new distillation product documents SFT and
gradual rollout but says nothing about multi-turn agents or RL environments.

**7. "Training on GPT or Claude outputs breaks their terms."** It can. Those terms restrict using outputs to build
competing models. I keep a table of teachers and their terms, and Distill is to enforce it: teachers marked "no" blocked
unless the tenant signs an override with their legal basis, printed on the model card. My teacher today is an
open-weight model I host myself (gpt-oss-20b), which is clean, and that's the default for public results. For closed
teachers the plan is a second path: train an open 9B tutor first, then distil from the tutor.

**8. "On-policy distillation needs teacher log-probs. Frontier APIs don't give them."** Right as far as I know, and none
of the free hosted models I could test does either. So the plan is a tutor ladder: SFT and GRPO an open 9B model of the
same family as the student, then token-level on-policy distillation from that tutor, which I host and can score exactly.
In a first test the 9B tutor and the 2B student fit side by side on Kaggle's two T4s. With an open teacher small enough
to host, I skip the tutor.

**9. "tau2 uses simulated users. Aren't your numbers inflated?"** They could be, and I have none yet: the 2026 sim2real
paper found the best simulator is well below humans on realism, and tau-bench's binary reward is weakly tied to
human-judged quality. So I will report teacher and student under the same pinned simulator, and I will also play the
user myself on 30 tasks per agent, blind, and report how far the human result differs from the simulated one. I won't
claim "beats GPT" unless I ran GPT on the same harness.

**10. "DocuMind runs on free tiers. What did you save?"**
Honestly: nothing so far, and real spend will be ₹0 before and after. I'll report three labelled views: savings at the
list price of the models DocuMind uses, at a frontier-equivalent price, and the real benefit, which is free-tier quota
freed (fewer rate limits, more room for users). The headline will be stated at list prices and labelled that way.

**11. "Why does the pipeline need to be an agent? A script would do."** Today it is scripts, and I run them. The
decisions in between are judgement under a budget: which slice next, what data mix, which rung, when to stop. A script
does the same thing for every slice; the Engineer is to adapt and read past experiments. But it doesn't decide pass/fail
(code does), invent actions (a fixed list), exceed budgets (the harness reserves them) or promote (a human does). It runs
up to the card so far, in a made-up lab. And there I checked the question itself: a fixed list of four recipes did better
than a rule that learns from the last result (66% against 58% of the jobs worth moving). So the list is the default, and
a language model has to beat it before it gets the job. An agent where judgement helps and a rulebook where safety
matters.

**12. "Small models need GPUs. Isn't an API cheaper at low traffic?"** Often yes. The first slice's card will say from
how many questions a day a rented GPU pays at all, and the opportunity board is to include serving cost, so low-volume
slices come out "not worth it". Multi-LoRA lets many slices and tenants share one base model on one GPU. Short jobs like
query rewriting may run on a CPU as GGUF, which is the plan for DocuMind's student: in spike A the 2B model read about
37 tokens a second and wrote about 12 on a CPU, so the latency bar is an open question.

**13. "What happens when the small model meets a case it can't handle?"**
If its answer is late, fails or can't be read by the app, the original answers instead, and too many of those roll the
whole slice back. That works today. Planned: a router that gives each request a risk score and sends risky ones to the
original, with the threshold set by conformal risk control so the expected failure rate among student-handled requests
stays under a chosen α on held-out data.

**14. "Could someone poison your training data or hijack your agent through traces?"** Both are threats I design
against. No agent reads traces today, and the Engineer never will: a separate model with no tools is to write slice
labels into short, checked fields, every action is to be policy-checked, and promotion needs a human. Against poisoning,
today each person's rows are cut to 2% of the training rows and near-duplicates are removed; in a small or lopsided set
one person's final share can still come out higher. Planned: training only on runs with a good outcome, and a check that
planted trigger phrases change nothing.

**15. "How do you isolate tenants when one GPU serves everyone's adapters?"** That is design, not code: nothing is
shared yet. Adapter names will be bound to the tenant at the gateway, so clients can't name an adapter. Prefix caching
will use a per-tenant salt, so one tenant's cached prefix can't speed up (and so reveal) another's. Data will be
separated by row-level security in Postgres, row policies in ClickHouse and per-tenant encryption keys. What exists:
every record belongs to a tenant, and tests check that one can't read or delete another's.

**Backup questions** (all three are choices for later phases): Why GRPO over PPO/DPO? (No value model to train, which
matters on a T4; works with verifiable group rewards; DPO needs preference pairs and is offline.) Why ClickHouse?
(Append-heavy analytical scans for mining and FinOps; compression; Langfuse runs on it too. The prototype uses DuckDB,
chosen by a rule I wrote before measuring.) Why Temporal? (Training jobs run hours across sessions; crash-resume without
duplicate GPU spend.) How will you stop forgetting? (General data in the mix, BFCL check before and after, LoRA instead
of full fine-tuning.)

## 4. Numbers to have ready *(to fill from `results/`)*

| Number | Value | Source file |
|---|---|---|
| First student, DocuMind's follow-up rewriter: quality | **turned down**: 74.1% against 78.0%, −3.8 points (−6.4 to −1.3), and 32 of 36 must-pass cases | `2026-12-29-documind-rewrite-e2d40fea1f81.json` |
| The same: cost and time | 14.53 against 93.25 USD for a million questions (16%), on a machine that is always busy; 0.182 against 0.192 s for 95 of 100 | the same |
| DocuMind headline: cost per agent task, before vs after (list price) | *(to fill)* | |
| DocuMind quality change on promoted slices (with CI) | *(to fill)* | |
| DocuMind frozen benchmark before vs after (once) | *(to fill)* | |
| `verify` slice vs DocuMind's M2 | *(to fill)* | |
| tau2 pass^1 / pass^4: teacher vs SFT student vs GRPO student | *(to fill)* | |
| tau2 cost per task: teacher vs student | *(to fill)* | |
| tau2 human-played vs simulator gap | *(to fill)* | |
| BFCL subset: base vs student | *(to fill)* | |
| Judge κ vs humans per family | *(to fill)* | |
| Gateway overhead p99 | 7.56 ms with 10 requests at once, a first look on one CI machine; on kind and on the Space *(to fill)* | `2026-12-24-spike-c.json` |
| Rollback time in the drill | *(to fill)*; so far only simulated replies | |
| PII recall, blind set | 743 of 750 (99.1%); Aadhaar, PAN and cards 225 of 225 | `2026-12-26-c4-second-set.json` |
| People whose name is also a word, in small letters | 800 of 893 (89.6%) on the third blind set: misses its bar of 95% | `2026-12-29-c4-names-that-are-words-3.json` |
| The 2B student on a CPU, in 4 bits | reads 37.2 and writes 11.8 tokens a second, on Kaggle's machine | `2026-12-24-spike-a.json` |
| Router: failure rate at α, share sent to student | *(to fill)* | |
| GPU hours spent per promotion | no promotion yet; training, trying and examining the first student took 1.03 | `gpu-ledger.csv` |
| CardioBot hard gates (numbers, invented facts, red flags, helpful) | *(to fill)* | |

## 5. What failed and why

One line per failure: what was tried, what happened, what changed.

| Date | What | Result | What changed |
|---|---|---|---|
| 24 Dec 2026 | Gemma 4 E2B as a student | It trained, but vLLM couldn't serve it on a T4: it needs 96 KB of shared memory and the card has 64 KB | Qwen3.5 is the student; the second family is open |
| 24 Dec 2026 | Token scores from free hosted teachers | None of those I could test returned them | The tutor has to be a model I host |
| 25 Dec 2026 | The scrubber on an app's own prompts | It took words like "you" and "staff" for names and swapped them | Such words are left alone, and the job stops if an app's own wording changed |
| 25 Dec 2026 | The first recording that got through, scrubbed | 6 of 534 prompts had words of the app's own instructions swapped, because "Authorized Provider" was taken for a person. The job refused the set, as it should | Words that nobody is called are no longer names. A list of them had to be checked against real people first: Lucky and Honey are words and names |
| 25 Dec 2026 | The first GPU recording of DocuMind's traffic | 2.75 GPU hours and nothing recorded: the model ran on the processor, and nothing in the job checked | The job has to check the cards and its speed before it records anything |
| 26 Dec 2026 | Giving a cached answer to a question in other words, by rules | No wrong answer in 1,260 near-misses. It found 14% of the rewordings I had written, and 1% of those written by somebody who didn't know the rules | Taken out again. A test set by the author of the rules had measured the author |
| 29 Dec 2026 | The first student, a 0.8B trained on 929 of the original's rewrites | Turned down: 4 of 36 must-pass cases broken. On quality alone, 3.8 points behind, it would have been "can't tell". It gained 0.9 points over the same model untrained, which may be chance | It hands on questions like "when do they do that?" as they came. The untrained model did the same, and training didn't cure it. In the next round DocuMind's search decides what is a good lesson, and the exam gets new questions |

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
| **Answer cache** | Giving an earlier answer again when the same person sends the same request. |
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
| **Model registry** | A catalogue of models: what each learned from, which one is live, until when it may answer. |
| **Lineage** | Which data made which model, so deletions and audits can be traced. |
| **Salt** | A random value mixed in before hashing, so that the same person has another hash in every list. |
| **Temporal** | Runs long jobs as workflows that survive crashes and restarts. |
| **OPA** | A policy engine: rules like "no training over budget" checked on every action. |
| **MCP** | A standard way for AI apps to call tools on a server; Distill offers a look at its runs and small models through it, and a way back, but no way to approve. |
| **MCP App** | A small UI an MCP server can show inside a chat app (the evidence card). |
| **A2A** | A standard for agents to delegate tasks to other agents; an agent card describes what one can do. |
| **AG-UI** | A standard for streaming an agent's steps to a web UI. |
| **OTel GenAI** | OpenTelemetry's naming rules for recording LLM calls, agents and tools. |
| **ClickHouse** | A fast database for large append-only logs and analytics. |
| **Redpanda** | A Kafka-compatible queue that buffers events. |
| **Argo Rollouts** | Kubernetes tool for gradual rollouts with automatic analysis and rollback. |
| **DPDP** | India's data protection law; Distill is designed as a processor for its customers. |
| **Kaggle T4** | Free cloud GPUs (NVIDIA T4) used for all training in the prototype. |
