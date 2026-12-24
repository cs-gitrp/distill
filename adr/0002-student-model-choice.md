# ADR-0002: Student model choice

**Status:** accepted, 24 Dec 2026 · decided by spike A's registered rule

## Context

Candidates (all four cards say Apache-2.0, read 24 Dec 2026):

- **Qwen3.5-0.8B / 2B / 4B** (2 Mar 2026): strong, multilingual, hybrid architecture (Gated DeltaNet + gated attention,
  per the 4B card). Unsloth notes: needs transformers v5, slow kernel compile on T4, avoid QLoRA, 4B bf16 LoRA ≈ 10 GB.
  T4 (Turing) has no native bf16, so training is fp16; numerical stability is unknown.
- **Gemma 4 E2B / E4B** (2 Apr 2026): edge-first, Apache-2.0 from Gemma 4 on.
- **Qwen3-4B-Instruct-2507:** plain transformer, mature everywhere, EAGLE-3 drafts supported in vLLM.

## Decision

**Qwen3.5-2B** for short outputs and **Qwen3.5-4B** for agent slices: both met all six conditions registered before the
spike ran ([rule](../evals/bars/2026-12-24-phase0-spike-a.json)). Qwen3-4B-Instruct-2507 also met them and stays the
fallback. Gemma stays a candidate for the second family in the tau2 experiment only where a T4 doesn't have to serve it.

## Evidence (spike A)

Measured 24 Dec 2026, [results file](../results/2026-12-24-spike-a.json).

| Model | 200 steps in fp16 | loss, first 20 → last 20 | tokens/s | peak GB | GGUF on CPU: size, reads / writes tokens/s | vLLM with adapter | Passes |
|---|---|---|---|---|---|---|---|
| Qwen3.5-2B | yes | 1.377 → 0.836 | 287.6 | 4.96 | 1.29 GB, 37.2 / 11.8 | yes | **yes** |
| Qwen3.5-4B | yes | 1.244 → 0.664 | 186.0 | 10.0 | 2.74 GB, 13.5 / 5.5 | yes | **yes** |
| gemma-4-E2B-it | yes | 2.328 → 0.773 | 598.4 | 11.09 | 3.42 GB, 80.4 / 9.2 | no | no |
| Qwen3-4B-Instruct-2507 | yes | 1.603 → 0.692 | 473.7 | 9.05 | 2.5 GB, 14.2 / 5.9 | yes | **yes** |

- **Gemma 4 E2B in vLLM:** the attention kernel needs 96 KB of on-chip shared memory and a T4 has 64 KB. vLLM's other
  attention backend was not tried. In llama.cpp it runs.
- **The first serving run failed for both Qwen3.5 models because of our setup** (the name of Kaggle's driver library).
  They were run again with that fixed; the rule did not change.
- **On a CPU the 2B model reads about 37 tokens a second** on Kaggle's machine. A 500-token prompt would take over ten
  seconds, so the live demo needs a short prompt, a cached prefix or a smaller student. To be measured on the real host.

## Consequences

The method must not depend on one family: every public result is shown on two families where budget allows.
