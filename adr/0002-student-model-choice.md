# ADR-0002: Student model choice

**Status:** proposed, 24 Dec 2026 · decided by Phase 0 spike A (measured table goes here)

## Context

Candidates (all Apache-2.0 per release coverage; verify each card):

- **Qwen3.5-0.8B / 2B / 4B** (2 Mar 2026): strong, multilingual, hybrid architecture (Gated DeltaNet + gated attention,
  per the 4B card). Unsloth notes: needs transformers v5, slow kernel compile on T4, avoid QLoRA, 4B bf16 LoRA ≈ 10 GB.
  T4 (Turing) has no native bf16, so training is fp16; numerical stability is unknown.
- **Gemma 4 E2B / E4B** (2 Apr 2026): edge-first, Apache-2.0 from Gemma 4 on.
- **Qwen3-4B-Instruct-2507:** plain transformer, mature everywhere, EAGLE-3 drafts supported in vLLM.

## Decision (provisional)

Default **Qwen3.5-2B** for short-output slices and **Qwen3.5-4B** for agent slices, with **Gemma 4 E4B** as the second
family in the tau2 experiment, **if** spike A shows: loads and trains 200 steps in fp16 on a T4 without NaNs, LoRA serves
in the pinned vLLM, GGUF export works in llama.cpp. Otherwise **Qwen3-4B-Instruct-2507** is the default student and Qwen3.5
moves to production-only (bf16 GPUs).

## Spike A table (to fill)

| Model | Loads | 200 steps fp16 OK | tokens/s | peak GB | dev score | GGUF | vLLM LoRA |
|---|---|---|---|---|---|---|---|
| Qwen3.5-2B | | | | | | | |
| Qwen3.5-4B | | | | | | | |
| Gemma 4 E2B | | | | | | | |
| Qwen3-4B-Instruct-2507 | | | | | | | |

## Consequences

The method must not depend on one family: every public result is shown on two families where budget allows.
