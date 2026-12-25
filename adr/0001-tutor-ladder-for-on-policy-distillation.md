# ADR-0001: A tutor ladder for on-policy distillation

**Status:** accepted, 24 Dec 2026 · confirmed by spike B (evidence below) · not built yet (PLAN phase 4)

## Context

On-policy distillation (OPD) scores the student's own samples with the teacher's per-token log-probabilities
(reverse KL; https://thinkingmachines.ai/blog/on-policy-distillation/). That needs (a) the teacher's log-probs for text
the teacher did not write and (b) ideally the same tokenizer. As far as we know, closed frontier APIs give at most top-k
log-probs on their own samples (to be verified per provider: OpenAI and Anthropic were not tested), and their tokenizers
differ from Qwen/Gemma students. Their terms may also forbid training on outputs (licence gate, L10).

## Decision

1. **Open teacher, self-hostable:** exact OPD from the teacher.
2. **Closed teacher:** a two-step ladder. Train an open **tutor** (Qwen3.5-9B, same tokenizer as Qwen3.5 students) with SFT
   and GRPO on the slice's traces and rewards; then OPD from the tutor to the 0.8-4B student. GOLD/ULD cross-tokenizer
   distillation (TRL experimental) is the alternative where top-k log-probs exist.
3. On the prototype: tutor in 4-bit on one T4, student on the other. Measured 24 Dec 2026: both fit (9.0 GB and 5.2 GB);
   scoring speed still has to be measured properly.

## Consequences

- OPD works for any customer teacher, at the cost of one extra training stage.
- The student's ceiling is the tutor's quality; the evidence card always compares the student with the **original**
  teacher, not the tutor.
- More GPU hours per slice; the ladder only reaches OPD if SFT and GRPO fail their bars.

## Alternatives rejected

- Sequence-level distillation only (SFT on teacher text): kept as rung 3, but it is off-policy and compounds errors in
  long agent episodes.
- Using a closed teacher's top-k log-probs on its own samples: not on-policy, tokenizer mismatch.

## Evidence (spike B)

Measured 24 Dec 2026, [results file](../results/2026-12-24-spike-b-provider-logprobs.json). Each model was asked for
log-probabilities of its own output and of text we supply (`prompt_logprobs`, and `echo` on `/completions`).

| Provider | Models | Own output | Supplied text |
|---|---|---|---|
| Groq | gpt-oss-20b, gpt-oss-120b, Qwen3.8-27B | refused | refused |
| Gemini (OpenAI-format endpoint) | 3.5 Flash-Lite | refused | refused |
| OpenRouter free | Nemotron 3.5 Lightning | accepted, nothing returned | accepted, nothing returned |
| OpenRouter free | Gemma 4 31B | not tested: rate-limited | not tested: rate-limited |

So no free hosted teacher can score a student's tokens today, and the tutor must be a model we host ourselves.

**It fits.** On Kaggle's two T4s, Qwen3.5-9B in 4 bits (9.0 GB) and Qwen3.5-2B (5.2 GB) ran side by side, share one
vocabulary and gave finite scores ([results file](../results/2026-12-24-spike-b-tutor-fit.json)). One open point: scoring
249 tokens took 36 seconds, first-use compilation included. That has to be measured properly before on-policy
distillation is planned in GPU-hours.
