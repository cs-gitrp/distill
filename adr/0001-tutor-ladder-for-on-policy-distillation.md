# ADR-0001: A tutor ladder for on-policy distillation

**Status:** proposed, 24 Dec 2026 · to confirm in Phase 0 spike B

## Context

On-policy distillation (OPD) scores the student's own samples with the teacher's per-token log-probabilities
(reverse KL; https://thinkingmachines.ai/blog/on-policy-distillation/). That needs (a) the teacher's log-probs for text
the teacher did not write and (b) ideally the same tokenizer. Closed frontier APIs give at most top-k log-probs on their
own samples (verify per provider), and their tokenizers differ from Qwen/Gemma students. Their terms may also forbid
training on outputs (licence gate, L10).

## Decision

1. **Open teacher, self-hostable:** exact OPD from the teacher.
2. **Closed teacher:** a two-step ladder. Train an open **tutor** (Qwen3.5-9B, same tokenizer as Qwen3.5 students) with SFT
   and GRPO on the slice's traces and rewards; then OPD from the tutor to the 0.8-4B student. GOLD/ULD cross-tokenizer
   distillation (TRL experimental) is the alternative where top-k log-probs exist.
3. On the prototype: tutor in 4-bit on one T4, student on the other (Kaggle 2×T4: verify).

## Consequences

- OPD works for any customer teacher, at the cost of one extra training stage.
- The student's ceiling is the tutor's quality; the evidence card always compares the student with the **original**
  teacher, not the tutor.
- More GPU hours per slice; the ladder only reaches OPD if SFT and GRPO fail their bars.

## Alternatives rejected

- Sequence-level distillation only (SFT on teacher text): kept as rung 3, but it is off-policy and compounds errors in
  long agent episodes.
- Using a closed teacher's top-k log-probs on its own samples: not on-policy, tokenizer mismatch.
