# ADR-0025: Two students, shorter replies, and a rule that picks one before the exam

**Status:** accepted, 28 Dec 2026 · written before any student was trained · builds on
[ADR-0002](0002-student-model-choice.md), [ADR-0006](0006-cheapest-first-ladder.md) and
[ADR-0008](0008-what-an-approval-covers.md)

## Context

A student has to answer 95 of 100 questions within 1.1 times the original's time. For DocuMind's rewriter that is 0.211
seconds, and at most 31 USD for a million questions. Before spending GPU hours on training we timed 16 ways of serving
untrained models on one T4 ([measured 26 Dec 2026](../results/2026-12-26-serving-speeds.json)), with replies as long as
the original's:

| One question at a time | 95% within | USD per million |
|---|---|---|
| **The limit** | **0.211 s** | **31.08** |
| Qwen3.5-2B, 16-bit, vLLM | 2.01 s | 128 |
| Qwen3.5-2B, 8-bit, llama.cpp | 0.499 s | 41 |
| Qwen3.5-2B, 4-bit, vLLM, copying words from the prompt: the best for this size | 0.347 s | 29 |
| Qwen3.5-0.8B, 8-bit, llama.cpp, copying and guessing ahead | 0.237 to 0.244 s | 19 to 20 |

Nothing meets the time. The size we had chosen isn't close. The smaller one misses by about 30 milliseconds, and most of
its time goes into writing, not reading.

What it writes is mostly wrapping. A reply looks like `{"query": "…", "opinion": false}`, and the names, quotes and
brackets are the same every time.

## Decision

**A student writes only the values, one on each line, and code puts the JSON around them.** The shape is read from the
original's own replies and has a hash. The same code runs in the gateway, in the exam and in the live must-pass checks,
so what is judged is exactly what the app would get. On 1,057 replies of the original: 28 tokens became 18 on average, and
all 1,057 came back byte for byte. A shape that leaves out a field the app reads is refused. If a student writes in
another shape, its text goes through untouched and counts as what it is.

**Two sizes are trained, Qwen3.5-0.8B and Qwen3.5-2B**, on the same questions with the same settings, in one session, one
on each card. The larger is likely to be better, the smaller has a chance to be quick enough. We don't know which matters
more here, and guessing wrong would cost another training.

**Both run with 8-bit weights on llama.cpp**, the form in which the smaller one came closest. That packed file is what is
tried, examined, named on the card and would answer people. The 16-bit weights sit no exam.

**A rule picks one of them, announced with the training:**

1. Each is tried on the development questions, packed and served as it would be.
2. Out: whoever finds the exact answer less often than the person's raw question does, or is over the time or the cost
   limit at one and the same load.
3. Of those left, one that meets every development condition goes first; then the one with more exact answers; then the
   right part of the document.
4. Only that one sees the goldens, once. If none is left, the goldens stay closed and the result is `stopped`.

The job that holds the goldens works this out itself. Nobody passes it a name.

## Options

| | For | Against |
|---|---|---|
| **Two sizes, one exam** (chosen) | Finds out what size costs and what it buys, for one session of training | The winner of two looks a little too good on the development questions. The exam has the last word |
| Only the 2B | The student chosen in ADR-0002 | Known to be too slow before it is trained |
| Only the 0.8B | The only one near the limit | If it can't do the job, nothing says whether a larger one could |
| Both sit the exam | No choice to make | Two looks at the goldens, so a pass by luck is likelier |
| A faster card | The 2B might fit | Costs money, and the comparison is with a free T4 so far |
| Loosen the time limit | Something would pass | It was registered before. Bars don't move |
| **Values only** (chosen) | A third less to write, for any size | One more piece of code between model and app, so it is tested in all three places |
| Force the JSON with a grammar | No new code | Doesn't make the reply shorter |

## Consequences

- With shorter replies we expect about 0.20 seconds from the smaller one and 0.29 from the larger. **These are
  estimates.** If they hold, only the smaller can sit the exam. If they don't, nobody does, and the ledger says so.
- The untrained model of the chosen size is examined next to it, in the same form, to show what training added.
- If the smaller one is chosen, the small creature on the website gets fewer beads: one bead is one million parameters.
- A copy for a plain CPU (S1) is a different file with 4-bit weights. It needs a plan and an exam of its own.
