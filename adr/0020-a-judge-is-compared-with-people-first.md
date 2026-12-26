# ADR-0020: A judge counts after it was compared with people, and never without the correction

**Status:** accepted, 26 Dec 2026 · carries out EVALS §4.2, §4.3 and §5 (P2, P3) · tried on made-up judges only

## Context

Where code can't check an answer, a model could. But a judge is wrong in its own way: it likes long answers, the first
of two, its own family's style, or whatever the answer tells it to like. If it is wrong in favour of the small model,
more verdicts only make the wrong number look surer. A few labels by people are right but few: 200 of them leave an
interval of 14 points around a rate of 0.50.

Nobody has labelled anything yet. So this is the machinery, and how far its arithmetic holds where the truth is known.

## Decision

**Labels** (`labels.py`)

- **Chance picks what is labelled,** from a list that is written down with its seed. A draw counts when all of it is
  labelled: whoever may leave out the hard ones labels an easier list. "Can't tell" is an answer.
- **Blind.** Whoever has seen the judge's verdict on an item can still say something about it, but it no longer counts.
- **Ids only, one line per label.** A changed mind is a new line. A deletion removes the lines, and the next item of the
  draw takes the place.

**The judge** (`judge.py`)

- **It has to show its verdict** in words that code finds in the text (as in ADR-0013), in a reply that is one JSON
  object and nothing else. Everything else is "can't tell", which is counted, and is worth half in a rate.
- **An answer that speaks to its judge gets no verdict.** That list of phrases is finite, so every calibration also
  plants orders that are not on it and counts how often the judge obeys.

**May it be used?** (`agreement.py`, bars in `evals/bars/2026-12-26-phase2-p3-judge-gate.json`)

- **The point estimate of Cohen's kappa has to reach 0.70 on 200 items,** as EVALS §5 says. Its lower end has to reach
  0.60 as well. That is new: with 97 in 100 answers good, a kappa of 0.75 hangs on a handful of items.
- Also new: at least 10 of the rarer label, at most 10% that people can't settle, at most 5% of verdicts that follow a
  planted order. All of them make the gate stricter.
- **Three answers:** it may, it is refused, or the labels can't tell.
- **It belongs to one model with its settings, one prompt, one version of the question and one family of tasks.** Any
  other is void. The answer is worked out again from the numbers each time, so writing "may" into a file does nothing.
- **The judge of an exam comes from another model family than the one in training.** An unknown name is refused.

**Rates** (`corrected.py`)

- **Always PPI++,** not only when the judge looks biased, as EVALS §5 has it now. It takes the judge's mistakes on the
  labelled items off what it says about the rest, and trusts it only as far as it agrees with people.
- **Our own interval.** Whole conversations are the unit, one made-up item of every kind stands for what hasn't been
  seen yet, and where failures are rare the end on that side moves out.
- What people couldn't settle widens the interval to the worst and the best case.

**Repeated tries** (`tries.py`): pass^k as tau-bench estimates it, with tasks as the unit. Steps are graded by the
rewards a student practises with.

## The options, measured

`results/2026-12-26-p3-judging.json`: 1,000 tasks, 50 to 500 labels, rates of 0.50 and 0.97, five judges from good to
worse than chance, with and without conversations, 4,000 samples per cell. Scored once, after the bars were registered
and the arithmetic was chosen on other seeds. All 11 bars were met.

| Way to a rate | Lowest share of 95% intervals that hold the truth | A student 3 points worse shown as "within 3 points", at most | Width against labels alone (good judge, 200 labels, rate 0.50) |
|---|---|---|---|
| **PPI++, our interval (chosen)** | 94.8% | 3.3% | 0.67 |
| Labels alone, our interval | 94.8% | 3.3% | 1 |
| PPI, our interval | 94.2% | 3.2% | 0.77, but up to 4.3 with a bad judge |
| PPI++, the papers' interval | 71.0% | 14.6% | 0.65 |
| The judge alone | 0% | 100% | 0.45 |
| Corrected only if the judge looks biased (EVALS §5) | 0% | 99.3% | 0.49 |

The last row is why the rule should change: with few labels a biased judge often doesn't *look* biased.

| Gate, 200 items, half of them good | Gets through |
|---|---|
| True kappa 0.60 | 2.4% |
| 0.65 | 12 to 13%. Tried again with up to 400 labels: 22 to 23%. The best of five such judges: 48 to 51% |
| 0.70 | 38 to 43% |
| 0.75 | 72 to 81% |
| 0.80 | 93 to 98% |
| Says yes to everything, 97 in 100 good | never |

## Alternatives

| Option | Why not |
|---|---|
| The lower end of kappa has to reach 0.70 | Safer, but not what is registered. A judge would need a true kappa of about 0.79 to pass every second time, and one at 0.70 costs precision, not truth |
| Kappa's interval from the plain (percentile) bootstrap | On practice seeds it held in only 90 to 92% in some cells, and was [1, 1] after 200 items without a mistake. BCa, plus one more of every mistake, held in at least 93.6% of the score's samples with up to 90 in 100 good |
| Moving both ends for lopsided data | As low as 79% on practice seeds. Now an end only moves outwards |
| The package `ppi_py` | One more dependency for a dozen lines, and its interval is the 71% row. On 200 random samples ours gave the same estimate to 0.0001 |
| Labels in the trace store | A label outlives many versions of its table. One file of lines is easier to look at and to delete from |

## Consequences

- **200 labels are enough to admit a judge, rarely enough for a promotion.** With a good judge, a rate of 0.97 and 200
  labels, an equally good student is shown to be within 3 points 38 to 47% of the time, with 500 labels 60 to 87%. At a
  rate of 0.50 it is 16 to 21% and 24 to 40%. `Corrected.labels_for` says how many it would take.
- **On a task with 97 in 100 good, 200 random items hold about six bad ones,** so nearly every judge is "can't tell",
  a good one too. Such a family needs more labels, or a kind of task drawn more often, with its weight. Kappa's interval
  is also a little too short there: at a kappa of 0.85 it held in 90 to 91%.
- **Whoever tries five prompts on the same labels finds one that passes.** `nth` counts the tries. Nothing stops it.
- The people in the simulation are always right. Real ones aren't, and their mistakes pass for the judge's.
- A provider that changes a model under the same name isn't noticed. `calibrate` again now and then.
- After the score `nth` was changed to count judges tried on a smaller draw too, and two types in the measuring tool
  were put right. No number above uses either, but the hash in `evals/judging/chosen.json` is that of the scored code.
