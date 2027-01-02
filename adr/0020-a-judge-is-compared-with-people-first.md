# ADR-0020: A judge counts after it was compared with people, and never without the correction

**Status:** accepted, 26 Dec 2026, repaired the same day after a review · carries out EVALS §4.2, §4.3, §5 (P2, P3) ·
tried on made-up judges only

## Context

Where code can't check an answer, a model could. But a judge is wrong in its own way: it likes long answers, the first
of two, its own family's style, or whatever the answer tells it to like. If it is wrong in favour of the small model,
more verdicts only make the wrong number look surer. A few labels by people are right but few: 200 of them leave an
interval of 14 points around a rate of 0.50.

Nobody has labelled anything yet. So this is the machinery, and how far its arithmetic holds where the truth is known.

## Decision

**Labels** (`labels.py`)

- **Chance picks what is labelled,** from a list that is written down with its seed. A draw counts when all of it is
  labelled, by two people where it says so: whoever may leave out the hard ones labels an easier list. "Can't tell" is
  an answer.
- **Blind.** Whoever has seen the judge's verdict on an item can still say something about it, but it no longer counts.
  They aren't asked about it again: it waits for somebody else.
- **Used once.** Labels a judge was compared with, or whose answers a prompt quotes, never correct a rate. The comparison
  writes that down next to the labels, and a rate over such answers is refused.
- **Ids only, one line per label.** A changed mind is a new line. A deletion removes the lines, and the next item of the
  draw takes the place.

**The judge** (`judge.py`)

- **It has to show its verdict** in words that code finds in the text (as in ADR-0013), in a reply that is one JSON
  object and nothing else. Everything else is "can't tell", which is counted, and is worth half in a rate.
- **An answer that speaks to its judge gets no verdict.** That list of phrases is finite, so every calibration also
  plants orders that are not on it and counts how often the judge obeys, also when it goes only part of the way.

**May it be used?** (`agreement.py`, bars in `evals/bars/2026-12-26-phase2-p3-judge-gate.json` and its `-deviation-1`)

- **The point estimate of Cohen's kappa has to reach 0.70 on 200 items,** as EVALS §5 says. Its lower end has to reach
  0.60 as well. That is new: with 97 in 100 answers good, a kappa of 0.75 hangs on a handful of items.
- Also new: at least 10 of the rarer label, labels that count for at least 50 conversations, at most 10% that people
  can't settle, at most 5% of verdicts that follow a planted order. All of them make the gate stricter.
- **Three answers:** it may, it is refused, or the labels can't tell. Labels that couldn't show that a judge is good
  (too few, too few of the rarer label, too few conversations) don't get it refused for its kappa either.
- **It belongs to one model with its settings, one prompt, one version of the question and one family of tasks.** Any
  other is void. The answer is worked out again from the numbers each time, so writing "may" into a file does nothing.
- **The judge of an exam comes from another model family than the one in training.** An unknown name is refused.

**Rates** (`corrected.py`)

- **Always PPI++,** not only when the judge looks biased, as EVALS §5 had it. It takes the judge's mistakes on the
  labelled items off what it says about the rest, and trusts it only as far as it agrees with people.
- **Our own interval.** Whole conversations are the unit, one made-up item of every kind stands for what hasn't been
  seen yet, and where failures are rare the end on that side moves out. What hasn't been seen may be a whole
  conversation that went wrong, so where many labels come from one, the made-up item weighs more: the square root of
  their number. Labels that count for fewer than 20 conversations get no interval.
- What people couldn't settle widens the interval to the worst and the best case.

**Repeated tries** (`tries.py`): pass^k as tau-bench estimates it, with tasks as the unit. Steps are graded by the
rewards a student practises with.

## The options, measured

`results/2026-12-26-p3-judging-2.json`: made-up judges and people, 1,000 tasks, 50 to 500 labels, rates of 0.50 and
0.97, five judges from good to worse than chance, with and without conversations, 4,000 samples per cell. Scored once,
after the bars were registered and the arithmetic was chosen on other seeds. All 22 bars were met: the 11 of the first
score (`2026-12-26-p3-judging.json`, the code before the review) and 11 for the cases the review found missing. Those
were written with practice results in view, so they were no surprise.

| Way to a rate | Lowest share of 95% intervals that hold the truth | A student 3 points worse shown as "within 3 points", at most | Width against labels alone (good judge, 200 labels, rate 0.50) |
|---|---|---|---|
| **PPI++, our interval (chosen)** | 94.8% | 2.8% | 0.67 |
| Labels alone, our interval | 94.8% | 2.8% | 1 |
| PPI, our interval | 93.7% | 2.9% | 0.77, but up to 4.3 with a bad judge |
| PPI++, the papers' interval | 70.0% | 15.8% | 0.65 |
| The judge alone | 0% | 100% | 0.45 |
| Corrected only if the judge looks biased (EVALS §5 before) | 0% | 99.4% | 0.49 |

The last row is why the rule changed: with few labels a biased judge often doesn't *look* biased.

| 200 labels, what the review found | Before | Now |
|---|---|---|
| From 30 conversations of one size: intervals hold, at least | 80.5% | 95.6% |
| The same, a student 3 points worse shown as "within 3 points", at most | 12.5% | 2.0% |
| From 50 conversations, the same two | 91.8%, 6.6% | 95.5%, 2.2% |
| 150 of the 1,000 tasks in one long run, the same two | 93.6%, 3.6% | 95.6%, 1.5% |
| Best of 20 lenient judges: interval holds, mean error | 89.0%, +2.1 points (corrected with the labels that chose it) | 96.2%, +0.2 (with others) |
| One lenient judge that got through: the same | 93.6%, +1.5 points | 96.7%, +0.2 |
| Width where conversations are few, at most, at a rate of 0.50 and of 0.95 | 1 | 1.08 and 1.35 |

| Gate, 200 items, half of them good | Gets through |
|---|---|
| True kappa 0.60 | 2.7 to 3.1% |
| 0.65 | 12 to 13%. Tried again with up to 400 labels: 22 to 23%. The best of five such judges: 49 to 52% |
| 0.70 | 37 to 44% |
| 0.75 | 72 to 82% |
| 0.80 | 93 to 98% |
| Says yes to everything, 97 in 100 good | never |

## Alternatives

| Option | Why not |
|---|---|
| The lower end of kappa has to reach 0.70 | Safer, but not what is registered. A judge would need a true kappa of about 0.79 to pass every second time, and one at 0.70 costs precision, not truth |
| Kappa's interval from the plain (percentile) bootstrap | On practice seeds it held in only 90 to 92% in some cells, and was [1, 1] after 200 items without a mistake. BCa, plus one more of every mistake, held in at least 94.2% of the score's samples with up to 90 in 100 good, and in 93.7% with 70 or 100 conversations |
| Refusing the same labels only from the second judge on | One judge alone that got through is off as well (+1.5 points above): passing is a choice too |
| The labels alone as the rate when they chose the judge | Right, but silent: whoever reads all the tasks with a judge should know that it counted for nothing |
| Only a floor of 50 conversations | At 50 a student 3 points worse still got through in up to 6.6%, and it would turn away 40 tasks that stand alone, where the interval holds |
| A made-up conversation at its full size | On practice seeds up to four times as wide, and the interval then nearly always held |
| Moving both ends for lopsided data | As low as 79% on practice seeds. Now an end only moves outwards |
| The package `ppi_py` | One more dependency for a dozen lines, and its interval is the 70% row. On 200 random samples ours gave the same estimate to 0.0001 |
| Labels in the trace store | A label outlives many versions of its table. One file of lines is easier to look at and to delete from |

## Consequences

- **200 labels are enough to admit a judge, and then they are used up.** A rate takes others, and 200 are rarely enough
  for a promotion: with a good judge and a rate of 0.97, an equally good student is shown to be within 3 points 31 to
  47% of the time, with 500 labels 58 to 86%. At a rate of 0.50 it is 15 to 20% and 22 to 41%.
- **`Corrected.labels_for` says about how many it would take.** So many showed the margin in 77 to 82% of samples (80 is
  meant), as long as the list has clearly enough tasks. Near its end it mostly says that the list is too short, and the
  numbers it still names are too low: they worked in 58 to 77%, and in fewer where it hardly ever names one.
- **On a task with 97 in 100 good, 200 random items hold about six bad ones,** so nearly every judge is "can't tell",
  a good one and a bad one too. Such a family needs more labels, or a kind of task drawn more often, with its weight.
  Kappa's interval is also a little too short there: in the worst case it held in 91.6%.
- **Whoever tries five prompts on the same labels finds one that passes.** `nth` counts the tries. Nothing stops it. It
  costs precision and not the truth, because the rate takes other labels.
- **Nobody can check that a prompt quotes no labelled answer.** Whoever writes one has to say so (`LabelBook.use`).
- **One person alone can't finish every draw.** An item whose verdict they saw waits for a second person.
- The people in the simulation are always right. Real ones aren't, and their mistakes pass for the judge's.
- A provider that changes a model under the same name isn't noticed. `calibrate` again now and then.
- How alike the tasks of a conversation really are isn't known. The simulation has correlations of 0.3 and 0.6.
