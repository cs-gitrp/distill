# ADR-0028: The public agent exam is tau2's telecom domain, and a whole conversation is one lesson

**Status:** accepted, 29 Dec 2026 · written before any tau2 conversation was played · settles what
[EVALS §8.1](../docs/product/EVALS.md) left open; none of its bars moves

## Context

Distill's claim is about agents, and so far its evidence is a single step of one. tau2-bench is the public exam for the
whole job: an agent talks to a customer, follows a policy and uses tools, and the customer has a phone in hand and has to
press the buttons. Everybody can repeat it. We have two T4 cards for about twelve hours a week and no money, so nothing
in it may need a bought model.

We read version 2.0.0 (MIT) before deciding, but not the exam's tasks: those were only counted.

| Domain | To learn from / exam | What decides whether a conversation was solved |
|---|---|---|
| airline | 30 / 20 tasks | The state of the database, and a model that judges what the agent told the customer |
| retail | 74 / 40 | The same, and a model that judges whole sentences |
| **telecom** | **74 / 40** | **The state of the phone and of the account at the end. No model is asked** |

## Decision

**Telecom only, at version 2.0.0 (`989d328`), installed from its own lock file, with nothing in it changed.** The claim then
says "on tau2's telecom tasks", never "on tau2". EVALS named three domains; the other two would need a judge we would
have to buy or trust.

**Who plays whom**

| | |
|---|---|
| The teacher | gpt-oss-20b, which we run ourselves, so its answers may teach (ADR-0009). How long it thinks (`low` or `medium`) is chosen on 20 practice tasks: the one that solves more, `low` if they are level |
| The customer | gpt-oss-20b at `low`, the same for every agent, with chance on (0.7) and the same seeds. tau2 keeps chance off, but on our own server the four tries of a task would then be one conversation four times |
| The students | Qwen3.5-2B and Qwen3.5-4B (ADR-0002). The one that solves more of the practice tasks sits the exam, the smaller if they are level |
| Everything else | As tau2 has it: its agent, its instructions, chance off for the agent, 200 steps, 10 tool errors |

The agent's calls go through Distill's gateway like those of any app: one run for each conversation, and the mark is told
as that run's outcome.

**Three sets of tasks that share no combination of faults.** The 74 tasks tau2 gives for training teach. Its 40 exam tasks
are played once by each agent. For every choice in between there are 20 practice tasks, drawn by hash from the 2,171
that tau2's generator made and that are in neither set, with the same mix of kinds and numbers of faults as the training
tasks. A program refuses an exam task anywhere else.

**A solved conversation is one lesson, whole.** The student sees all of it and learns every turn the teacher wrote; not
what the customer or a tool said, and not the greeting, which tau2 writes itself. A conversation that wasn't solved teaches
nothing: the end state says so, not an opinion.

For this a conversation has to look the same to the model at every turn. Qwen's own chat template takes the (empty)
thinking part out of earlier turns, so what was learnt in one piece would never be asked in one piece. We use the same template
without that step, in training and in serving. It also means that a server can keep what it has read and only read
what is new.

**Who gets the blame when something breaks.** An agent that writes a call nobody can read, or runs out of room, has not
solved the task. tau2 leaves such conversations out of its average; we count them. If the simulated customer breaks, the
conversation is played again with another seed, at most twice, and then counts as not solved for whoever was playing. If
our server breaks, the job stops, and what is unfinished doesn't count.

**What a conversation costs**, settled before any was played. Both sides are counted over the first try of every task.

- The teacher: its tokens at Groq's list price. An agent reads the same text again at every turn, and Groq takes half off
  for what it has just read. So every token that our own server had read before gets that discount, although Groq
  doesn't promise it. That makes the teacher cheaper and our bar harder to meet.
- The student: the time one rented T4 needs. In the exam its card also waits for customers, so its calls are sent
  again afterwards, in their order and as many conversations at once, to a server that hasn't seen them. As for the
  rewriter this assumes that the machine always has work. What the card took in the exam, waiting included, is
  published beside it.

**A program holds the exam shut** (`backend/tools/tau2_exam.py`). It opens for the teacher, for the student that
solved more of the practice tasks, and for that student's untrained model, and only while a plan is open in the ledger
and game, weights, lessons and training settings are the plan's.

## What 40 tasks can and can't show

With four tries of each task the 95% interval of the difference is about eight or nine points wide on each side
(simulated, two equal agents). A student that is really 12 points worse would still land within the bar of 5 points
about one time in ten. So the interval stands next to the result everywhere, and "as good as" is not said.

Two more conditions, set now, because the bar alone could be met for a bad reason:

- **The teacher has to solve at least 30% of the exam's conversations.** Being 5 points behind a teacher that can't do the
  job proves nothing, and then that is what we publish.
- **The student has to beat itself before training** on the first try of every task, with an interval above zero.
  Otherwise the size was enough and the training wasn't the reason.

## Options

| | For | Against |
|---|---|---|
| **Telecom, marked by the end state** (chosen) | Nobody's opinion in the mark. The customer acts too, which is the hardest kind | One domain |
| All three, with a free model as judge | The usual headline number | A judge that was never compared with people (ADR-0020), and nobody could compare our number with theirs |
| Airline by looking for words | No judge | 20 exam tasks, so an interval of 11 or 12 points on each side; not tau2's own scoring any more |
| One lesson for each turn | Works with any template | The same text is read again at every turn, about ten times the training |
| Learn from failed conversations too, up to the mistake | More lessons | Where the mistake was is an opinion |
| More training tasks from the generator | 2,171 instead of 74 | tau2 says which 74 are for training. Kept for a second round, and then it will be said |

## Consequences

- Our scores can't be put next to the leaderboard's: another customer, another chance setting. They compare two agents
  under the same conditions, which is what Distill promises to do.
- The customer and the teacher are the same model. If that helps anybody, it helps the teacher.
- What people think of these conversations stays open until Chandan has played the customer on 30 of them (EVALS §8.1).
- Reinforcement learning on the same tasks comes after this and starts from its student.
