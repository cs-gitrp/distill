# ADR-0010: The harness is a journal: the model proposes, code decides, and every step is written before it happens

**Status:** accepted, 25 Dec 2026, tightened the same evening and on 28 Dec after reviews that tried to break it · builds on the platform's ADR-0001 (our own harness) and ADR-0002 (Temporal later)

## Context

Distill's Engineer will spend GPU hours, train models and ask for them to be let near people. Five more projects will
use the same loop. What has to hold whatever the model says: it can't spend more than it was given, do something twice
because a machine restarted, approve itself, be steered by text a stranger typed into a chat, or stop without a reason.

## Decision

A small package of its own, `backend/harness` (`meridian_harness`), that knows nothing about Distill.

- **A run is a list of entries, and nothing else.** Each step goes *proposed → allowed, denied or asked → started →
  done, failed or pending → checked*. An entry is on the disk before the next thing happens. State, budgets and what the
  planner sees are worked out from the entries, so going on after a crash is reading them again.
- **Doing things once.** A crash between doing and writing leaves a step that is started and has no outcome. Then the
  action is asked whether it happened (`find`, by the step's key; a part of the key is random for each run, so the same name in a
  new journal can't be taken for the run before). An action that can't tell must be declared
  repeatable. If nobody can say, it is asked again for half an hour (the line may be down); then the run stops as
  `unsure` and a person looks. It never guesses.
- **"It never happened" is believed only when it can't still be happening.** A try that ran out of time may only be
  slow, and one whose line went dead may still arrive. The next try waits until the first one's thread has ended in this
  process, and otherwise until the action's whole time limit has passed. An answer that comes late is used. What receives the action should refuse a key
  it has seen: that is the only full guarantee, and `find` alone can't give it.
- **Long work is not waited for.** An action may answer `Pending` with a handle. The run is put down and can be picked
  up by any process, hours later. If the run ends first, the action is told to cancel what is still going. When nobody can
  look at the job any more, it is tried less and less often for about a day; then the run stops as `unsure`.
- **Budgets are reserved, then settled.** An action has to say the most it can cost. If that doesn't fit in what is left
  it is denied, and that is asked again before every new try. The planner has to say its most as well, or that it is free.
  Any cost it reserved and doesn't mention afterwards counts in full, as does all of a crashed or silent
  step.
- **The task's own code is under a clock too.** `done`, `check`, `most`, the rules, the watcher and the planner each
  have a time limit, and one that breaks or hangs ends the run as `broken` instead of holding it. Python can't stop a
  thread, so the thread itself may live on; nothing it returns is used.
- **The end is one entry.** Stopping frees what is reserved, closes the open step and tells the job outside to stop, so a
  crash can't leave half an end.
- **A run keeps its own time, which never goes back.** A machine whose clock jumps ahead can't hold a run for a year or
  keep an old one alive. What is left open: an answer's time is the answering machine's, so with a slow clock an answer
  can count a little after its deadline.
- **Code says when it is finished.** The planner may propose to finish; only the spec's own `done` makes it a success. A
  task can also refuse to be given up, and can be tied to the one set of inputs it was put together for.
- **No text from outside reaches the planner.** Results are typed. Numbers, choices, times and ids are fine; a plain
  string is refused when the action is registered. Text that must be shown is `Quoted`: short, and it marks the run, so
  from then on anything that reaches outside needs a person. Error messages stay in the journal. An id can read like a
  sentence, so there are two kinds: `Id` for names our own systems make, `TheirId` for names a stranger can choose (a
  repository, a file), which marks the run as well. Shapes that let more through than they show (extra fields, computed
  fields, custom serialisers, open patterns) are refused too.
- **A person's yes covers one thing:** the hash of the action with its arguments in that run. Another epoch, another
  model, another approval. A no closes the step even after a yes, until it has started.
- **Changed rules end a run.** A run remembers the limits it began under: budgets, time limits, tries, what is
  repeatable. Under others it isn't continued and nothing new begins; its job is told to stop once somebody cancels the
  run. The code of the rules themselves can't be
  compared, so a change there needs a new version name.
- **One at a time.** A run is held on a lease that has to be renewed; every entry is written only by its holder. After a
  clock was put right, a lease can look years old or years long: it is taken over only if nobody renews it meanwhile.
- **Always a reason to stop:** success, gave_up, out_of_budget, no_progress, planner_failed, expired, unsure, cancelled,
  broken.

## Alternatives

| Option | Why not now |
|---|---|
| Temporal from the start | Gives durable steps, but needs a server we have nowhere free to keep running. The entries map one to one onto its activities, so it can take over the running later (ADR-0002) |
| LangGraph with checkpoints | A checkpoint is saved after a node ran, so a crash inside one repeats it. Budgets, approvals and the rule about text would still be ours to write |
| Trust the prompt ("never promote without asking") | A prompt is a request, not a limit |
| Mark text as untrusted and warn the model | Works most of the time. Not letting it in works every time |

## Consequences

Every action needs a cost ceiling and a way to say whether it happened; that is the price of never doing it twice. The
planner is less clever than one that reads everything: it sees that an experiment failed as `out_of_memory`, not the log.
Left out until something needs them: subagents, skills, compaction and long-term memory (platform plan W1.15 to W1.17).
The state the Engineer sees is small and typed, so there is nothing to compact yet.
