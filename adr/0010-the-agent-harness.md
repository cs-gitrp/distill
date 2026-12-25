# ADR-0010: The harness is a journal: the model proposes, code decides, and every step is written before it happens

**Status:** accepted, 25 Dec 2026 · builds on the platform's ADR-0001 (our own harness) and ADR-0002 (Temporal later)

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
  action is asked whether it happened (`find`, by the step's key). An action that can't tell must be declared
  repeatable. If nobody can say, it is asked again for half an hour (the line may be down); then the run stops as
  `unsure` and a person looks. It never guesses.
- **Long work is not waited for.** An action may answer `Pending` with a handle. The run is put down and can be picked
  up by any process, hours later. If the run ends first, the action is told to cancel what is still going.
- **Budgets are reserved, then settled.** An action says the most it can cost. If that doesn't fit in what is left it is
  denied. What a crashed or silent step really cost isn't known, so its whole reservation counts.
- **Code says when it is finished.** The planner may propose to finish; only the spec's own `done` makes it a success.
- **No text from outside reaches the planner.** Results are typed. Numbers, choices, times and ids are fine; a plain
  string is refused when the action is registered. Text that must be shown is `Quoted`: short, and it marks the run, so
  from then on anything that reaches outside needs a person. Error messages stay in the journal.
- **A person's yes covers one thing:** the hash of the action with its arguments in that run. Another epoch, another
  model, another approval.
- **One at a time.** A run is held on a lease that has to be renewed; every entry is written only by its holder.
- **Always a reason to stop:** success, gave_up, out_of_budget, no_progress, planner_failed, expired, unsure, cancelled.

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
