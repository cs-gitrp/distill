# ADR-0013: A recorded run becomes an environment, and every answer in it says how far it can be believed

**Status:** accepted, 26 Dec 2026 · carries out TRD §7.10, §7.11 and §8.4

## Context

To practise, a small model has to do things and see what happens. The real tools can't always be asked: some cost
money, some write, and the shop of last Tuesday is gone. A recording only knows what happened when the big model did
it. So an environment has to make up for what isn't recorded, and a model in training finds every place where that was
done badly: a payment that is always accepted, a simulated tool that can be talked round, a reward for saying it is
done.

What we record first makes it harder. DocuMind never offers its model a tool. Its agent is a chain of prompts that
searches by itself, so its recordings hold no tool calls at all.

## Decision

A package of its own, `backend/envs` (`distill_envs`). It runs no model and imports no trainer.

**Episodes**

- **Read from the last request.** An agent sends its whole conversation again with every step. The last request went
  through the scrubber in one piece, so a stand-in name is the same in a call and in its result. The earlier ones have
  to agree with it to the letter, in the arguments of a call too. Only a name may differ, because the scrubber can give
  one another stand-in in another request, and the time of day in a system prompt.
- **All or nothing.** A run with a gap, without an end or with a cut-off answer is no episode. It is counted with the
  reason.
- **It carries every model that answered,** so a training part goes through the same gate as any other training set:
  split by time and person, test data out, and stopped when a teacher's terms don't allow it (ADR-0016).
- **The teacher goes first.** Before a student sees an episode, its own recorded calls are played through the finished
  environment and graded. The episode is left out and counted where a tool says something else than in the recording,
  where the teacher doesn't get full marks, and where no part of the reward can read its answer.
- **A chain is read as what it does.** DocuMind's plan becomes one call of `search_document`, with the passages of its
  answer prompt as the result. The student still sees DocuMind's own prompts, to the letter.

**Tools**

- **The owner of an app says what a tool does:** it only reads, it reads what a run can change, or it changes something.
  Nothing is guessed from a name, and a tool nobody declared counts as one that changes things.
- **Every answer carries its level.** In this order: the run's own recording after the same changes (F1), the live tool
  (F0), another run's recording (F1), a nearly equal call (F2), a simulation (F3), "tool unavailable" (F4). An episode
  with a private copy of its world is answered by that alone, writes included.
- **A level is closed until it was measured for that tool.** Recorded runs are held out and the teacher's calls asked
  again, from a pool without that run and without others of the same conversation. The bars were registered before.
  Too few calls to tell is closed too.
- **A change is never invented.** It is answered from the run's own recording or by a private copy, or refused.
- **A change that failed is none.** A student that gets it right at once stands where the teacher stood after its second
  try, and doesn't have to repeat the teacher's mistake for full marks.
- **The same episode, calls and seed give the same answers.** What a live tool or a simulation said once is kept.

**Rewards**

- **Parts earn, cost, or are a gate, and are not all added up.** Parts that earn are averaged. Costs only multiply that
  down: added, "no unneeded call" would pay a student for doing nothing. Gates and safety give nothing for being met.
- **Nothing a student says it did counts.** Calls count by what was called, changes by a hash of how things stand, an
  answer by the facts in it that a tool gave in that very try.
- **A try that left the map is left out of its group only if it isn't below the group's average.** Left out always, it
  would teach a weak student to walk off: nothing there would count against it.
- **A change the teacher didn't make gets the floor,** also if the environment refused it: about something else (told by
  the codes in the call, such as an order or an address), or once more than the teacher did there, whatever the amount or
  the words. A change that ends the same in a world of its own is fine in any steps. A wrong amount or other words for
  the right thing are a mistake and no more.
- **A judge gives no marks.** It points at words, and code looks whether they are there. Without a comparison with
  people (200 items, kappa 0.70, that very model and prompt) its weight has to be 0.

## Alternatives

| Option | Why not |
|---|---|
| Write environments in the format of `verifiers`, as the TRD had it | Its shape changed completely in 0.5, and it pins an `openai` older than ours. Ours stays plain Python; two thin adapters follow theirs and TRL's, and GitHub Actions runs both for real |
| Let the student call the live tools | Not repeatable, not free, and one of them pays money |
| Simulate everything with a model | Easiest to build and easiest to fool. It is the last resort, measured, and never evidence |
| Guess from a tool's name or description whether it writes | Wrong once is a refund nobody asked for, taught as fine |
| One number per environment for "fidelity" | The `stock` tool of the made-up shop agrees in half of its fields and is useless |
| Embeddings for near calls from the start | Needs a model at run time. Fields and words come first; a meaning can be put in, and is measured like the rest |

## Consequences

- An app owner has one more thing to write down: a line per tool. Without it everything but the exact replay is closed.
- **What another run found stands in for a missing recording only where it was measured.** For DocuMind that needs to
  know which document was searched. The recordings don't say, so until they do its environment is the exact replay.
- **DocuMind's episodes can't be practised in TRL's loop or in `verifiers`.** Both only add to one conversation, and
  DocuMind writes its model a new prompt after the search. They can be played, graded and compared (`play`).
- **A change with free text in it needs a private copy of its world.** From a recording it is only answered letter for
  letter, so an honest letter in other words is refused, and the try has left the map.
- The walls around a live tool hold back mistakes, not an attacker: its own process, no secrets, a clock, a limit on
  size, no network. Code nobody trusts needs a virtual machine (TRD §7.10).
- Facts are found by their form, not by their meaning. "Refunded 1499" and "not refunded 1499" are the same to
  `answer_facts`; that is what a calibrated `grounded` or `rubric` is for. An answer without such a fact (yes or no, or
  one of two things the question names) can't be read at all, so until there is such a judge those runs are left out.
- **What a world's state doesn't show, nobody sees.** A change too many that leaves the state as the teacher left it is
  taken for another way to the same end. And a world is only compared with the recording in the calls the teacher made: a
  tool it never called in that run is believed unchecked.
- `verifiers` has no groups, so there a try that left the map keeps what is known of its marks and is told apart by
  `usable`. Evidence for a promotion never uses it.
