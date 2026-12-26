# ADR-0012: The answer cache gives the same person the same answer, and no model decides what "the same" is

**Status:** accepted, 26 Dec 2026 · rung 0 of ADR-0006 · keeps the promises of ADR-0003 about deletions

## Context

The cheapest answer is one that was given before. It is also the easiest way to hurt somebody: a cache that is a little
too generous tells one person what another one asked, answers "after 48 hours" with what is true after 24, or keeps
giving out something that was deleted. Nobody notices, because a wrong answer from a cache is as fluent as a right one.

## Decision

**Off, until an app's setup names the task:** `"cache": {"faq": {"minutes": 60, "shared": false, "reworded": false}}` in
its row of `DISTILL_APPS`. A setting that is misspelt or unclear stops the start.

- **The same request.** The key is a keyed hash of tenant, app, task, provider address, person and the whole request.
  Only what can't change the answer is left out (`stream`, `stream_options`, `user`, `safety_identifier`,
  `prompt_cache_key`). A field we don't know counts, and so do `seed`, `temperature`, spaces and `1` against `1.0`. The
  order of fields at the top is ignored, but not deeper: in a schema it decides the order of the answer.
- **The same person.** An answer is one draw from the model. Shared, one person's bad draw is everybody's, and a quick
  answer tells that somebody has asked before. `shared` is for tasks whose answers are the same for everybody.
- **In memory, up to a day.** At most 2,000 answers and 64 MB, the least used go first. Nothing on disk to delete later.
- **Only what a deletion can find again.** The rule for text in the store holds here: a call that doesn't name its user,
  conversation and sources isn't cached, nor is one in private mode. `/v1/forget` empties the cache first, then the
  store, then the cache again for what came in meanwhile, and only then says 200. An answer still on its way is marked,
  and dropped when it arrives. If the store fails the caller gets a 503, but the cache is clean already.
- **Only whole answers of the original model that the app can read.** Not a cut one, a refusal, a tool call with broken
  arguments, or one that was looked up on the web. A student's answers are never kept, so a rollback leaves none behind.
- **One plain form inside, JSON or a stream outside,** whichever the caller asks for. Each time with a new id, as apps
  file answers under it. The ids of tool calls stay: the app sends them back, and only then is a repeated run a repeat.
- **It fails open.** Whatever goes wrong in it, a model answers.
- **Recorded as route `cache`,** with the tokens it saved. Such rows never become training data, and no rollout hears of
  them. Training takes the routes it knows, so a new one stays out by itself.
- **`X-Distill-Route: original` goes past it** and drops the person's own entry. A shared one stays, or one person could
  ask until everybody gets the answer they want.

### Two equal requests at once: both go to the model

| | Second one waits for the first | Both go (chosen) |
|---|---|---|
| First is slow or stuck | The second is as late. People retry exactly then, and the retry would wait for the very call it wants to replace | The second has its own chance |
| First fails, or its caller leaves | The second has to start over, later than without a cache | Nothing happens to it |
| Streaming | Wait for all of it, or copy a stream that may still break off | Each has its own stream |
| Asked twice on purpose, for two opinions | Gets one opinion twice | Gets two |
| Cost | One call | Two calls, once. The later answer is kept |

Waiting pays when hundreds ask the same in one second. Then it belongs in front of `shared` tasks only, with a limit.

### Different words: rules, and no embedding model

With `reworded`, the last message of the user counts in its *plain form*: "What's the fee?", "Tell me the fee" and "The
fee?" are one. Everything before it has to match exactly, and it never applies where a tool could be called. The rest of
this design was an embedding model with a threshold and a check of numbers and names. We measured two first, on the
practice half (`results/2026-12-26-l1-cache-practice.json`, 222 rewordings, 483 near-misses):

- To both models "Can **I** cancel my order after 24 hours?" and "Can **you** cancel…" are closer than most real
  rewordings are to each other. So are, in Hindi, what Radha gave Mohan and what Mohan gave Radha.
- By the rule we had registered, neither got a threshold: at 0.995 near-misses still came through every check. Allowing
  no false hit at all, the better one found 11 of 222 rewordings by itself.
- A check strict enough to stop them does the work alone. And a model costs every miss 14 to 15 ms on a GitHub runner
  (the middle one), and its place in memory. The plain form is part of the key: one look, no second index, no threshold to drift.

Then the author attacked the rules themselves and got 27 of 31 ordinary questions wrong, with **no** false hit among the
483 pairs. "How is the pay?" had the plain form of "How do I pay?". Rules had to go until all of them held; the pairs
are tests now. What is left, on the test half (`results/2026-12-26-l1-cache.json`, scored once):

| | |
|---|---|
| Near-misses that got the wrong answer | 0 of 489. The one-sided 95% interval ends at 0.61%, and the bar is under 1% |
| Rewordings found | 32 of 229 (14%): English 20 of 147, Hinglish 7 of 49, Hindi 5 of 33 |

A reviewer then found six more ordinary pairs that shared an answer, "zeros in 100!" and "zeros in 100?" among them. The
rules are stricter since: they find 38 of the 222 rewordings of the practice half instead of 40, still with no false hit.
Today's version has no score of its own on the test half, which is used up.

The first version met the bar. But one person wrote the pairs, the rules and the attacks, and the rules have changed since,
so **`reworded` is closed: the gateway doesn't start with it.** It opens when the rules pass a second set, written against
them by somebody else.

## Alternatives

| Option | Why not |
|---|---|
| Embeddings with a threshold (RedisVL, GPTCache and the like) | See above. With thresholds from 0.80 to 0.95, 86 to 482 of the 483 near-misses came through, depending on the model |
| Ask a small model whether two questions mean the same | A call that costs what the cache should save, and one more model to examine. Could follow for `shared` tasks |
| Redis | A second place deletions have to reach, and one more server. Worth it with more than one gateway process |
| Keep the provider's bytes and play them back | Only serves callers who ask the same way, with the same id each time |
| Share between people by default | More hits, for the wrong reasons |
| Also keep a student's answers | A bad one would outlive the rollback |

## Consequences

It only pays where people repeat themselves: suggested questions, retries, a page that asks on every load, an agent run
twice. How often that is in real traffic is unmeasured; `/v1/health` counts hits and misses. A look that finds nothing
takes under 0.1 ms for a short request and under 1 ms for a 90 KB one (99 of 100, on a GitHub runner).

Left open: the cache belongs to one process, as the store does. The last 10,000 deletions are remembered, and none after
a restart, but then the cache is empty as well. Streams longer than 250 KB aren't kept. A `shared` task has one answer
for everybody until its time is up, also when it was a bad draw: the setup's minutes are the longest it can last. The
tenants of one server share its room, so a busy one pushes out what others had.
