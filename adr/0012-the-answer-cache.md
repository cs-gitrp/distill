# ADR-0012: The answer cache gives the same person the same answer, and no model decides what "the same" is

**Status:** accepted, 26 Dec 2026 · rung 0 of ADR-0006 · keeps the promises of ADR-0003 about deletions

## Context

The cheapest answer is one that was given before. It is also the easiest way to hurt somebody: a cache that is a little
too generous tells one person what another one asked, answers "after 48 hours" with what is true after 24, or keeps
giving out something that was deleted. Nobody notices, because a wrong answer from a cache is as fluent as a right one.

## Decision

**Off, until an app's setup names the task:** `"cache": {"faq": {"minutes": 60, "shared": false}}` in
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

### The same question in other words: tried twice, and left out

"What's the fee?" and "Tell me the fee" could share an answer. "Can I cancel after 24 hours?" and "after 48 hours" must
not. We wrote pairs of both kinds and registered a bar before scoring anything.

**An embedding model with a threshold** was the design. Two were compared on the practice half (222 rewordings, 483
near-misses, [results](../results/2026-12-26-l1-cache-practice.json)). To both, "Can **I** cancel my order?" and "Can
**you** cancel my order?" are closer than most real rewordings are to each other. With thresholds from 0.80 to 0.95, 86
to 482 of the 483 near-misses got through.

**Rules without a model** came next: a question was brought to a plain form, and equal forms shared an answer.

| Scored once each | Near-misses that got a wrong answer (bar: the 95% interval ends under 1%) | Rewordings found |
|---|---|---|
| [The author's own test half](../results/2026-12-26-l1-cache.json) | 0 of 489, up to 0.61% | 32 of 229 (14%) |
| [A second set](../results/2026-12-26-l1-cache-second-set.json), by a writer who didn't know the rules, with marks a second reader agreed on. The rules were stricter by then, after a review | 0 of 771, up to 0.39% | **3 of 337 (1%)** |

So the rules were safe and nearly useless. They knew how their author rewords a question. 170 lines of English, Hindi
and Hinglish in the gateway for one hit in a hundred is a bad trade, so they are gone (last in commit `58f0b01`). The
pairs stay in `evals/cache/`: whoever tries again can be measured on them.
## Alternatives

| Option | Why not |
|---|---|
| Embeddings with a threshold, or rules for other wordings | See above |
| Ask a small model whether two questions mean the same | A call that costs what the cache should save, and one more model to examine. It is the next thing to try, for `shared` tasks with a long prompt, once there is traffic that shows how often people reword |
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
