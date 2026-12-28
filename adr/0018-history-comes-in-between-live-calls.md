# ADR-0018: History comes in between live calls, and the sender holds what is left

**Status:** accepted, 26 Dec 2026

## Context

An app can bring the calls it has already made (C5). Each one has to be cleaned of personal details, which takes from a
few hundredths of a second to seconds, and a history has thousands. Three rules pull against each other: an import must
never slow a live call or cost one its record, nothing raw may be written to disk, and the app must be able to trust the
answer that a call is in.

## Decision

- **One scrubber, two queues.** An import works in the place of the one who scrubs, a tenth of a second at a time, and
  only while no live text waits there.
- **The answer comes within about 20 seconds, finished or not** (8 for OpenTelemetry, whose exporters give up after 10).
  Only a 200 means that every line was dealt with. Otherwise it is a 503 with how much is left, and the sender sends the
  same lines again. What is in already is known by a keyed code of its id, so nothing goes in twice.
- **One request at a time for an app,** at most 5 MB, so its memory has a limit.

The SDK's command does the sending again. For anyone else it is one rule: repeat until it says 200.

## Alternatives

- *Take the file, answer 202, work in the background, and let the app ask how it goes.* The usual way, and nicer to
  call. But the text would wait in memory, where a restart loses it after we said we had it, or on disk, where nothing
  raw may be.
- *A recorder of its own for imports.* The store has one writer and the scrubber is one process, so both would queue
  there anyway, only without live calls going first.
- *One long answer, however long it takes.* Proxies cut a connection that is silent for a minute or two, and the sender
  would know nothing.

## Consequences

While live calls keep the recorder busy all the time, an import stands still, and the command gives up after ten minutes
without a step forward. One call that is being cleaned can't be interrupted, so the text of a live call may wait for it.
Its answer never does, nor, since 28 Dec 2026, its counts ([ADR-0014](0014-one-server-with-spares.md)). A run that is being imported while the server restarts can end up as two.
