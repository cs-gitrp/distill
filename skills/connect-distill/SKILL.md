---
name: connect-distill
description: Connects an app that calls a language model (OpenAI-style API, any language) to a Distill server, so that its calls are recorded as runs and can later be answered by a cheaper model. Use when somebody asks to add, integrate, wire up or check Distill or distill-sdk in a repo, to send model calls through a Distill gateway, to mark private chats, to report outcomes such as thumbs, or to delete a user's data at Distill.
---

# Connect an app to Distill

Distill is a server between an app and its model provider. It passes every call on, records it, and later lets a small
model take over the jobs that it can prove to do as well. For that it has to know which calls belong together, whose
they are, and how it went. That is what you add.

You need two settings of the app, read from its environment:

| Setting | What |
|---|---|
| `DISTILL_URL` | the Distill server, such as `https://distill.example.com` |
| `DISTILL_API_KEY` | the app's own key for it |

If nobody gave you values, wire it up anyway: without `DISTILL_URL` the code below is off and calls the provider as
before. Set both or neither: an address without a key stops the app at its start. Never write a key into a file. Add
both names to the app's example settings and to its README. The app's old settings, its provider's address and key,
**stay**: they are the way out when Distill is down. The model names, prompts, parameters and answers stay as they are too.

## 1. Read the app first

Find all of these before you change anything, and write the list down:

1. **Every place that calls a model**, also in scripts, workers, background jobs and embeddings, and every client object.
   Search for `openai`, `chat/completions`, `base_url`, `baseURL`, `/v1/`, `api_key`.
2. **The pieces of work.** One piece is what one request, message, file or job sets off, from its first call to its last:
   answering a question, filing an invoice. Not one call, not one chat, not the whole program.
3. **Whose it is:** the ids of the user, the conversation and the documents that were read for it.
4. **Private or incognito modes.**
5. **Signals of how it went** that the app has already: thumbs, a valid result, a ticket opened again.
6. **Every place where the app deletes** a user, a chat or a document.
7. **Where work leaves its caller:** streamed answers, generators, threads, queues.

## 2. One Distill for the whole app

Pick the guide for the app, and read it whole before you write code:

- Python: [references/python.md](references/python.md)
- TypeScript or JavaScript on a server: [references/typescript.md](references/typescript.md)
- any other language, or a client the SDK can't reach: [references/by-hand.md](references/by-hand.md)

Both SDKs make one object with the address, the key and a `fallback` (the provider's own address and key). Every client
that calls a model takes its address and key from it. Leave no client behind that still goes to the provider by itself.

## 3. One run for each piece of work

Put a run around it, as near to the start as the ids are known, so that all of its calls are inside:

- **The task** is a short fixed name for the kind of work, such as `support` or `invoice`. It must not have a name, an id or a
  question in it. Two different kinds of work get two names. When one piece has steps that are jobs of their own (rewrite the
  question, then answer it), keep one run and give the step its own name (the guides show how). The call that makes the result
  keeps the run's name.
- **`user`, `conversation`:** the app's own ids. Prefer the id of the database to an email address.
- **Work for nobody in particular,** such as filing an invoice, has no user or no conversation: leave out what it doesn't have.
  Distill then keeps counts, not text. Whoever runs the server can allow more; tell the person.
- **`sources`:** the ids of the documents whose text went into the calls. A document is anything that the app keeps under an id
  and could delete one day: a file, an article, an order that a tool looked up. An empty list means *none were used*. When you
  can't know them yet, leave it out, and say them as soon as they are found, before the call that reads them (the guides
  show how). When the app has no such ids, leave it out for good: Distill then keeps counts, not text. Never say "none"
  to make it keep more.
- **Earlier answers count too.** A chat that sends its history along sends the documents' words in it: name the documents of
  the earlier turns as well.
- **Never make up an id.** No `"anonymous"`, no `"default"`: a deletion would hit everybody.

## 4. Private means nothing is kept

When the app has a private mode, pass it on: `private=True` / `private: true`. A run doesn't reach into a thread, a queue,
or (in Python) a generator by itself, and **what it doesn't reach is recorded like any other call**. So check the streamed
answer of a private chat above all.

## 5. How it went

Send only what the app really knows. `success` when the result was checked (it parsed, the test passed), `thumbs` when a
person pressed one, an `event` such as `ticket_reopened`. A call that didn't raise is no success. For a signal that comes
later, keep the run's id with the answer (in the same row, or in the response to the page) and send it then.

## 6. Deletions

In every place from point 6 of your list, also delete at Distill, by the same id that the runs gave: `distill.forget(...)`.
It raises when nobody said that it happened. **Don't swallow that.** Do what the app does when its own delete fails: answer
with an error, or put the id into its queue and try again. The person must not read "deleted" when it isn't.
If the app deletes its own record first and can't ask again without it, ask Distill first.

From then on Distill refuses their text too, so an answer that is still being written leaves nothing behind. **While Distill
is off, deletions don't reach it:** before somebody takes `DISTILL_URL` away for good, what was recorded has to go first.

## 7. Check it

1. The app's own tests, without `DISTILL_URL`: all as before.
2. `python scripts/check.py` with both settings: is the server there, and does it know the key?
3. With `DISTILL_URL` set, use the app once for each kind of work. Its log must not say `a call belongs to no run`. Then, if you
   have a reading key (`DISTILL_READING_KEY`):
   `python scripts/check.py --runs 10`. Every piece of work must be one run, with its task, all of its calls and its outcome.
4. A private chat, streamed too, must not be in that list.
5. Delete something, and look again.
6. `DISTILL_URL=http://127.0.0.1:9` (nobody is there): the app must still answer, by way of its provider. The first
   call may take longer: it waits for the dead address until the client's own time limit for connecting.
7. Search the diff for keys, and for names or questions in task names.

No server to try it on? [references/server.md](references/server.md) starts one on this machine.
Calls from before Distill can be brought in: [references/history.md](references/history.md).

## Tell the person

What goes through Distill now and what doesn't; which ids you pass, and what is therefore kept as text or only counted;
where private mode and deletions are covered; what you couldn't try. If the app's users were promised something about their
data, say that this sends their messages through one more server, so that the privacy page can be checked.
