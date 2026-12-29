# TypeScript and JavaScript, on a server

Node 20 or later, Bun, Deno, Cloudflare Workers, Vercel. Never in a web page or a phone app: the key is a secret, and the
package refuses. It isn't on npm yet, so pack it once and install the file:

```sh
git clone --depth 1 https://github.com/cs-gitrp/distill /tmp/distill
(cd /tmp/distill/frontend/sdk-ts && npm ci && npm pack)
mkdir -p vendor && cp /tmp/distill/frontend/sdk-ts/distill-sdk-*.tgz vendor/
npm install ./vendor/distill-sdk-0.0.0.tgz        # the file belongs into the repo, or others can't install it
```

## One Distill, one client

```ts
import { Distill } from "distill-sdk";
import OpenAI from "openai";

export const distill = new Distill(process.env.DISTILL_URL, process.env.DISTILL_API_KEY, {
  fallback: {
    baseURL: process.env.OPENAI_BASE_URL ?? "https://api.openai.com/v1",
    apiKey: process.env.OPENAI_API_KEY!,
  },
});
export const openai = new OpenAI({ baseURL: distill.baseURL, apiKey: distill.apiKey, fetch: distill.fetch });
```

- Without `DISTILL_URL` it is off: the calls go to the fallback, and nothing is recorded.
- The AI SDK: `createOpenAICompatible({ name: "distill", baseURL: distill.baseURL, apiKey: distill.apiKey, fetch: distill.fetch })`.
- Bare `fetch`: use `distill.fetch` with `${distill.baseURL}/chat/completions` and `Bearer ${distill.apiKey}`. It is an
  ordinary `fetch`, and it leaves calls to other addresses alone.
- An app with a `fetch` of its own (a proxy, for instance) passes it as `fetch` in the options.
- Both kinds of module work: `import`, and `require("distill-sdk")`.

## A run

```ts
const text = await distill.run(
  "support",
  { user: user.id, conversation: chat.id, sources: documents.map((d) => d.id) },
  async (run) => {
    const question = await rewrite(message); // every call in here belongs to the run, however deep and after any await
    const answer = await write(question);
    run.outcome({ success: answer.complete });
    return answer.text;
  },
);
```

- **The sources are only known during the run?** Leave `sources` out, and call `run.addSources(found.map((d) => d.id))` as soon
  as they are found, **before the call that reads them**. Several calls to it add up; an empty list means that none was
  used until now. Of the calls before it Distill keeps counts, not text. Only when these hold nothing of a document for
  sure, not even in earlier answers that are sent along, begin with `sources: []`, and they are kept too.
- **A step with a name of its own**, in the same run:
  `openai.chat.completions.create({...}, { headers: { "X-Distill-Task": "rewrite" } })`. What a call says of itself stands,
  and the run adds the rest. The provider never sees it, also when Distill is off or down.
- **`private: chat.incognito`** keeps nothing of it, not even counts.
- Ids are texts or whole numbers. Of an object, such as MongoDB's, `String(id)`.

## A streamed answer

The run follows what its work *gives back*: a generator, an async generator, a web `ReadableStream`, or a `Response` made of
one. Calls that are made while somebody reads it belong to the run.

```ts
const words = distill.run("chat", { user, conversation, sources: [], private: incognito }, async function* () {
  const reply = await openai.chat.completions.create({ model, messages, stream: true });
  for await (const chunk of reply) yield chunk.choices[0]?.delta.content ?? "";
});
for await (const word of words) response.write(`data: ${JSON.stringify(word)}\n\n`);
```

Or stay inside: an `async` work that writes to the response itself and ends when the answer has ended is one run as it is.

**It doesn't follow** a Node stream (`Readable`), a queue, an event handler that fires later, or a stream inside another
object. Such calls need `{ headers: run.headers }`, read again after `run.addSources`. A private run doesn't reach them either:
they are recorded.

## How it went, later

Keep `run.id` with the answer, and say it when it is known: `distill.outcome(runId, { thumbs: "up" })`. It never throws and never
waits. What it takes: `success` (true or false), `score` (0 to 1), `thumbs` (`"up"`, `"down"`), `event` (a short code: English
letters, digits, `_`). No free text.

- A program that ends by itself is waited for a little. Before `process.exit()`: `await distill.close()`.
- Serverless: pass `waitUntil` in the options (`ctx.waitUntil` of Cloudflare, `waitUntil` of `@vercel/functions`, `after` of
  `next/server`), or `await distill.flush()` before the function returns.

## Deletions

```ts
import { NotForgotten } from "distill-sdk";

await distill.forget({ user: user.id }); // or { conversation } or { source }: one at a time
```

**Await it.** It tries three times, for 30 seconds at most. When nobody said that it happened it throws `NotForgotten`: let the
app report or repeat it.

## What it says

Trouble is a `console.warn`, or goes to the `warn` option, and never into the app. `a call belongs to no run` means that a model
call was made outside every run. It is said once, for the first of them. Find them all: a private chat would be recorded there.
