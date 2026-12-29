# Distill for TypeScript

Groups your app's model calls into runs, and tells Distill how each run went. For servers: Node 20 and later, Bun, Deno,
Cloudflare Workers and Vercel. No dependencies.

It is not on npm. Until it is, pack it and install the file:

```sh
cd distill/frontend/sdk-ts && npm ci && npm pack
cd your-app && npm install ../distill/frontend/sdk-ts/distill-sdk-0.0.0.tgz
```

## Start

Point your client at Distill and give it Distill's `fetch`. The key is the one Distill gave your app: your provider's own
key stays on the Distill server.

```ts
// distill.ts
import { Distill } from "distill-sdk";
import OpenAI from "openai";

export const distill = new Distill(process.env.DISTILL_URL!, process.env.DISTILL_API_KEY!);

export const openai = new OpenAI({
  baseURL: distill.baseURL,
  apiKey: distill.apiKey,
  fetch: distill.fetch,
});
```

Put the work for one request in a run. Every model call inside belongs to it, however deep and after any `await`, and
runs at the same time don't mix.

```ts
// answer.ts
import { distill, openai } from "./distill.js";

export async function answer(user: string, chat: string, question: string) {
  return distill.run("support", { user, conversation: chat, sources: ["prices.pdf"] }, async (run) => {
    const reply = await openai.chat.completions.create({
      model: "llama-3.3-70b-versatile",
      messages: [{ role: "user", content: question }],
    });
    const text = reply.choices[0]?.message.content ?? "";
    run.outcome({ success: text !== "" });
    return { text, run: run.id };
  });
}
```

`user`, `conversation` and `sources` (the ids of the documents that were used, `[]` for none) let a deletion find the text
again. Without one of them Distill keeps counts only, unless your app is set up there to keep more. With `private: true` it keeps
nothing. An id is a text or a whole number (`String(id)` makes one of an object). With anything else, such as a forgotten
`await`, there is a warning and no text is kept.

## Documents that are found on the way

Leave `sources` out, and say them as soon as you have them, **before the call that reads them**:

```ts
// search.ts
import { distill, openai } from "./distill.js";

async function ask(content: string) {
  const reply = await openai.chat.completions.create({ model: "llama-3.3-70b-versatile", messages: [{ role: "user", content }] });
  return reply.choices[0]?.message.content ?? "";
}

export async function answerFrom(documents: Map<string, string>, user: string, chat: string, question: string) {
  return distill.run("search", { user, conversation: chat }, async (run) => {
    const word = await ask(`The one word to search for: ${question}`);
    const found = [...documents].filter(([, text]) => text.includes(word));
    run.addSources(found.map(([name]) => name));
    return ask([question, ...found.map(([, text]) => text)].join("\n\n"));
  });
}
```

- The calls before it went out without sources, so Distill keeps counts of those. When you know that they hold nothing of a
  document, not even in earlier answers that are sent along, begin with `sources: []`, and their text is kept too.
- Say it as often as you like: the documents add up. An empty list means that none was used until now.
- A run inside a run names its own.

## When Distill can't be reached

Your calls go through Distill's server, so when it is down **they fail**. Unless you say where they should go meanwhile: to
your model provider, with your own key there.

```ts
// safe.ts
import { Distill } from "distill-sdk";

export const distill = new Distill(process.env.DISTILL_URL!, process.env.DISTILL_API_KEY!, {
  // such as https://api.groq.com/openai/v1
  fallback: { baseURL: process.env.PROVIDER_URL!, apiKey: process.env.PROVIDER_API_KEY! },
});
```

- It is for calls through `distill.fetch` that got no answer at all. After one of those, calls go straight to the provider
  for 30 seconds, and then one tries Distill again. You get one warning when that begins and one when it is over.
- The provider gets its own key and nothing of Distill's. What it answers meanwhile is not recorded.
- **Without an address it is off:** where `DISTILL_URL` isn't set, such as on your own machine or in a test, the same code
  calls the provider, `run.headers` are empty and nothing is recorded. It says so once.
- A call that your app gave up is not repeated, nor one whose body is a stream. Node takes 10 seconds to notice a server
  that says nothing at all: a call that may not take that long fails.

## How it went

`run.outcome` takes any of `success` (true or false), `score` (0 to 1), `thumbs` (`"up"` or `"down"`) and `event`, a short
code such as `"ticket_reopened"`: up to 40 letters without accents, digits and `_`, and no digit first. What doesn't fit is
left out with a warning. The last word on each counts. When you hear it later, the run's id is enough:

```ts
// thumbs.ts
import { distill } from "./distill.js";

export function thumbsUp(run: string) {
  distill.outcome(run, { thumbs: "up" });
}
```

It is sent in the background and never throws. What doesn't get through is tried twice more, up to 10,000 can wait, and
what is lost is a `console.warn`, or goes to your own `warn` option. A program that is done waits a few seconds for them at
the most. Call `await distill.close()` before `process.exit()`.

## When somebody is deleted

Where your app deletes a user, a chat or a document, let Distill delete what it keeps of it, by the same id that the runs gave:

```ts
// account.ts
import { distill } from "./distill.js";

export async function deleteAccount(user: string) {
  // ... your own records first
  return distill.forget({ user }); // or { conversation }, { source } or { run }: how many records are gone
}
```

It is the one thing here that throws: with `NotForgotten` nobody said that it happened, so keep the id and ask again later. It
tries three times, and only once when a call has just found Distill away. After 30 seconds (its second argument) it gives up.

## Streaming

A run also follows what its work gives back: a generator, a `ReadableStream`, or a `Response` made of one. The calls made
while somebody reads it belong to the run.

```ts
// stream.ts
import { distill, openai } from "./distill.js";

export function stream(user: string, chat: string, question: string) {
  const words = distill.run("stream", { user, conversation: chat, sources: [] }, async function* () {
    const reply = await openai.chat.completions.create({
      model: "llama-3.3-70b-versatile",
      messages: [{ role: "user", content: question }],
      stream: true,
    });
    for await (const chunk of reply) yield chunk.choices[0]?.delta.content ?? "";
  });
  return new Response(ReadableStream.from(words).pipeThrough(new TextEncoderStream()));
}
```

## The AI SDK

```ts
// chat.ts
import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
import { streamText } from "ai";
import { distill } from "./distill.js";

const provider = createOpenAICompatible({
  name: "distill",
  baseURL: distill.baseURL,
  apiKey: process.env.DISTILL_API_KEY!,
  fetch: distill.fetch,
});

export function chat(user: string, conversation: string, prompt: string) {
  return distill.run("chat", { user, conversation, sources: [] }, (run) =>
    streamText({
      model: provider("llama-3.3-70b-versatile"),
      prompt,
      onFinish: ({ finishReason }) => run.outcome({ success: finishReason === "stop" }),
    }),
  );
}
```

## Where a run can't follow

- **A stream of Node** (`Readable.from`), a stream of `type: "bytes"`, a class made from `Response` or `ReadableStream`, such
  as `NextResponse`, a `Response` made of a generator without `ReadableStream.from`, or a generator inside another object.
  Give back the generator itself, as above, and make the rest of it outside.
- **A queue, an event, or a client without a `fetch` option.** Give the call the run's headers, as below. They are what the
  run knows at that moment, so take them again after `addSources`.

**A private run doesn't reach there either:** a call without its headers is recorded like any other. The first model call through
`distill.fetch` that belongs to no run is a warning.

```ts
// by-hand.ts
import { distill } from "./distill.js";

export async function models() {
  return distill.run("look around", async (run) => {
    const response = await fetch(`${distill.baseURL}/models`, {
      headers: { Authorization: `Bearer ${process.env.DISTILL_API_KEY}`, ...run.headers },
    });
    return response.status;
  });
}
```

Plain `fetch` takes these headers along when it is redirected to another address; `distill.fetch` doesn't.

## Serverless

The platform may stop your function as soon as it has answered. Tell it what is still being sent:

```ts
// worker.ts
import { Distill } from "distill-sdk";

type Env = { DISTILL_URL: string; DISTILL_API_KEY: string };

export default {
  async fetch(request: Request, env: Env, ctx: { waitUntil(work: Promise<unknown>): void }) {
    const distill = new Distill(env.DISTILL_URL, env.DISTILL_API_KEY, { waitUntil: (sent) => ctx.waitUntil(sent) });
    return distill.run("proxy", async (run) => {
      const response = await distill.fetch(`${distill.baseURL}/chat/completions`, {
        method: "POST",
        headers: { Authorization: `Bearer ${env.DISTILL_API_KEY}` },
        body: await request.text(),
      });
      run.outcome({ success: response.ok });
      return response;
    });
  },
};
```

- **Cloudflare Workers** need the flag `nodejs_als` or `nodejs_compat`.
- **Vercel**: `waitUntil` from `@vercel/functions`. **Next.js**: `after` from `next/server`.
- **AWS Lambda** and others: `await distill.flush()` before you return.

## Not in a browser

The key is a secret, so in a web page or a phone app `new Distill` throws. Send the run's id to the page, and let the page
send the thumbs-up to your server.

## Working on it

`npm ci`, then `npm test`. The tests start the real gateway, so run `uv sync --all-packages` in `backend/` once.
