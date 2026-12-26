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
  apiKey: process.env.DISTILL_API_KEY!,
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
again. Without one of them Distill keeps counts only. With `private: true` it keeps nothing.

## How it went

`run.outcome` takes any of `success`, `score` (0 to 1), `thumbs` (`"up"` or `"down"`) and `event` (a short code such as
`"ticket_reopened"`). The last word on each counts. When you hear it later, the run's id is enough:

```ts
// thumbs.ts
import { distill } from "./distill.js";

export function thumbsUp(run: string) {
  distill.outcome(run, { thumbs: "up" });
}
```

It is sent in the background and never throws. What goes wrong is a `console.warn`, or goes to your own `warn` option.
Call `await distill.close()` before `process.exit()`.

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

A queue, or a client without a `fetch` option, doesn't know which run it works for. Give the call the run's headers:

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
