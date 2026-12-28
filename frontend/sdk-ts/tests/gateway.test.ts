/** Against the real gateway and its store, with the clients people use. The model behind it is made up. */

import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { createOpenAI } from "@ai-sdk/openai";
import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
import { generateText, isStepCount, streamText, tool } from "ai";
import { Distill } from "distill-sdk";
import OpenAI from "openai";
import { z } from "zod";
import { fakeServer, realGateway } from "./helpers.js";

let gateway: Awaited<ReturnType<typeof realGateway>>;
let distill: Distill;
const warned: string[] = [];
before(async () => {
  gateway = await realGateway();
  distill = new Distill(gateway.url, gateway.key, { warn: (m) => warned.push(m) });
});
after(async () => {
  await gateway?.close();
  assert.deepEqual(warned, []);
});

const WHO = { user: "asha@x.org", conversation: 7, sources: ["a,b.pdf", "Räume"] };
const messages = [{ role: "user" as const, content: "How much is the deposit?" }];

test("the record has the right run, user, conversation, sources and outcome", async () => {
  const openai = new OpenAI({ baseURL: distill.baseURL, apiKey: gateway.key, fetch: distill.fetch });
  const id = await distill.run("support", WHO, async (run) => {
    const answer = await openai.chat.completions.create({ model: "big", messages });
    assert.equal(answer.choices[0]!.message.content, "You said: How much is the deposit?");
    const words = [];
    for await (const chunk of await openai.chat.completions.create({ model: "big", messages, stream: true })) {
      words.push(chunk.choices[0]?.delta.content ?? "");
    }
    assert.equal(words.join(""), "You said: How much is the deposit? ");
    run.outcome({ success: true, score: 0.5, thumbs: "up", event: "ticket_solved" });
    return run.id;
  });
  distill.outcome(id, { score: 1 }); // the last word counts
  await distill.flush();
  const { calls, outcome } = await gateway.stored(id, 2, 4);
  const [user, conversation, ...sources] = await gateway.codes([
    ["user", "asha@x.org"], ["conversation", "7"], ["source", "a,b.pdf"], ["source", "Räume"],
  ]);
  const same = { task: "support", user, conversation, sources: sources.sort(), status: 200, completed: true, endpoint: "chat/completions", texts: 2 };
  assert.deepEqual(calls, [{ ...same, streamed: false }, { ...same, streamed: true }]);
  assert.deepEqual(outcome, { success: true, score: 1, thumbs: "up", event: "ticket_solved" });
  // and a person with the reading key finds it
  const read = await fetch(`${distill.baseURL}/runs/${id}`, { headers: { Authorization: `Bearer ${gateway.reader}` } });
  const { put_together, calls: steps } = (await read.json()) as { put_together: string; calls: { request: unknown }[] };
  assert.equal(put_together, "told by the app");
  assert.deepEqual((steps[0]!.request as { messages: unknown }).messages, messages);
  // the provider hears nothing of whose conversation it was
  const names = (await gateway.asked()).flatMap(({ headers }) => Object.keys(headers));
  assert.deepEqual(names.filter((name) => name.startsWith("x-distill")), []);
});

test("without the user, or in a private run, less is kept or nothing", async () => {
  const call = () =>
    distill.fetch(`${distill.baseURL}/chat/completions`, {
      method: "POST",
      headers: { Authorization: `Bearer ${gateway.key}` },
      body: JSON.stringify({ model: "big", messages }),
    });
  const secret = await distill.run("t", { ...WHO, private: true }, async (run) => {
    assert.equal((await call()).status, 200);
    run.outcome({ success: true });
    return run.id;
  });
  distill.outcome(secret, { success: true });
  const nameless = await distill.run("t", { conversation: 7, sources: [] }, async (run) => ((await call()).status, run.id));
  await distill.flush();
  assert.equal((await gateway.stored(nameless)).calls[0]!.texts, 0);
  assert.deepEqual(await gateway.stored(secret, 0), { calls: [], outcome: {} }); // the one after it is there already
});

test("many runs at once, streamed and not, through the official client", async () => {
  const openai = new OpenAI({ baseURL: distill.baseURL, apiKey: gateway.key, fetch: distill.fetch });
  const ids = await Promise.all(
    Array.from({ length: 24 }, (_, n) =>
      distill.run(`many-${n}`, { user: n, conversation: n, sources: [] }, async (run) => {
        await openai.chat.completions.create({ model: "big", messages });
        for await (const _ of await openai.chat.completions.create({ model: "big", messages, stream: true }));
        run.outcome({ score: n / 24 });
        return run.id;
      }),
    ),
  );
  await distill.flush();
  const codes = await gateway.codes(ids.map((_, n) => ["user", `${n}`]));
  for (const [n, id] of ids.entries()) {
    const { calls, outcome } = await gateway.stored(id, 2, 1);
    assert.deepEqual(calls.map(({ task, user }) => [task, user]), [[`many-${n}`, codes[n]], [`many-${n}`, codes[n]]]);
    assert.deepEqual(outcome, { score: n / 24 });
  }
});

test("a streamed answer comes byte for byte, and as it is made", async () => {
  const said = { method: "POST", body: JSON.stringify({ model: "big", messages, stream: true }) };
  const direct = await (await fetch(`${gateway.model}/v1/chat/completions`, said)).text();
  await distill.run("t", async () => {
    const response = await distill.fetch(`${distill.baseURL}/chat/completions`, {
      ...said, headers: { Authorization: `Bearer ${gateway.key}` },
    });
    const parts: string[] = [];
    for await (const part of response.body!.pipeThrough(new TextDecoderStream())) parts.push(part);
    assert.equal(parts.join(""), direct);
    assert.ok(parts.length > 5, `${parts.length} parts`);
  });
});

test("when Distill is away, slow or broken, the app sees what it would see without this package", async () => {
  const gone = await fakeServer();
  gone.close();
  for (const [name, server] of [["away", gone], ["slow", await fakeServer({ takesMs: 400 })], ["broken", await fakeServer({ status: 500 })]] as const) {
    const mine = new Distill(server.url, "dk");
    const ask = async (fetch: typeof globalThis.fetch) => {
      const openai = new OpenAI({ baseURL: mine.baseURL, apiKey: "dk", fetch, maxRetries: 1, timeout: 200 });
      const e = await openai.chat.completions.create({ model: "big", messages }).then(() => assert.fail(), (e: Error) => e);
      return [e.constructor.name, e.message, (e.cause as Error | undefined)?.message, server.asked.splice(0).length];
    };
    const without = await ask(fetch);
    const within = await mine.run("t", () => ask(mine.fetch));
    assert.deepEqual(within, without, name);
    if (name !== "away") server.close();
  }
});

test("an app that stops reading a stream is recorded as that", async () => {
  const openai = new OpenAI({ baseURL: distill.baseURL, apiKey: gateway.key, fetch: distill.fetch });
  const long = [{ role: "user" as const, content: "word ".repeat(200) }];
  const id = await distill.run("t", WHO, async (run) => {
    for await (const _ of await openai.chat.completions.create({ model: "big", messages: long, stream: true })) break;
    return run.id;
  });
  assert.equal((await gateway.stored(id)).calls[0]!.completed, false);
});

test("what the server refuses is a warning in its own words", async () => {
  const wrong = new Distill(gateway.url, "dk_wrong", { warn: (m) => warned.push(m) });
  wrong.outcome("a-run", { score: 1 });
  await wrong.flush();
  assert.match(warned.pop()!, /^distill: an outcome was not taken \(401\): .*Unknown Distill key/);
});

test("what an outcome may say is decided here as the server does it", async () => {
  const events = ["ticket_reopened", "_", "A1", "a".repeat(40), "a".repeat(41), "", "1a", "a-b", "a b", "a.b", "é", "ſ", "K", "a\n", "class", "नमस्ते", "a\u200d", 7, ["a"]];
  const cases: Record<string, unknown[]> = { event: events, score: [0, 1, 0.5, -0.1, 1.1, "1", true], success: [true, false, 0, "yes"], thumbs: ["up", "down", "UP", ""] };
  for (const [kind, values] of Object.entries(cases)) {
    for (const value of values) {
      const run = `says-${JSON.stringify([kind, value])}`;
      const body = JSON.stringify({ [kind]: value });
      const headers = { Authorization: `Bearer ${gateway.key}` };
      const { status } = await fetch(`${distill.baseURL}/runs/${encodeURIComponent(run)}/outcome`, { method: "POST", headers, body });
      distill.outcome(`here-${run}`, { [kind]: value });
      assert.equal(warned.splice(0).length, status === 200 ? 0 : 1, run);
    }
  }
  await distill.flush();
});

test("every answer of the gateway has its mark, and then nobody else is asked", async () => {
  const provider = await fakeServer();
  const ask = async (key: string, path = "chat/completions", mine = distill) => {
    const response = await mine.fetch(`${mine.baseURL}/${path}`, { method: "POST", headers: { Authorization: `Bearer ${key}` }, body: JSON.stringify({ model: "big", messages }) });
    return [response.status, response.headers.get("x-distill-route"), response.headers.get("x-distill-error")];
  };
  const safe = new Distill(gateway.url, gateway.key, { warn: (m) => warned.push(m), fallback: { baseURL: provider.url, apiKey: "pk" } });
  assert.deepEqual(await ask(gateway.key), [200, "original", null]);
  assert.deepEqual(await ask(gateway.key, "embeddings"), [404, "original", null]); // which the made-up provider hasn't got
  assert.deepEqual(await ask("dk_wrong"), [401, null, "invalid_api_key"]);
  assert.deepEqual(await ask("dk_dead", "chat/completions", safe), [502, null, "upstream_unreachable"]); // Distill is there, its provider isn't
  assert.equal(provider.asked.length, 0);
  provider.close();
});

test("a private run that streams its answer leaves nothing behind", async () => {
  const openai = new OpenAI({ baseURL: distill.baseURL, apiKey: gateway.key, fetch: distill.fetch });
  const model = createOpenAICompatible({ baseURL: distill.baseURL, apiKey: gateway.key, fetch: distill.fetch, name: "d" })("big");
  const words = (what: string) =>
    async function* () {
      for await (const chunk of await openai.chat.completions.create({ model: "big", stream: true, messages: [{ role: "user", content: what }] })) {
        yield chunk.choices[0]?.delta.content ?? "";
      }
      const { textStream } = streamText({ model, prompt: "and more" });
      yield* textStream;
    };
  const [asked, nameless] = [(await gateway.asked()).length, await gateway.nameless()];
  const ids: string[] = [];
  for (const secret of [true, false]) {
    const who = { ...WHO, private: secret };
    for await (const _ of distill.run("chat", who, (run) => (ids.push(run.id), words("secret")())));
    const answer = distill.run("chat", who, (run) => (ids.push(run.id), new Response(ReadableStream.from(words("secret")()).pipeThrough(new TextEncoderStream()))));
    assert.equal(await answer.text(), "You said: secret You said: and more ");
  }
  assert.equal((await gateway.asked()).length, asked + 8);
  for (const id of ids.slice(2)) assert.deepEqual((await gateway.stored(id, 2)).calls.map(({ texts }) => texts), [2, 2]);
  for (const id of ids.slice(0, 2)) assert.deepEqual(await gateway.stored(id, 0), { calls: [], outcome: {} });
  assert.equal(await gateway.nameless(), nameless); // nor under no name at all
});

const tools = {
  look_up: tool({ description: "Reads a page", inputSchema: z.object({ page: z.number() }), execute: async () => "nothing there" }),
};

test("the AI SDK, with both of its ways to an OpenAI server, tools included", async () => {
  const key = { baseURL: distill.baseURL, apiKey: gateway.key, fetch: distill.fetch };
  const openai = createOpenAI(key);
  const compatible = createOpenAICompatible({ ...key, name: "distill" });
  for (const model of [openai.chat("big"), compatible("big")]) {
    const id = await distill.run("agent", WHO, async (run) => {
      const { text } = await generateText({ model, tools, prompt: "Go", stopWhen: isStepCount(3) });
      assert.equal(text, "You said: nothing there");
      return run.id;
    });
    assert.deepEqual((await gateway.stored(id, 2)).calls.map(({ task, texts }) => [task, texts]), [["agent", 2], ["agent", 2]]);
  }
  const id = await distill.run("answers", async (run) => {
    assert.equal((await generateText({ model: openai("big"), prompt: "Go" })).text, "Hello."); // over /v1/responses
    return run.id;
  });
  assert.equal((await gateway.stored(id)).calls[0]!.endpoint, "responses");
});

test("a stream of the AI SDK that is read outside its run, as a web handler does", async () => {
  const model = createOpenAICompatible({ baseURL: distill.baseURL, apiKey: gateway.key, fetch: distill.fetch, name: "d" })("big");
  const [id, answer] = distill.run("web", WHO, (run) => [run.id, streamText({ model, tools, prompt: "Go", stopWhen: isStepCount(3) })]);
  assert.match(await new Response(answer.textStream.pipeThrough(new TextEncoderStream())).text(), /You said: nothing there/);
  assert.equal((await gateway.stored(id, 2)).calls.length, 2); // the step after the tool too
});

test("where a run can't follow, its headers do", async () => {
  const openai = new OpenAI({ baseURL: distill.baseURL, apiKey: gateway.key });
  const compatible = createOpenAICompatible({ baseURL: distill.baseURL, apiKey: gateway.key, name: "d" });
  const run = distill.run("by hand", WHO, (run) => run);
  await openai.chat.completions.create({ model: "big", messages }, { headers: run.headers });
  await new OpenAI({ baseURL: distill.baseURL, apiKey: gateway.key, defaultHeaders: run.headers }).models.list().catch(() => {});
  await generateText({ model: compatible("big"), prompt: "Go", headers: run.headers });
  await fetch(`${distill.baseURL}/chat/completions`, {
    method: "POST",
    headers: { Authorization: `Bearer ${gateway.key}`, ...run.headers },
    body: JSON.stringify({ model: "big", messages }),
  });
  const { calls } = await gateway.stored(run.id, 4);
  assert.deepEqual(calls.map(({ task, texts }) => [task, texts > 0]), [["by hand", true], ["by hand", false], ["by hand", true], ["by hand", true]]);
});

test("an id with any characters is the one the Python SDK sends, and a deletion finds it", async () => {
  const odd = [
    "राम कुमार", "a b", " spaces around\u00a0", "100%", "100%25", "report%20final.pdf", "a+b&c=d", "👩‍👩‍👧", "half \ud83d", "\udc00\ud83d",
    "e\u0301", "é", "(it's!*)", "a,b", "~-._", "\ufeffmark", "\x1cseparators\x1f\x85", "\r\nX-Evil: 1", "\0", "x".repeat(3000), "", "\u2003", "%F0%9F%98%80",
  ];
  const cases = odd.map((id) => ({ task: id.slice(0, 90), user: id, conversation: id, sources: [id, "d"] }));
  const strange = [0x20, 0x25, 0x85, 0xa0, 0x1c, 0x2028, 0x3000, 0xfeff, 0x930, 0xd83d, 0xde00, 0x1f600, 0x7f, 0x2c, 0x21];
  const any = () =>
    Array.from({ length: Math.random() * 8 }, () =>
      String.fromCodePoint(Math.random() < 0.7 ? strange[Math.floor(Math.random() * strange.length)]! : Math.floor(Math.random() * 0x110000)),
    ).join("");
  for (let n = 0; n < 2_000; n++) cases.push({ task: any(), user: any(), conversation: any(), sources: [any(), any()] });
  const python = await gateway.asPython([...cases, { task: "t", sources: [] }, { task: "t", sources: ["a", "b"], user: 7, private: true }]);
  const mine = (task: string, who: object) =>
    distill.run(task, who, (run) => {
      const { "X-Distill-Run": _, ...headers } = run.headers;
      return headers;
    });
  warned.length = 0;
  assert.deepEqual(mine("t", { sources: [] }), python.at(-2));
  assert.deepEqual(mine("t", { sources: ["a", "b"], user: 7, private: true }), python.at(-1));
  for (const [n, { task, ...who }] of cases.entries()) {
    const said = mine(task, who);
    if (said["X-Distill-Capture"] !== python[n]!["X-Distill-Capture"]) {
      // the one difference: we offer no text when one of several documents has no id
      assert.ok(who.sources.length > said["X-Distill-Sources"]!.split(",").length, JSON.stringify(who));
      delete python[n]!["X-Distill-Capture"];
    }
    assert.deepEqual(said, python[n], JSON.stringify({ task, ...who }));
  }
  assert.match(warned.splice(0).join(), /^distill: the ids of a run are too long to send[^,]*, so the server keeps no text of it$/);

  const auth = { Authorization: `Bearer ${gateway.key}` };
  for (const id of odd.slice(0, 12)) {
    const run = await distill.run("odd", { user: id, conversation: "c", sources: [] }, async (run) => {
      await distill.fetch(`${distill.baseURL}/chat/completions`, { method: "POST", headers: auth, body: JSON.stringify({ model: "big", messages }) });
      return run.id;
    });
    assert.equal((await gateway.stored(run)).calls[0]!.texts, 2);
    const body = JSON.stringify({ kind: "user", id: id.replace(/\p{Surrogate}/gu, "?") });
    const gone = await fetch(`${distill.baseURL}/forget`, { method: "POST", headers: auth, body });
    assert.ok(((await gone.json()) as { removed: number }).removed >= 1, id);
    assert.equal((await gateway.stored(run, 0)).calls.length, 0);
  }
});
