/** Distill down is not the app down: over real sockets, with one server for Distill and one for the model's provider. */

import assert from "node:assert/strict";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { Readable } from "node:stream";
import { test, type TestContext } from "node:test";
import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
import { streamText } from "ai";
import { Distill, type Options } from "distill-sdk";
import OpenAI from "openai";
import { type Answer, fakeServer, nobody } from "./helpers.js";

type Fake = Awaited<ReturnType<typeof fakeServer>>;
const WHO = { user: "asha", conversation: "c1", sources: ["d"] };
const chunk = (content: string) => `data: ${JSON.stringify({ id: "1", choices: [{ index: 0, delta: { content } }] })}\n\n`;
const END = `data: ${JSON.stringify({ id: "1", choices: [{ index: 0, delta: {}, finish_reason: "stop" }] })}\n\ndata: [DONE]\n\n`;
const STREAM = `${chunk("fi")}${chunk("ne")}${END}`;
const CAN_NOT = /^distill: Distill can't be reached \((ECONNREFUSED|50\d)\), so calls go straight to the provider and are not recorded$/;
const BACK = "distill: Distill answers again, and calls go through it";

/** An app's Distill, with a fallback to a provider that answers at `/openai/v1`. */
async function make(t: TestContext, to: Fake, options: Options = {}) {
  const provider = await fakeServer({ headers: { "Content-Type": "text/event-stream" }, body: STREAM });
  const warned: string[] = [];
  const fallback = { baseURL: `${provider.url}/openai/v1/`, apiKey: "pk_provider" };
  const distill = new Distill(to.url, "dk_secret", { warn: (m) => warned.push(m), fallback, ...options });
  t.after(() => (to.close(), provider.close()));
  const ask = (more: RequestInit = {}, path = "/chat/completions") =>
    distill.fetch(`${distill.baseURL}${path}`, { method: "POST", headers: { Authorization: "Bearer dk_secret" }, body: "{}", ...more });
  return { provider, distill, warned, ask };
}

/** Moves the clock on, without waiting. */
function clock(t: TestContext) {
  t.mock.timers.enable({ apis: ["Date"], now: Date.now() });
  return (ms: number) => t.mock.timers.setTime(Date.now() + ms);
}

test("when nobody is there, the provider answers, and hears nothing of Distill", async (t) => {
  const { provider, distill, warned, ask } = await make(t, await nobody());
  await distill.run("support", WHO, async (run) => {
    const headers = { Authorization: "Bearer dk_secret", "X-Copy": "dk_secret", Cookie: "a=1", "X-Own": "1", "Content-Type": "application/json", ...run.headers };
    assert.equal(await (await ask({ headers, body: '{"model":"m"}' }, "/chat/completions?x=1")).text(), STREAM);
  });
  assert.equal((await ask()).status, 200); // a call outside any run too
  const { method, path, headers, body } = provider.asked[0]!;
  assert.deepEqual([method, path, body], ["POST", "/openai/v1/chat/completions?x=1", '{"model":"m"}']);
  assert.deepEqual([headers.authorization, headers["x-own"], headers["content-type"]], ["Bearer pk_provider", "1", "application/json"]);
  assert.deepEqual(Object.keys(headers).filter((name) => /distill|cookie|copy/.test(name)), []);
  assert.doesNotMatch(JSON.stringify(provider.asked), /dk_secret|asha/);
  assert.equal(warned.length, 1);
  assert.match(warned[0]!, CAN_NOT);
});

test("an app's own fetch is used for the provider too, and called as a plain function", async (t) => {
  const seen: string[] = [];
  const own = function (this: unknown, input: string | URL | Request, init?: RequestInit) {
    assert.equal(this, undefined);
    seen.push(String(input));
    return fetch(input, init);
  };
  const { provider, distill, ask } = await make(t, await nobody(), { fetch: own });
  assert.equal((await ask()).status, 200);
  assert.deepEqual(seen, [`${distill.baseURL}/chat/completions`, `${provider.url}/openai/v1/chat/completions`]);
});

test("the libraries stream through a run, with Distill there and without it", async (t) => {
  const headers = { "Content-Type": "text/event-stream", "X-Distill-Route": "original" };
  for (const to of [await fakeServer({ headers, body: STREAM }), await nobody(), await fakeServer({ status: 503 })]) {
    const { provider, distill, warned } = await make(t, to);
    const how = { baseURL: distill.baseURL, apiKey: "dk_secret", fetch: distill.fetch };
    const openai = new OpenAI({ ...how, maxRetries: 0 });
    const model = createOpenAICompatible({ ...how, name: "d" })("m");
    const words = distill.run("chat", { ...WHO, private: true }, async function* () {
      const messages = [{ role: "user" as const, content: "hi" }];
      for await (const c of await openai.chat.completions.create({ model: "m", stream: true, messages })) yield c.choices[0]!.delta.content ?? "";
    });
    let said = "";
    for await (const word of words) said += word;
    assert.equal(said, "fine");
    assert.equal(await distill.run("chat", WHO, () => streamText({ model, prompt: "hi" })).text, "fine");
    const there = to.answer.headers === headers;
    assert.deepEqual([to.asked.length, provider.asked.length, warned.length], there ? [2, 0, 0] : [to.asked.length, 2, 1]);
    if (there) assert.deepEqual(to.asked.map(({ headers: h }) => h["x-distill-capture"]), ["off", "content"]);
    assert.doesNotMatch(JSON.stringify(to.asked), /pk_provider/);
    assert.doesNotMatch(JSON.stringify(provider.asked), /dk_secret|asha/);
  }
});

test("only when no answer came: what Distill says itself is the answer", async (t) => {
  const mark = { "X-Distill-Error": "upstream_unreachable" };
  const cases: [answer: Answer, toProvider: boolean][] = [
    [{ status: 502 }, true], [{ status: 503 }, true], [{ status: 504 }, true],
    [{ status: 502, headers: mark }, false], [{ status: 503, headers: { "X-Distill-Route": "original" } }, false], [{ status: 504, headers: mark }, false],
    [{ status: 500 }, false], [{ status: 429 }, false], [{ status: 401 }, false], [{ status: 404 }, false], [{}, false],
  ];
  for (const [answer, toProvider] of cases) {
    const { provider, warned, ask } = await make(t, await fakeServer(answer));
    const { status } = await ask();
    const name = JSON.stringify(answer);
    assert.deepEqual([status, provider.asked.length, warned.length], toProvider ? [200, 1, 1] : [answer.status ?? 200, 0, 0], name);
  }
});

test("for half a minute nobody asks Distill, then one does, and each change is one warning", async (t) => {
  const wait = clock(t);
  const to = await fakeServer({ status: 503 });
  const { provider, warned, ask } = await make(t, to);
  const counts = () => [to.asked.splice(0).length, provider.asked.splice(0).length, warned.length];
  await Promise.all(Array.from({ length: 5 }, () => ask())); // all at once: they are on their way already
  assert.deepEqual(counts(), [5, 5, 1]);
  await Promise.all(Array.from({ length: 5 }, () => ask()));
  wait(29_000);
  await ask();
  assert.deepEqual(counts(), [0, 6, 1]);
  wait(1_000);
  await Promise.all(Array.from({ length: 5 }, () => ask()));
  assert.deepEqual(counts(), [1, 5, 1]); // still away
  wait(29_000);
  await ask();
  assert.deepEqual(counts(), [0, 1, 1]);
  wait(1_000);
  Object.assign(to.answer, { status: 200, takesMs: 50 });
  await Promise.all(Array.from({ length: 5 }, () => ask())); // the others don't wait for the one that tries
  assert.deepEqual(counts(), [1, 4, 2]);
  await Promise.all(Array.from({ length: 5 }, () => ask()));
  assert.deepEqual(counts(), [5, 0, 2]);
  assert.match(warned[0]!, CAN_NOT);
  assert.equal(warned[1], BACK);
});

test("an app that makes a new Distill for each request doesn't find out anew each time", async (t) => {
  const { provider, warned, distill, ask } = await make(t, await nobody());
  await ask();
  const fallback = { baseURL: `${provider.url}/v1`, apiKey: "pk" };
  const second = new Distill(distill.baseURL, "dk_secret", { warn: (m) => warned.push(m), fallback });
  await second.fetch(`${second.baseURL}/models`);
  assert.deepEqual([provider.asked.length, warned.length], [2, 1]);
});

test("Distill comes back at the same address while many calls run", async (t) => {
  const wait = clock(t);
  const gone = await nobody();
  const { provider, warned, ask } = await make(t, gone);
  const all = Array.from({ length: 20 }, () => ask());
  const back = await fakeServer({}, gone.port);
  t.after(back.close);
  for (let n = 0; n < 20; n++) {
    wait(2_000);
    all.push(ask());
  }
  for (const response of await Promise.all(all)) assert.equal(response.status, 200);
  assert.equal(back.asked.length + provider.asked.length, 40);
  await ask(); // and by now it is known
  assert.ok(back.asked.length >= 1);
  assert.ok(warned.length <= 2, warned.join("\n"));
});

test("an app that gave up is not answered by anybody else", async (t) => {
  const { provider, warned, ask, distill } = await make(t, await fakeServer({ takesMs: 300 }));
  await assert.rejects(ask({ signal: AbortSignal.timeout(30) }), { name: "TimeoutError" });
  const mine = new Error("the user left");
  const stop = new AbortController();
  setTimeout(() => stop.abort(mine), 30);
  await assert.rejects(ask({ signal: stop.signal }), mine);
  await assert.rejects(distill.fetch(new Request(`${distill.baseURL}/x`, { signal: AbortSignal.timeout(30) })), { name: "TimeoutError" });
  const openai = new OpenAI({ baseURL: distill.baseURL, apiKey: "dk_secret", fetch: distill.fetch, maxRetries: 0, timeout: 30 });
  await assert.rejects(openai.models.list(), /timed out/);
  // while Distill is down
  const down = await make(t, await nobody());
  await assert.rejects(down.ask({ signal: AbortSignal.abort(mine) }), mine);
  const slow = await make(t, await nobody());
  slow.provider.answer.takesMs = 300;
  await assert.rejects(slow.ask({ signal: AbortSignal.timeout(50) }), { name: "TimeoutError" }); // the provider hears it too
  // and an app whose own fetch has a time limit in it
  const own = (input: string | URL | Request, init?: RequestInit) => fetch(input, { ...init, signal: AbortSignal.timeout(30) });
  const limited = await make(t, await fakeServer({ takesMs: 300 }), { fetch: own });
  await assert.rejects(limited.ask(), { name: "TimeoutError" });
  // Node's own patience with a server that is at work: 5 minutes
  const late = new TypeError("fetch failed", { cause: Object.assign(new Error(), { code: "UND_ERR_HEADERS_TIMEOUT" }) });
  const patient = await make(t, await nobody(), { fetch: () => Promise.reject(late) });
  await assert.rejects(patient.ask(), late);
  for (const made of [{ provider, warned }, down, limited, patient]) assert.deepEqual([made.provider.asked.length, made.warned], [0, []]);
});

test("once an answer began, it is the only one", async (t) => {
  const broken = createServer((_, response) => {
    response.writeHead(200, { "Content-Type": "text/event-stream" }).write(chunk("fi"));
    setTimeout(() => response.destroy(), 20);
  });
  await new Promise<void>((ready) => broken.listen(0, "127.0.0.1", ready));
  const url = `http://127.0.0.1:${(broken.address() as AddressInfo).port}`;
  const { provider, warned, ask } = await make(t, { ...(await nobody()), url });
  const response = await ask();
  await assert.rejects(response.text(), TypeError);
  assert.deepEqual([provider.asked.length, warned], [0, []]);
  broken.closeAllConnections();
  broken.close();
});

test("a body is sent a second time only when it still can be", async (t) => {
  const stream = () => ({ duplex: "half", body: ReadableStream.from([Buffer.from("{}")]) }) as RequestInit;
  const node = () => ({ duplex: "half", body: Readable.from([Buffer.from("{}")]) }) as unknown as RequestInit;
  for (const once of [stream, node]) {
    const { provider, warned, ask } = await make(t, await nobody());
    await assert.rejects(ask(once()), TypeError);
    assert.deepEqual([provider.asked.length, warned.length], [0, 1]);
    assert.equal((await ask(once())).status, 200); // from then on it goes there at once
    assert.equal(provider.asked[0]!.body, "{}");
  }
  const refusing = await make(t, await fakeServer({ status: 503, body: "away" }));
  assert.equal(await (await refusing.ask(stream())).text(), "away"); // not touched
  const form = new FormData();
  form.set("a", "{}");
  for (const body of ["{}", new TextEncoder().encode("{}"), new Blob(["{}"]), new URLSearchParams("a={}"), form]) {
    const { provider, ask } = await make(t, await nobody());
    for (let n = 0; n < 2; n++) assert.equal((await ask({ body })).status, 200);
    for (const { body: got } of provider.asked) assert.match(decodeURIComponent(got), /\{\}/);
  }
  for (const wrapped of [
    (url: string, how: RequestInit) => [new Request(url, how)],
    (url: string, how: RequestInit) => [url, new Request(url, how)],
    (url: string, how: RequestInit) => [new Request(url, { ...how, body: "other" }), how],
  ] as ((url: string, how: RequestInit) => Parameters<typeof fetch>)[]) {
    const { provider, distill } = await make(t, await nobody());
    const how = { method: "POST", body: "{}", headers: { Authorization: "Bearer dk_secret", "Content-Type": "x/y" } };
    for (let n = 0; n < 2; n++) {
      const inside = () => distill.fetch(...wrapped(`${distill.baseURL}/chat/completions`, how));
      assert.equal((await (n ? inside() : distill.run("t", inside))).status, 200);
    }
    for (const { method, body, headers } of provider.asked) {
      assert.deepEqual([method, body, headers.authorization, headers["content-type"]], ["POST", "{}", "Bearer pk_provider", "x/y"]);
    }
    assert.equal(provider.asked.length, 2);
  }
});

test("a body that can be sent only once is not the one that tries Distill again", async (t) => {
  const wait = clock(t);
  const { provider, ask } = await make(t, await nobody());
  await ask();
  wait(60_000);
  const body = ReadableStream.from([Buffer.from("{}")]);
  assert.equal((await ask({ duplex: "half", body } as RequestInit)).status, 200);
  assert.equal(provider.asked.length, 2);
});

test("orders to Distill itself and calls to others never go to the provider", async (t) => {
  const { provider, warned, distill, ask } = await make(t, await nobody());
  await ask();
  const asked = provider.asked.splice(0).length;
  for (const path of ["/runs", "/runs/a", "/forget", "/ingest/jsonl", "/health", "/board"]) await assert.rejects(ask({}, path), TypeError);
  await assert.rejects(distill.fetch(`${distill.baseURL.replace("/v1", "/v2")}/x`), TypeError);
  distill.outcome("a", { success: true });
  await distill.close(50);
  assert.deepEqual([asked, provider.asked.length], [1, 0]);
  assert.deepEqual(warned.slice(1), ["distill: 1 outcomes were not sent in time"]);
});

test("the app's own mistake says nothing about Distill, nor does a redirect", async (t) => {
  const { provider, warned, ask, distill } = await make(t, await fakeServer({ status: 307, headers: { Location: "ftp://x.org" } }));
  await assert.rejects(ask({ method: "GET" }), TypeError); // which can't have a body
  await assert.rejects(distill.fetch("/v1/chat/completions"), TypeError);
  warned.length = 0;
  await assert.rejects(distill.run("t", () => ask()), TypeError);
  assert.deepEqual([provider.asked.length, warned], [0, []]);
});

test("without the option a call fails when Distill can't be reached, as without this package", async () => {
  const gone = await nobody();
  const distill = new Distill(gone.url, "dk");
  const seen = await Promise.all([fetch, distill.fetch].map((f) => f(`${gone.url}/v1/x`).catch((e: Error) => [e.name, e.message, (e.cause as { code: string }).code])));
  assert.deepEqual(seen[1], seen[0]);
});

test("a fallback needs another address and a key, and says so without repeating them", () => {
  const good = "https://api.example.org/v1";
  for (const [baseURL, apiKey, root] of [
    [good, undefined], [good, ""], [good, "schlüssel\n漢"], [undefined, "pk_1"], ["pk_1", good], ["file:///x", "pk_1"],
    ["https://x.org/v1", "pk_1"], ["https://x.org", "pk_1"], ["https://x.org/a/v1", "pk_1", "https://x.org/a"],
    // Distill itself under its other scheme
    ["http://x.org/v1", "pk_1"], ["https://X.org/v1", "pk_1", "http://x.org"], ["http://x.org:443/v1", "pk_1"], ["https://x.org:80", "pk_1", "http://x.org"],
    ["https://x.org:8080/v1", "pk_1", "http://x.org:8080"], ["http://x.org/a/v1", "pk_1", "https://x.org/a"], ["http://me:pw@x.org/v1", "pk_1"],
  ]) {
    assert.throws(
      () => new Distill(root ?? "https://x.org", "dk", { fallback: { baseURL, apiKey } as never }),
      (e: Error) => e instanceof TypeError && e.message.startsWith("The fallback needs") && !/pk_1|漢/.test(e.message),
      `${baseURL}`,
    );
  }
  // two behind one address, and two on one machine
  new Distill("https://x.org/a", "dk", { fallback: { baseURL: "https://x.org/ab/v1", apiKey: "pk" } });
  new Distill("http://localhost:8000", "dk", { fallback: { baseURL: "http://localhost:11434/v1", apiKey: "pk" } });
});
