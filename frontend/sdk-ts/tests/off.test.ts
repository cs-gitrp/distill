/** Where there is no Distill, such as on a developer's machine: the same code calls the provider. */

import assert from "node:assert/strict";
import { test } from "node:test";
import { Distill } from "distill-sdk";
import OpenAI from "openai";
import { fakeServer } from "./helpers.js";

const answer = JSON.stringify({ id: "x", object: "chat.completion", created: 1, model: "big", choices: [] });

test("without an address it is off, and nothing of Distill reaches the provider", async (t) => {
  for (const nothing of [undefined, ""]) {
    const provider = await fakeServer({ body: answer, headers: { "content-type": "application/json" } });
    t.after(provider.close);
    const warned: string[] = [];
    const fallback = { baseURL: `${provider.url}/openai/v1/`, apiKey: "sk" };
    const distill = new Distill(nothing, undefined, { fallback, warn: (message) => warned.push(message) });
    assert.deepEqual([distill.off, distill.apiKey, warned.length], [true, "sk", 1]);
    const openai = new OpenAI({ baseURL: distill.baseURL, apiKey: distill.apiKey, fetch: distill.fetch });
    await distill.run("t", { user: "asha", conversation: "c", sources: [] }, async (run) => {
      assert.deepEqual(run.headers, {});
      run.outcome({ success: true });
      await openai.chat.completions.create({ model: "big", messages: [{ role: "user", content: "hi" }] });
    });
    distill.outcome("yesterday", { thumbs: "up" });
    await distill.close();
    assert.equal(await distill.forget({ user: "asha" }), 0);
    assert.match(warned.at(-1)!, /a deletion was not sent/);
    assert.equal(provider.asked.length, 1);
    const [{ path, headers }] = provider.asked as [(typeof provider.asked)[0]];
    assert.deepEqual([path, headers.authorization], ["/openai/v1/chat/completions", "Bearer sk"]);
    assert.deepEqual(Object.keys(headers).filter((name) => name.startsWith("x-distill-")), []);
  }
});

test("what the app writes for Distill itself doesn't reach the provider when it is off", async (t) => {
  const provider = await fakeServer({ body: answer, headers: { "content-type": "application/json" } });
  const other = await fakeServer({ body: answer });
  t.after(() => Promise.all([provider.close(), other.close()]));
  const fallback = { baseURL: `${provider.url}/v1beta/openai`, apiKey: "sk" };
  const distill = new Distill(undefined, undefined, { fallback, warn: () => {} });
  const headers = { "X-Distill-Task": "rewrite", "x-distill-capture": "off", "X-Other": "1" };
  const openai = new OpenAI({ baseURL: distill.baseURL, apiKey: distill.apiKey, fetch: distill.fetch });
  await openai.chat.completions.create({ model: "big", messages: [{ role: "user", content: "hi" }] }, { headers });
  const url = `${distill.baseURL}/chat/completions`;
  await distill.fetch(new Request(url, { method: "POST", headers, body: "{}" }));
  await distill.fetch(url, new Request(url, { method: "POST", headers, body: "{}" }) as RequestInit);
  await distill.fetch(`${other.url}/v1/chat/completions`, { method: "POST", headers }); // perhaps a Distill that is on
  const ours = (asked: { headers: Record<string, unknown> }) => Object.keys(asked.headers).filter((n) => n.startsWith("x-distill-"));
  assert.deepEqual(provider.asked.map((it) => [it.headers["x-other"], ours(it)]), [["1", []], ["1", []], ["1", []]]);
  assert.deepEqual(provider.asked.slice(1).map(({ body }) => body), ["{}", "{}"]);
  assert.deepEqual(ours(other.asked[0]!), ["x-distill-task", "x-distill-capture"]);
  await assert.rejects(distill.fetch("no address", { headers }), TypeError);
});

test("with an address it is on, and it needs the app's key", () => {
  const fallback = { baseURL: "https://api.example.com/v1", apiKey: "sk" };
  const distill = new Distill("https://d.example.com", "dk", { fallback });
  assert.deepEqual([distill.off, distill.apiKey, distill.baseURL], [false, "dk", "https://d.example.com/v1"]);
  assert.throws(() => new Distill("https://d.example.com", undefined, { fallback }), /the app's key/);
  assert.throws(() => new Distill(undefined, "dk"), /its server's address/);
  assert.throws(() => new Distill(undefined, undefined, { fallback: { baseURL: "sk", apiKey: "" } }), TypeError);
  assert.ok(!JSON.stringify(distill).includes("dk"));
});
