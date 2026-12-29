/** A deletion is the one thing that is never lost in silence. */

import assert from "node:assert/strict";
import { test } from "node:test";
import { Distill, NotForgotten } from "distill-sdk";
import { fakeServer, hurry, nobody } from "./helpers.js";

const done = { body: '{"removed": 3}' };

test("it says how many records are gone, and spells the id as the run did", async (t) => {
  const server = await fakeServer(done);
  t.after(server.close);
  const distill = new Distill(server.url, "dk_secret");
  assert.equal(await distill.forget({ user: 7 }), 3);
  assert.equal(await distill.forget({ conversation: " chat 1 " }), 3);
  assert.equal(await distill.forget({ source: "ré/1", user: undefined }), 3);
  assert.equal(await distill.forget({ run: "a b/%20" }), 3); // a run is filed by the letters of its header
  assert.deepEqual(
    server.asked.map(({ body }) => JSON.parse(body)),
    [
      { kind: "user", id: "7" },
      { kind: "conversation", id: "chat%201" },
      { kind: "source", id: "r%C3%A9%2F1" },
      { kind: "run", id: "a b/%20" },
    ],
  );
  for (const { method, path, headers } of server.asked) {
    assert.deepEqual([method, path, headers.authorization], ["POST", "/v1/forget", "Bearer dk_secret"]);
  }
  for (const odd of [" ünï,%20/", "none", "half \ud83d", "x".repeat(300)]) {
    await distill.forget({ user: odd });
    const said = distill.run("t", { user: odd }, (run) => run.headers["X-Distill-User"]);
    assert.equal(JSON.parse(server.asked.at(-1)!.body).id, said);
  }
});

test("what names nobody is a mistake in the app", async (t) => {
  const server = await fakeServer(done);
  t.after(server.close);
  const distill = new Distill(server.url, "dk");
  const wrong = [{}, { user: null }, { user: 1, conversation: 2 }, { user: "  " }, { user: {} }, { source: ["a"] }, { team: 1 }, { run: "" }, { user: Promise.resolve(1) }];
  for (const whom of wrong) await assert.rejects(distill.forget(whom as never), TypeError);
  assert.equal(server.asked.length, 0);
});

test("after trouble it asks again, and it throws when nobody said that it happened", async (t) => {
  const pauses = hurry(t);
  const cases: [status: number, body: string, times: number, why: RegExp][] = [
    [503, "no store", 3, /503: no store/],
    [429, "", 3, /429/],
    [401, "Unknown Distill key.", 1, /401: Unknown Distill key\./],
    [200, "<html>Sign in", 1, /in Distill's place/],
    [200, '{"removed": "all"}', 1, /in Distill's place/],
    [302, "", 1, /302/],
  ];
  for (const [status, body, times, why] of cases) {
    const server = await fakeServer({ status, body, headers: status === 302 ? { location: "https://evil.org/v1/forget" } : {} });
    t.after(server.close);
    const distill = new Distill(server.url, "dk_secret", { fallback: { baseURL: "https://api.example.com/v1", apiKey: "sk" } });
    await assert.rejects(distill.forget({ user: "asha" }), (e: Error) => {
      assert.ok(e instanceof NotForgotten && why.test(e.message) && !/asha|dk_secret/.test(e.message), e.message);
      return true;
    });
    assert.equal(server.asked.length, times);
  }
  assert.deepEqual(pauses, [500, 2_000, 500, 2_000]);

  const away = new Distill((await nobody()).url, "dk");
  await assert.rejects(away.forget({ user: "asha" }), { name: "NotForgotten", message: /ECONNREFUSED/ });

  const slow = await fakeServer({ ...done, takesMs: 3_000 }); // `hurry` makes 2 s shorter
  t.after(slow.close);
  await assert.rejects(new Distill(slow.url, "dk").forget({ user: "asha" }, 300), /TimeoutError/);
  assert.equal(slow.asked.length, 1); // the limit is for all tries together
});

test("when a call found Distill away, it is asked once", async (t) => {
  hurry(t);
  const [server, provider] = [await fakeServer({ status: 503 }), await fakeServer()];
  t.after(() => (server.close(), provider.close()));
  const distill = new Distill(server.url, "dk", { warn: () => {}, fallback: { baseURL: `${provider.url}/v1`, apiKey: "sk" } });
  await distill.fetch(`${distill.baseURL}/chat/completions`, { method: "POST", body: "{}" });
  await assert.rejects(distill.forget({ user: "asha" }), { name: "NotForgotten" });
  assert.deepEqual(server.asked.map(({ path }) => path), ["/v1/chat/completions", "/v1/forget"]);
  Object.assign(server.answer, { status: 200, ...done }); // it is back, and the calls don't know that yet
  assert.equal(await distill.forget({ user: "asha" }), 3);
  assert.equal(provider.asked.length, 1); // the call, and never whom to forget
});

test("an http address that is https by now", async () => {
  const seen: string[] = [];
  const fetch = async (input: string | URL | Request) => {
    seen.push(String(input));
    const moved = { status: 301, headers: { location: "https://distill.example.com/v1/forget" } };
    return String(input).startsWith("http:") ? new Response(null, moved) : new Response('{"removed": 1}');
  };
  assert.equal(await new Distill("http://distill.example.com", "dk", { fetch }).forget({ user: "a" }), 1);
  assert.deepEqual(seen, ["http://distill.example.com/v1/forget", "https://distill.example.com/v1/forget"]);
});
