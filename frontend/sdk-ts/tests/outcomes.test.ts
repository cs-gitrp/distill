/** Outcomes go out beside the app, in order, and never cost it anything. */

import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { test } from "node:test";
import { promisify } from "node:util";
import { Distill, type Options } from "distill-sdk";
import { fakeServer, HERE, until } from "./helpers.js";

type Fake = Awaited<ReturnType<typeof fakeServer>>;
const once = (distill: Distill) => distill.run("t", (run) => run);

function make(url: string, options: Options = {}) {
  const warned: string[] = [];
  return { distill: new Distill(url, "dk_secret", { warn: (m) => warned.push(m), ...options }), warned };
}

const script = (code: string) =>
  promisify(execFile)(process.execPath, ["--input-type=module", "-e", `import { Distill } from "distill-sdk";\n${code}`], {
    cwd: HERE,
    timeout: 60_000,
  });

test("an outcome is sent beside the app, and in order", async () => {
  const server = await fakeServer({ takesMs: 100 });
  const { distill, warned } = make(server.url);
  const run = once(distill);
  const began = performance.now();
  for (let n = 0; n < 3; n++) run.outcome({ score: n / 10, thumbs: "up", event: undefined });
  run.outcome({}); // says nothing
  run.outcome({ success: null });
  assert.ok(performance.now() - began < 20);
  await distill.close();
  assert.deepEqual(server.asked.map(({ body }) => JSON.parse(body)), [0, 0.1, 0.2].map((score) => ({ score, thumbs: "up" })));
  const { path, headers, method } = server.asked[0]!;
  assert.deepEqual([method, path, headers.authorization], ["POST", `/v1/runs/${run.id}/outcome`, "Bearer dk_secret"]);
  assert.deepEqual(warned, []);
  distill.outcome("a run/of ein Größe", { success: false }); // after closing, and from an id alone
  await distill.flush();
  assert.equal(server.asked[3]!.path, "/v1/runs/a%20run%2Fof%20ein%20Gr%C3%B6%C3%9Fe/outcome");
  server.close();
});

test("an outcome that fails is a warning without the key in it, and never an error", async () => {
  const cases: [name: string, server: Partial<Fake["answer"]>, said: object, warning: RegExp][] = [
    ["refused", { status: 503 }, { success: true }, /not taken \(503\): \{\}/],
    ["sent elsewhere", { status: 307, headers: { Location: "https://evil.org" } }, { success: true }, /not taken \(307\)/],
    ["slow", { takesMs: 2_000 }, { success: true }, /could not be sent \(TimeoutError\)/],
    ["not to be written", {}, { score: 1n }, /could not be sent \(TypeError\)/],
  ];
  for (const [name, answer, said, warning] of cases) {
    const server = await fakeServer(answer);
    const { distill, warned } = make(server.url, { timeoutMs: 200 });
    once(distill).outcome(said);
    await distill.close();
    assert.match(warned.join("\n"), warning, name);
    server.close();
  }
  const gone = await fakeServer();
  gone.close();
  const { distill, warned } = make(gone.url);
  once(distill).outcome({ success: true });
  distill.outcome(undefined as never, { success: true });
  distill.outcome("run", undefined as never);
  await distill.close();
  assert.match(warned.join("\n"), /ECONNREFUSED/);
  assert.equal(warned.length, 3);

  const odd = new Distill(gone.url, "ключ\n", { warn: (m) => warned.push(m) }); // fetch quotes a header it refuses
  once(odd).outcome({ success: true });
  await odd.close();
  assert.equal(warned.length, 4);
  assert.doesNotMatch(warned.join("\n"), /dk_secret|ключ/);
});

test("a warning goes to the console, and a logger that fails hurts nobody", async (t) => {
  const gone = await fakeServer();
  gone.close();
  const { mock } = t.mock.method(console, "warn", () => {});
  const plain = new Distill(gone.url, "dk");
  once(plain).outcome({ success: true });
  await plain.close();
  assert.equal(mock.callCount(), 1);
  const { distill } = make(gone.url, { warn: () => { throw new Error("logger"); }, waitUntil: () => { throw new Error("no request"); } });
  once(distill).outcome({ success: true });
  await distill.close();
});

test("an answer that begins and never ends takes no longer than any other", async () => {
  const fetch = async () => new Response(new ReadableStream({ start() {} }));
  const { distill, warned } = make("https://x.org", { fetch, timeoutMs: 50 });
  once(distill).outcome({ success: true });
  await distill.flush();
  assert.match(warned[0]!, /TimeoutError/);
});

test("more outcomes than the server can take are dropped", async () => {
  const server = await fakeServer({ takesMs: 300 });
  const { distill, warned } = make(server.url);
  const began = performance.now();
  for (let n = 0; n < 1_100; n++) once(distill).outcome({ success: true });
  assert.ok(performance.now() - began < 200);
  assert.equal(warned.length, 100);
  assert.match(warned[0]!, /1000 are waiting already/);
  await distill.close(100);
  assert.match(warned.at(-1)!, /1000 outcomes were not sent in time/);
  assert.equal(server.asked.length, 1);
  server.close();
});

test("a server that can't be reached is not asked for everything that waits, and is asked again later", async () => {
  const server = await fakeServer({ takesMs: 1_000 });
  const { distill, warned } = make(server.url, { timeoutMs: 50 });
  for (let n = 0; n < 500; n++) once(distill).outcome({ success: true });
  await distill.flush();
  assert.equal(server.asked.length, 3);
  assert.match(warned.at(-1)!, /can't be reached, so 497 more outcomes were dropped/);
  server.answer.takesMs = 0;
  once(distill).outcome({ success: true });
  await distill.flush();
  assert.equal(server.asked.length, 4);
  assert.equal(warned.length, 4);
  server.close();
});

test("flush waits for what is on its way, no longer than told, and never fails", async () => {
  const server = await fakeServer({ takesMs: 300 });
  const { distill, warned } = make(server.url, { timeoutMs: Infinity });
  await distill.flush(); // with nothing to wait for
  once(distill).outcome({ success: true });
  let began = performance.now();
  await distill.flush(50);
  assert.ok(performance.now() - began < 250);
  began = performance.now();
  await distill.close(Infinity);
  assert.ok(performance.now() - began < 2_000);
  assert.equal(server.asked.length, 1);
  assert.deepEqual(warned, []);
  server.close();
});

test("a serverless platform is told what to wait for", async () => {
  const server = await fakeServer({ takesMs: 50 });
  const waits: Promise<unknown>[] = [];
  const { distill } = make(server.url, { waitUntil: (sent) => waits.push(sent) });
  const run = once(distill);
  run.outcome({ success: true });
  run.outcome({ score: 1 });
  assert.equal(waits.length, 2);
  await Promise.all(waits);
  assert.equal(server.asked.length, 2);
  server.close();
});

test("a sender that was stopped in the middle, as Cloudflare does, is replaced", async () => {
  let hangs = true;
  const asked: string[] = [];
  const fetch = async (url: string | URL | Request) => {
    asked.push(String(url));
    return hangs ? new Promise<Response>(() => {}) : new Response("{}");
  };
  const { distill } = make("https://x.org", { fetch, timeoutMs: 50 });
  const { setTimeout: real } = globalThis;
  globalThis.setTimeout = (() => 0) as never; // its timers go with it
  distill.outcome("a", { success: true });
  distill.outcome("b", { success: true });
  await new Promise((go) => real(go, 10));
  globalThis.setTimeout = real;
  hangs = false;
  await new Promise((go) => setTimeout(go, 1_100));
  distill.outcome("c", { success: true });
  await distill.flush();
  assert.deepEqual(asked.map((url) => url.split("/")[5]), ["a", "b", "c"]);
});

test("what a short script says last still arrives, and a dead server doesn't keep it from ending", async () => {
  const server = await fakeServer();
  await script(`new Distill("${server.url}", "dk").run("t", (run) => run.outcome({ success: true }));`);
  assert.equal(server.asked.length, 1);
  server.answer.takesMs = 60_000;
  const began = performance.now();
  await script(`
    const distill = new Distill("${server.url}", "dk", { timeoutMs: 500 });
    for (let n = 0; n < 100; n++) distill.run("t", (run) => run.outcome({ success: true }));`);
  assert.ok(performance.now() - began < 10_000);
  await until(() => server.asked.length, (n) => n === 4);
  server.close();
});
