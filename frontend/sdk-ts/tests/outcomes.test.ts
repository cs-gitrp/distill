/** Outcomes go out beside the app, the last word on each run counts, and they never cost the app anything. */

import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { test } from "node:test";
import { promisify } from "node:util";
import { Distill, type Options } from "distill-sdk";
import { type Answer, fakeServer, HERE, hurry, nobody } from "./helpers.js";

const once = (distill: Distill) => distill.run("t", (run) => run);
const sleep = (ms: number) => new Promise((go) => setTimeout(go, ms));

function make(url: string, options: Options = {}) {
  const warned: string[] = [];
  return { distill: new Distill(url, "dk_secret", { warn: (m) => warned.push(m), ...options }), warned };
}

const script = (code: string) =>
  promisify(execFile)(process.execPath, ["--input-type=module", "-e", `import { Distill } from "distill-sdk";\n${code}`], {
    cwd: HERE,
    timeout: 60_000,
  });

test("an outcome is sent beside the app, and what is said at once goes together", async () => {
  const server = await fakeServer({ takesMs: 200 });
  const { distill, warned } = make(server.url);
  const run = once(distill);
  const began = performance.now();
  for (let n = 0; n < 3; n++) run.outcome({ score: n / 10, thumbs: "up", event: undefined });
  run.outcome({}); // says nothing
  run.outcome({ success: null });
  assert.ok(performance.now() - began < 150); // the server's answer takes longer
  await distill.close();
  assert.deepEqual(server.asked.map(({ body }) => JSON.parse(body)), [{ score: 0.2, thumbs: "up" }]);
  const { path, headers, method } = server.asked[0]!;
  assert.deepEqual([method, path, headers.authorization], ["POST", `/v1/runs/${run.id}/outcome`, "Bearer dk_secret"]);
  assert.deepEqual(warned, []);
  distill.outcome("a run/of ein Größe", { success: false }); // after closing, and from an id alone
  await distill.flush();
  assert.equal(server.asked[1]!.path, "/v1/runs/a%20run%2Fof%20ein%20Gr%C3%B6%C3%9Fe/outcome");
  server.close();
});

test("eight runs at the same time, and of one run one after the other", async () => {
  const server = await fakeServer({ takesMs: 30 });
  const { distill, warned } = make(server.url);
  for (let n = 1; n <= 5; n++) {
    for (let run = 0; run < 20; run++) distill.outcome(`run-${run}`, n === 1 ? { success: true, score: 0 } : { score: n / 10 });
    await sleep(20);
  }
  await distill.flush();
  assert.deepEqual(server.most, { open: 8, forOne: 1 });
  for (let run = 0; run < 20; run++) {
    const said = server.asked.filter(({ path }) => path === `/v1/runs/run-${run}/outcome`).map(({ body }) => JSON.parse(body));
    assert.equal(said[0].success, true); // whatever was said of it later
    const scores = said.map(({ score }) => score);
    assert.deepEqual([scores.at(-1), scores], [0.5, [...scores].sort()]);
  }
  assert.ok(server.asked.length < 100);
  assert.deepEqual(warned, []);
  server.close();
});

test("what doesn't get through is tried twice more, and what is refused is not", async (t) => {
  const again = [500, 2_000];
  const cases: [name: string, answer: Answer, pauses: number[], warning: RegExp][] = [
    ["a server that is away", { status: 503 }, again, /not taken \(503\): \{\}/],
    ["too much at once", { status: 429 }, again, /not taken \(429\)/],
    ["slow", { takesMs: 400 }, again, /could not be sent \(TimeoutError\)/],
    ["not allowed", { status: 400, body: "no".repeat(5_000) }, [], /not taken \(400\): (no){100}$/],
    ["sent elsewhere", { status: 307, headers: { Location: "https://evil.org" } }, [], /not taken \(307\)/],
  ];
  const pauses = hurry(t);
  for (const [name, answer, expected, warning] of cases) {
    const server = await fakeServer(answer);
    const { distill, warned } = make(server.url, { timeoutMs: 100 });
    once(distill).outcome({ success: true });
    await distill.flush();
    assert.equal(warned.length, 1, name);
    assert.match(warned[0]!, warning, name);
    assert.deepEqual(pauses.splice(0), expected, name);
    assert.equal(server.asked.length, expected.length + 1, name);
    server.close();
  }
  const { distill, warned } = make((await nobody()).url);
  once(distill).outcome({ success: true });
  await distill.flush();
  assert.deepEqual([pauses.splice(0), warned], [again, ["distill: an outcome could not be sent (ECONNREFUSED)"]]);
});

test("what gets through at the third try is no warning, and what was said later comes after it", async (t) => {
  const pauses = hurry(t);
  const server = await fakeServer({ status: 503 });
  const { distill, warned } = make(server.url);
  distill.outcome("a", { success: false, score: 0.1 });
  while (server.asked.length < 2) await sleep(1);
  distill.outcome("a", { success: true });
  distill.outcome("a", { thumbs: "up" });
  server.answer.status = 200;
  await distill.flush();
  const first = { success: false, score: 0.1 };
  assert.deepEqual(server.asked.map(({ body }) => JSON.parse(body)), [first, first, first, { success: true, thumbs: "up" }]);
  assert.deepEqual([pauses, warned], [[500, 2_000], []]);
  server.close();
});

test("what doesn't fit stays here, by the name of its field, and the rest is sent", async () => {
  const server = await fakeServer();
  const { distill, warned } = make(server.url);
  const circle: Record<string, unknown> = {};
  circle["it"] = circle;
  const cases: [string, unknown][] = [
    ["score", 1n], ["score", NaN], ["score", Infinity], ["score", 5], ["score", "0.5"], ["success", circle], ["success", 1],
    ["success", () => true], ["thumbs", "sideways"], ["event", "Somebody's words"], ["event", { toJSON() { throw new Error(); } }],
  ];
  for (const [n, [kind, value]] of cases.entries()) {
    distill.outcome(`run-${n}`, { success: true, score: 0, [kind]: value });
    assert.match(warned[n]!, new RegExp(`^distill: the ${kind} of an outcome was left out, as it has to be .+`));
    distill.outcome(`alone-${n}`, { [kind]: value }); // and then there is nothing to send
    warned.pop();
  }
  await distill.flush();
  for (const [n, [kind]] of cases.entries()) {
    const { [kind]: _, ...rest } = { success: true, score: 0 } as Record<string, unknown>;
    assert.deepEqual(JSON.parse(server.asked.find(({ path }) => path === `/v1/runs/run-${n}/outcome`)!.body), rest);
  }
  assert.equal(server.asked.length, cases.length);
  assert.equal(warned.length, cases.length);
  assert.doesNotMatch(warned.join(), /Somebody|sideways/);
  server.close();
});

test("whatever it is given, it never throws, and never says the key", async (t) => {
  hurry(t);
  const { distill, warned } = make((await nobody()).url);
  distill.outcome(undefined as never, { success: true });
  distill.outcome(7 as never, { success: true });
  distill.outcome("run", undefined as never);
  distill.outcome("run", { get success(): boolean { throw new Error("dk_secret"); } });
  assert.equal(warned.length, 4);
  const odd = new Distill("http://127.0.0.1:1", "ключ\n", { warn: (m) => warned.push(m) }); // fetch quotes a header it refuses
  once(odd).outcome({ success: true });
  await odd.close();
  assert.deepEqual(warned.slice(4), ["distill: an outcome could not be sent (TypeError)"]);
  assert.doesNotMatch(warned.join("\n"), /dk_secret|ключ/);
});

test("a warning goes to the console, and a logger that fails hurts nobody", async (t) => {
  hurry(t);
  const gone = await nobody();
  const { mock } = t.mock.method(console, "warn", () => {});
  const plain = new Distill(gone.url, "dk");
  once(plain).outcome({ success: true });
  await plain.close();
  assert.equal(mock.callCount(), 1);
  const { distill } = make(gone.url, { warn: () => { throw new Error("logger"); }, waitUntil: () => { throw new Error("no request"); } });
  once(distill).outcome({ success: true });
  await distill.close();
});

test("one time limit for all of a try, and no more than the beginning of a reply is read", async (t) => {
  const pauses = hurry(t);
  const never = async () => new Response(new ReadableStream({ start() {} }));
  const { distill, warned } = make("https://x.org", { fetch: never, timeoutMs: 20 });
  once(distill).outcome({ success: true });
  await distill.flush();
  assert.deepEqual([pauses.length, warned], [2, ["distill: an outcome could not be sent (TimeoutError)"]]);

  let sent = 0;
  const endless = createServer((_, response) => {
    const more = () => {
      while (!response.destroyed && response.write("x".repeat(1_000))) sent++;
      response.once("drain", more);
    };
    more();
  });
  await new Promise<void>((ready) => endless.listen(0, "127.0.0.1", ready));
  const told = make(`http://127.0.0.1:${(endless.address() as AddressInfo).port}`);
  once(told.distill).outcome({ success: true });
  await told.distill.flush();
  assert.deepEqual(told.warned, []);
  assert.ok(sent < 5_000, `${sent} kB`); // what fits into the pipes on the way
  endless.closeAllConnections();
  endless.close();
});

test("ten thousand can wait, and what is lost is counted", async () => {
  const server = await fakeServer({ takesMs: 1_000 });
  const { distill, warned } = make(server.url);
  const began = performance.now();
  for (let n = 0; n < 10_250; n++) distill.outcome(`run-${n}`, { success: true });
  distill.outcome("run-0", { score: 1 }); // more about one that waits has its place already
  assert.ok(performance.now() - began < 1_000);
  assert.deepEqual(warned.splice(0), [1, 101, 201].map((n) => `distill: 10000 outcomes are waiting already, and ${n} were dropped so far`));
  while (server.asked.length < 8) await sleep(1);
  await distill.close(50);
  assert.deepEqual(warned, [
    "distill: 10000 outcomes were not sent in time",
    "distill: 250 outcomes were dropped in all, because too many were waiting",
  ]);
  assert.equal(server.asked.length, 8);
  server.close();
});

test("a server that can't be reached is not asked for everything that waits, and is asked again later", async (t) => {
  hurry(t);
  const server = await fakeServer({ takesMs: 1_000 });
  const { distill, warned } = make(server.url, { timeoutMs: 50 });
  for (let n = 0; n < 500; n++) once(distill).outcome({ success: true });
  await distill.flush();
  const dropped = warned.filter((w) => w.includes("can't be reached"));
  assert.equal(dropped.length, 1);
  assert.equal(Number(/so (\d+) more outcomes were dropped/.exec(dropped[0]!)![1]) + warned.length - 1, 500);
  assert.ok(server.asked.length <= 30, `${server.asked.length}`); // eight at once, and two that began meanwhile
  server.answer.takesMs = 0;
  server.asked.length = warned.length = 0;
  once(distill).outcome({ success: true });
  await distill.flush();
  assert.deepEqual([server.asked.length, warned], [1, []]);
  server.close();
});

test("one that is refused, or that JSON can't write, doesn't count as a server that is away", async () => {
  const server = await fakeServer({ status: 400 });
  const { distill, warned } = make(server.url);
  for (let n = 0; n < 30; n++) distill.outcome(`bad-${n}`, n < 20 ? { success: true } : ({ score: 1n } as never));
  await distill.flush();
  assert.equal(server.asked.length, 20);
  assert.equal(warned.length, 30);
  server.close();
});

test("flush and close wait for what is on its way, no longer than told, and never fail", async () => {
  const server = await fakeServer({ takesMs: 700 });
  const { distill, warned } = make(server.url, { timeoutMs: Infinity });
  await distill.flush(); // with nothing to wait for
  once(distill).outcome({ success: true });
  let began = performance.now();
  await distill.flush(50);
  assert.ok(performance.now() - began < 600);
  began = performance.now();
  await distill.close(Infinity);
  assert.ok(performance.now() - began < 2_000);
  assert.equal(server.asked.length, 1);
  assert.deepEqual(warned, []);

  // while somebody goes on adding
  const adding = setInterval(() => once(distill).outcome({ success: true }), 1);
  await sleep(20);
  began = performance.now();
  await distill.close(100);
  assert.ok(performance.now() - began < 600);
  clearInterval(adding);
  assert.equal(warned.length, 1);
  assert.match(warned[0]!, /^distill: \d+ outcomes were not sent in time$/);
  await Promise.all([distill.close(50), distill.close(50), distill.flush(50)]);
  server.close();
});

/** An http address that sends everybody to `to`, and a server behind whatever https address they come to then. */
async function moved(to: (path: string) => string, status = 301) {
  const server = await fakeServer();
  const seen: string[] = [];
  const fetch = async (url: string | URL | Request, init?: RequestInit) => {
    seen.push(`${new Headers(init?.headers).get("authorization")} ${String(url)}`);
    // the https half is only made up: a certificate would be one more secret in here
    if (String(url).startsWith("https:")) return globalThis.fetch(String(url).replace(/^https:..[^/]+/, server.url), init);
    return new Response("moved", { status, headers: { Location: to(new URL(String(url)).pathname) } });
  };
  return { server, seen, ...make("http://distill.example.com", { fetch }) };
}

test("an http address that was moved to https is followed there, and from then on asked there", async () => {
  for (const [status, port] of [[301, ""], [302, ":8443"], [307, ""], [308, ":8443"]] as const) {
    const { server, seen, distill, warned } = await moved((path) => `https://distill.example.com${port}${path}`, status);
    const at = (scheme: string, run: string) => `Bearer dk_secret ${scheme}/v1/runs/${run}/outcome`;
    const https = `https://distill.example.com${port}`;
    distill.outcome("a b/c", { success: true });
    await distill.flush();
    assert.deepEqual(seen.splice(0), [at("http://distill.example.com", "a%20b%2Fc"), at(https, "a%20b%2Fc")]);
    const { method, body, headers } = server.asked[0]!;
    assert.deepEqual([method, body, headers.authorization], ["POST", '{"success":true}', "Bearer dk_secret"]);
    for (const run of ["a", "b"]) distill.outcome(run, { success: true });
    await distill.flush();
    assert.deepEqual(seen, [at(https, "a"), at(https, "b")]); // the key went over plain http once
    assert.deepEqual(warned, []);
    server.close();
  }
});

test("a redirect to anywhere else is a refusal, also when a page to sign in would say 200", async (t) => {
  const pauses = hurry(t);
  for (const to of [
    (path: string) => `https://evil.org${path}`,
    (path: string) => `https://distill.example.com.evil.org${path}`,
    (path: string) => `http://distill.example.com:81${path}`,
    () => "https://distill.example.com/login",
    (path: string) => `https://distill.example.com/login?next=${path}`,
    (path: string) => `https://distill.example.com${path}?next=1`,
    (path: string) => `https://distill.example.com${path}/`,
    () => "https://",
    () => "",
  ]) {
    const { server, seen, distill, warned } = await moved(to);
    for (let n = 1; n <= 2; n++) {
      distill.outcome("a", { success: true });
      await distill.flush();
      assert.deepEqual(seen.splice(0), ["Bearer dk_secret http://distill.example.com/v1/runs/a/outcome"], to("/x")); // and nothing is remembered
      assert.deepEqual(warned.splice(0), ["distill: an outcome was not taken (301): moved"]);
    }
    assert.deepEqual([server.asked.length, pauses.length], [0, 0]);
    server.close();
  }
});

test("a serverless platform is told what to wait for", async () => {
  const server = await fakeServer({ takesMs: 50 });
  const waits: Promise<unknown>[] = [];
  const { distill } = make(server.url, { waitUntil: (sent) => waits.push(sent) });
  once(distill).outcome({ success: true });
  once(distill).outcome({ score: 1 });
  assert.equal(waits.length, 2);
  await Promise.all(waits);
  assert.equal(server.asked.length, 2);
  server.close();
});

test("one that was stopped in the middle, as Cloudflare does, is sent by the next", async (t) => {
  let hangs = true;
  const asked: string[] = [];
  const fetch = async (url: string | URL | Request, init?: RequestInit) => {
    asked.push(`${String(url).split("/")[5]} ${String(init?.body)}`);
    return hangs ? new Promise<Response>(() => {}) : new Response("{}");
  };
  const { distill, warned } = make("https://x.org", { fetch, timeoutMs: 50 });
  const { setTimeout: real } = globalThis;
  globalThis.setTimeout = ((then: () => void, ms: number, ...more: []) => (ms === 50 ? 0 : real(then, ms, ...more))) as never; // its timers go with it
  distill.outcome("a", { success: true, score: 0 });
  distill.outcome("b", { success: true });
  await new Promise((go) => real(go, 5));
  globalThis.setTimeout = real;
  hangs = false;
  distill.outcome("a", { score: 1 });
  t.mock.timers.enable({ apis: ["Date"], now: Date.now() + 1_100 });
  distill.outcome("c", { success: true });
  await distill.flush();
  assert.deepEqual(asked.slice(2).sort(), ['a {"success":true,"score":1}', 'b {"success":true}', 'c {"success":true}']);
  assert.deepEqual(warned, []);
});

test("what a short script says last still arrives, also at the second try", async () => {
  const server = await fakeServer();
  await script(`new Distill("${server.url}", "dk").run("t", (run) => run.outcome({ success: true }));`);
  assert.equal(server.asked.length, 1);
  server.answer.status = 503;
  const ended = script(`new Distill("${server.url}", "dk").run("t", (run) => run.outcome({ success: true }));`);
  while (server.asked.length < 2) await sleep(5);
  server.answer.status = 200;
  assert.equal((await ended).stderr, "");
  assert.equal(server.asked.length, 3);
  server.close();
});

test("a server that is away doesn't keep a program from ending, and what is lost is one warning", async () => {
  const gone = await nobody();
  const program = async (then: string) => {
    const { stdout, stderr } = await script(`
      const listening = () => ["beforeExit", "exit"].map((end) => process.listenerCount(end));
      const before = listening(); // Node has one of its own
      for (let n = 0; n < 3; n++) {
        const distill = new Distill("${gone.url}", "dk");
        for (let run = 0; run < 5; run++) distill.outcome("run-" + run, { success: true });
      }
      const began = Date.now();
      console.log(...listening().map((many, n) => many - before[n]));
      process.on("exit", () => console.log(Date.now() - began));
      ${then}`);
    assert.equal(stderr, "distill: 5 outcomes were not sent in time\n".repeat(3)); // one of each Distill
    const [added, took] = stdout.split("\n");
    assert.equal(added, "1 1"); // once, however many Distills there are
    return Number(took);
  };
  const took = await program("");
  assert.ok(took > 1_800 && took < 3_500, `${took} ms`);
  assert.ok((await program("process.exit();")) < 500);
});
