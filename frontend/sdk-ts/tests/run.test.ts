/** Which run a call says it belongs to, and that the app's own call is never the worse for it. */

import assert from "node:assert/strict";
import { test } from "node:test";
import { Distill, type Run } from "distill-sdk";
import { Readable } from "node:stream";
import { fakeServer } from "./helpers.js";

const URL_ = "https://distill.example.com";
const sleep = (ms: number) => new Promise((go) => setTimeout(go, ms));

type Answer = (url: string, hop: number) => Response;

/** Everything on the network, which remembers what it was asked. */
function world(answer: Answer = () => new Response("ok")) {
  const seen: { url: string; headers: Headers; method: string; body: unknown; input: unknown; init: unknown }[] = [];
  const fetch = async function (this: unknown, input: string | URL | Request, init?: RequestInit) {
    assert.equal(this, undefined, "browsers and Cloudflare refuse a fetch that is called as a method");
    const request = new Request(input, { ...init, ...(init?.body ? { duplex: "half" } : {}) } as RequestInit);
    const body = request.body ? await request.text() : null;
    seen.push({ url: request.url, headers: request.headers, method: request.method, body, input, init });
    return answer(request.url, seen.length);
  };
  return { seen, fetch };
}

const ours = (headers: Headers) => Object.fromEntries([...headers].filter(([name]) => name.startsWith("x-distill")));

function make(answer?: Answer, url = URL_) {
  const warned: string[] = [];
  const { seen, fetch } = world(answer);
  return { distill: new Distill(url, "dk_secret", { fetch, warn: (m) => warned.push(m) }), seen, warned };
}

test("a call says which run it belongs to, and one outside a run stays as it is", async () => {
  const { distill, seen } = make();
  const url = `${distill.baseURL}/chat/completions`;
  const plain = { method: "POST", body: "{}" };
  await distill.fetch(url, plain);
  assert.equal(seen[0]!.init, plain);
  const back = await distill.run("support", { user: "asha@x.org", conversation: 7, sources: ["a,b.pdf", "Räume"] }, async (run) => {
    await distill.fetch(url, plain);
    await distill.run("inner", async (inner) => {
      await distill.fetch(url);
      assert.equal(ours(seen[2]!.headers)["x-distill-run"], inner.id);
      assert.equal(ours(seen[2]!.headers)["x-distill-capture"], undefined); // it names nobody
    });
    await distill.fetch(url, { headers: { "x-distill-run": "by-hand" } });
    return run.id;
  });
  await distill.fetch(url);
  assert.deepEqual(ours(seen[1]!.headers), {
    "x-distill-run": back, "x-distill-task": "support", "x-distill-user": "asha%40x.org",
    "x-distill-conversation": "7", "x-distill-sources": "a%2Cb.pdf,R%C3%A4ume", "x-distill-capture": "content",
  });
  assert.equal(seen[1]!.body, "{}");
  assert.deepEqual(ours(seen[3]!.headers), { "x-distill-run": "by-hand" });
  assert.deepEqual(ours(seen[4]!.headers), {});
});

test("whatever an app may give fetch, the call arrives whole", async () => {
  const { distill, seen } = make();
  const url = `${distill.baseURL}/chat/completions`;
  const said = { method: "POST", headers: { Authorization: "Bearer dk", "Content-Type": "application/json" }, body: "{}" };
  await distill.run("t", async (run) => {
    await distill.fetch(new URL(url), said);
    await distill.fetch(new Request(url, said));
    await distill.fetch(url, new Request(url, said) as RequestInit);
    await distill.fetch(new Request(url, { ...said, body: "other" }), { body: "{}" });
    await distill.fetch(url, { ...said, headers: Object.entries(said.headers) as [string, string][] });
    await distill.fetch(url, { ...said, url, agent: 7 } as RequestInit);
    assert.equal((seen[5]!.init as { agent: number }).agent, 7); // for a fetch that knows more than the standard one
    for (const { headers, method, body } of seen) {
      assert.deepEqual([method, body, headers.get("authorization")], ["POST", "{}", "Bearer dk"]);
      assert.equal(headers.get("x-distill-run"), run.id);
    }
  });
  assert.equal(seen.length, 6);
});

test("a Request of the app's own kind, for a fetch of its own", async () => {
  class Foreign {
    constructor(readonly url: string, readonly headers = new Map([["a", "b"]]), readonly method = "POST", readonly body = null) {}
  }
  const seen: { input: unknown; init: RequestInit }[] = [];
  const own = async (input: unknown, init?: RequestInit) => (seen.push({ input, init: init! }), new Response());
  const distill = new Distill(URL_, "dk", { fetch: own });
  const request = new Foreign(`${URL_}/v1/x`);
  await distill.run("t", { private: true }, () => distill.fetch(request as never));
  assert.equal(seen[0]!.input, request);
  const headers = new Headers(seen[0]!.init.headers);
  assert.deepEqual([headers.get("a"), headers.get("x-distill-capture")], ["b", "off"]);
});

test("it can take the place of the global fetch", async () => {
  const { fetch } = globalThis;
  const server = await fakeServer();
  const distill = new Distill(server.url, "dk");
  globalThis.fetch = distill.fetch;
  try {
    await distill.run("t", async (run) => (await fetch(`${distill.baseURL}/x`), await globalThis.fetch(`${distill.baseURL}/x`), run.outcome({ success: true })));
    await distill.flush();
  } finally {
    globalThis.fetch = fetch;
  }
  assert.deepEqual(server.asked.map(({ headers }) => headers["x-distill-task"]), [undefined, "t", undefined]);
  server.close();
});

test("runs at the same time do not mix", async () => {
  const { distill, seen } = make();
  const runs = await Promise.all(
    Array.from({ length: 50 }, (_, n) =>
      distill.run(`t${n}`, async (run) => {
        for (let i = 0; i < 3; i++) {
          await sleep(Math.random() * 5);
          await Promise.all([distill.fetch(`${distill.baseURL}/models`), sleep(1)]);
        }
        return `t${n} ${run.id}`;
      }),
    ),
  );
  const said = seen.map(({ headers }) => `${headers.get("x-distill-task")} ${headers.get("x-distill-run")}`);
  assert.deepEqual(said.sort(), [...runs, ...runs, ...runs].sort());
});

test("a run gives back what the work gives back, and its errors are the app's", async () => {
  const { distill } = make();
  assert.equal(distill.run("t", () => 7), 7); // no promise where the app made none
  const mine = new Error("mine");
  assert.throws(() => distill.run("t", () => { throw mine; }), mine);
  await assert.rejects(distill.run("t", async () => { throw mine; }), mine);
});

test("nobody else hears whose conversation it is", async () => {
  const cases: [root: string, url: string, ours: boolean][] = [
    [URL_, `${URL_}/v1/chat/completions`, true],
    [`${URL_}:443/v1/`, "https://DISTILL.example.com/v1/models", true],
    ["https://x.org/distill", "https://x.org/distill/v1/chat/completions", true],
    ["https://x.org/distill", "https://x.org/v1/chat/completions", false],
    ["https://x.org/distill", "https://x.org/distill/../v1/chat/completions", false],
    [URL_, "http://distill.example.com/v1/models", false],
    [URL_, `${URL_}:8443/v1/models`, false],
    [URL_, "https://api.openai.com/v1/chat/completions", false],
    [URL_, `${URL_}.evil.org/v1/models`, false],
    [URL_, `${URL_}@evil.org/v1/models`.replace("@", "%40"), false],
  ];
  for (const [root, url, yes] of cases) {
    const { distill, seen } = make(undefined, root);
    await distill.run("t", { user: "asha" }, () => distill.fetch(url).catch(() => {}));
    assert.equal(seen.some(({ headers }) => headers.has("x-distill-user")), yes, url);
  }
  // also when a client got them by hand and is then pointed at somebody else
  const { distill, seen } = make();
  await distill.run("t", { user: "asha" }, (run) => distill.fetch("https://api.openai.com/v1/x", { headers: { ...run.headers, a: "b" } }));
  assert.deepEqual([...seen[0]!.headers], [["a", "b"]]);
});

const away = (status: number, to: string): Answer => (_, hop) =>
  hop === 1 ? new Response("gone", { status, headers: { Location: to } }) : new Response("ok");

test("a redirect to somewhere else does not take the names or the key along", async () => {
  for (const byHand of [false, true]) {
    const { distill, seen } = make(away(307, "https://evil.org/v1/x"));
    const call = (run?: Run) =>
      distill.fetch(`${distill.baseURL}/chat/completions`, {
        method: "POST", body: "{}", headers: { Authorization: "Bearer dk", "X-Own": "1", ...run?.headers },
      });
    if (byHand) await call(distill.run("t", { user: "asha" }, (run) => run)); // from outside the run
    else await distill.run("t", { user: "asha" }, () => call());
    assert.ok(seen[0]!.headers.has("x-distill-user"));
    assert.deepEqual([seen[1]!.url, seen[1]!.method, seen[1]!.body], ["https://evil.org/v1/x", "POST", "{}"]);
    assert.deepEqual(ours(seen[1]!.headers), {});
    assert.deepEqual([seen[1]!.headers.get("authorization"), seen[1]!.headers.get("x-own")], [null, "1"]);
  }
});

test("a redirect inside Distill keeps them, also after a way round", async () => {
  const { distill, seen } = make((_, hop) =>
    hop === 3 ? new Response("ok") : new Response(null, { status: 308, headers: { Location: hop === 1 ? "https://x.org/" : `${URL_}/v1/b` } }),
  );
  const request = new Request(`${distill.baseURL}/a`, { method: "POST", body: "{}" });
  await distill.run("t", { user: "asha", private: true }, () => distill.fetch(request));
  assert.deepEqual(seen.map(({ headers }) => headers.get("x-distill-capture")), ["off", null, "off"]);
  assert.deepEqual(seen.map(({ body }) => body), ["{}", "{}", "{}"]);
});

test("a Request that became a GET on its way has no body from then on", async () => {
  const { distill, seen } = make((_, hop) => (hop === 3 ? new Response("ok") : new Response(null, { status: hop === 1 ? 303 : 307, headers: { Location: "/v1/b" } })));
  await distill.run("t", () => distill.fetch(new Request(`${distill.baseURL}/a`, { method: "POST", body: "{}" })));
  assert.deepEqual(seen.map(({ method, body }) => [method, body]), [["POST", "{}"], ["GET", null], ["GET", null]]);
});

test("a redirect is followed as fetch does it", async () => {
  // the same calls through fetch itself and through a run, over real sockets
  const target = await fakeServer();
  const way = await fakeServer();
  const distill = new Distill(way.url, "dk");
  const stream = () => new ReadableStream({ start: (c) => (c.enqueue(new TextEncoder().encode("{}")), c.close()) });
  for (const status of [301, 302, 303, 307, 308]) {
    for (const how of [
      { method: "GET" }, { method: "POST", body: "{}" }, { method: "PUT", body: "{}" }, { method: "HEAD" },
      { method: "POST", body: "{}", redirect: "manual" }, { method: "POST", body: "{}", redirect: "error" },
      { method: "POST", body: stream, duplex: "half" }, { method: "POST", body: () => Readable.from([Buffer.from("{}")]), duplex: "half" },
    ]) {
      Object.assign(way.answer, { status, headers: { Location: `${target.url}/v1/there?x=1` } });
      const once = async (fetch: typeof globalThis.fetch) => {
        const init = { ...how, headers: { Authorization: "Bearer dk", "Content-Type": "application/json" } };
        const body = typeof how.body === "function" ? { body: how.body() } : {};
        const got = await fetch(`${distill.baseURL}/x`, { ...init, ...body } as RequestInit).then(
          async (r) => [r.status, r.url, await r.text()],
          (e: Error) => [e.name],
        );
        const there = target.asked.splice(0).map(({ method, path, body, headers }) =>
          [method, path, body, headers["content-type"], headers.authorization, headers["content-length"]]);
        return { got, there };
      };
      const plain = await once(fetch);
      assert.deepEqual(await distill.run("t", { user: "asha" }, () => once(distill.fetch)), plain, `${status} ${JSON.stringify(how)}`);
    }
  }
  Object.assign(way.answer, { status: 307, headers: { Location: "/v1/again" } });
  way.asked.length = 0;
  await assert.rejects(distill.run("t", () => distill.fetch(`${distill.baseURL}/x`)), TypeError);
  assert.equal(way.asked.length, 21);
  for (const bad of ["file:///etc/passwd", "data:text/plain,hi", "http://"]) {
    Object.assign(way.answer, { headers: { Location: bad } });
    await assert.rejects(distill.run("t", () => distill.fetch(`${distill.baseURL}/x`)), TypeError);
  }
  target.close();
  way.close();
});

test("in a private run nothing asks to be kept", async () => {
  const server = await fakeServer();
  const distill = new Distill(server.url, "dk");
  const other = make();
  const who = { user: "u", conversation: "c", sources: [] };
  const url = `${distill.baseURL}/chat/completions`;
  const id = await distill.run("secret", { ...who, private: true }, async (run) => {
    await distill.fetch(url);
    await distill.fetch(url, { headers: { "X-Distill-Run": "x", "X-Distill-Capture": "content" } });
    await distill.run("inside", who, async (inner) => {
      await distill.fetch(url);
      inner.outcome({ success: true });
    });
    await other.distill.fetch(`${URL_}/v1/models`); // another app of the same program
    run.outcome({ success: true });
    assert.equal(run.headers["X-Distill-Capture"], "off");
    return run.id;
  });
  distill.outcome(id, { thumbs: "up" }); // from the id alone, a day later
  await distill.flush();
  assert.deepEqual(server.asked.map(({ headers }) => headers["x-distill-capture"]), ["off", "off", "off"]);
  assert.deepEqual(ours(other.seen[0]!.headers), { "x-distill-capture": "off" });
  server.close();
});

test("what a call says of itself stands, and the run adds the rest", async (t) => {
  const server = await fakeServer();
  t.after(server.close);
  const distill = new Distill(server.url, "dk");
  const say = (headers: Record<string, string>) => distill.fetch(`${distill.baseURL}/chat/completions`, { method: "POST", headers });
  const id = await distill.run("support", { user: "u", conversation: "c", sources: [] }, async (run) => {
    await say({ "X-Distill-Task": "rewrite" });
    await say({ "x-distill-capture": "off" });
    return run.id;
  });
  await distill.run("t", { private: true }, () => say({ "X-Distill-Capture": "content" }));
  const said = server.asked.map(({ headers }) => ["task", "run", "capture"].map((name) => headers[`x-distill-${name}`]));
  assert.deepEqual(said.slice(0, 2), [["rewrite", id, "content"], ["support", id, "off"]]);
  assert.equal(said[2]![2], "off");
});

test("two Distills with the same address and key are the same one", async () => {
  const server = await fakeServer();
  const [one, same, otherKey] = [["", "dk"], ["/v1/", "dk"], ["", "dk2"]].map(([end, key]) => new Distill(`${server.url}${end}`, key!)) as [Distill, Distill, Distill];
  const id = await one.run("t", { user: "u" }, async (run) => {
    for (const distill of [one, same, otherKey]) await distill.fetch(`${distill.baseURL}/x`);
    return run.id;
  });
  assert.deepEqual(server.asked.map(({ headers }) => headers["x-distill-run"]), [id, id, undefined]);
  server.close();
});

test("text is only offered when it can be found again", () => {
  const { distill, warned } = make();
  const capture = (who: object) => distill.run("t", who, (run) => run.headers["X-Distill-Capture"]);
  const whole = { user: "u", conversation: "c", sources: ["d"] };
  for (const good of [{}, { sources: [] }, { sources: "d" }, { sources: new Set(["d"]) }, { user: 0 }, { user: 7n }]) {
    assert.equal(capture({ ...whole, ...good }), "content");
  }
  assert.deepEqual(warned, []);
  class ObjectId { toString() { return "65a1"; } } // as MongoDB has it
  for (const oid of [{ toString: () => "65a1" }, new ObjectId()]) {
    assert.equal(distill.run("t", { user: oid as never }, (run) => run.headers["X-Distill-User"]), "65a1");
  }
  for (const bad of [
    { user: undefined }, { conversation: null }, { sources: undefined }, { user: " " },
  ]) {
    assert.equal(capture({ ...whole, ...bad }), undefined, JSON.stringify(bad));
  }
  // a document that nobody can name: not even an app that keeps more than its calls ask for keeps its text
  for (const sources of [[""], ["d", null], ["none"], "none", ""]) { // "none" is the word for no documents at all
    assert.equal(capture({ ...whole, sources }), "metadata", JSON.stringify(sources));
  }
  assert.deepEqual(warned, []);
  class Person { name = "Asha"; }
  const number = "a number that isn't whole, or too long to be exact";
  for (const [bad, why] of [
    [{ user: Promise.resolve("Asha") }, "user: Promise"], [{ user: { id: "Asha" } }, "user: Object"], [{ user: new Person() }, "user: Person"],
    [{ user: ["Asha"] }, "user: Array"], [{ user: Buffer.from("Asha") }, "user: Buffer"], [{ user: new TypeError("Asha") }, "user: TypeError"],
    [{ user: true }, "user: boolean"], [{ user: Symbol("Asha") }, "user: symbol"], [{ user: () => "Asha" }, "user: function"],
    [{ user: NaN }, `user: ${number}`], [{ user: 1.5 }, `user: ${number}`], [{ user: 2 ** 53 }, `user: ${number}`],
    [{ user: Object.create(null) }, "user: object"], [{ conversation: new Map([["Asha", 1]]) }, "conversation: Map"],
    [{ sources: [{ id: "Asha" }] }, "sources: Object"], [{ sources: ["d", ["Asha"]] }, "sources: Array"], [{ sources: 1.5 }, `sources: ${number}`],
    [{ sources: Array.from({ length: 5000 }, (_, n) => `document-${n}`) }, ""], [{ user: "é".repeat(700) }, ""],
  ] as [object, string][]) {
    const headers = distill.run("t", { ...whole, ...bad } as object, (run) => run.headers);
    assert.deepEqual([Object.keys(headers), headers["X-Distill-Capture"]], [["X-Distill-Run", "X-Distill-Task", "X-Distill-Capture"], "metadata"], why);
    const what = why ? `include something that is no id (${why})` : "are too long to send";
    assert.deepEqual(warned.splice(0), [`distill: the ids of a run ${what}, so from here on the server keeps no text of it`]); // and not whose
  }
  const broken = { get user() { throw new Error("the database is gone"); } };
  assert.equal(distill.run("t", broken as object, () => 7), 7); // the app's work goes on
  assert.equal(warned.splice(0).length, 1);
  assert.equal(distill.run("t", { sources: [] }, (run) => run.headers["X-Distill-Sources"]), "none");
  const unsure = { get private() { throw new Error("the database is gone"); } };
  assert.equal(distill.run("t", unsure as object, (run) => run.private), true); // then nothing is kept
});

test("a task that can't be read costs the run its name, and nothing else", () => {
  const { distill, warned } = make();
  class Task { toString(): string { throw new Error("Asha"); } }
  const refuses = new Proxy({}, { get() { throw new Error("Asha"); } });
  for (const [task, kind] of [[new Task(), "Task"], [Object.create(null), "object"], [refuses, "object"]]) {
    const { "X-Distill-Run": _, ...headers } = distill.run(task, { user: "u", conversation: "c", sources: ["d"] }, (run) => run.headers);
    assert.deepEqual(headers, { "X-Distill-User": "u", "X-Distill-Conversation": "c", "X-Distill-Sources": "d", "X-Distill-Capture": "content" });
    assert.deepEqual(warned.splice(0), [`distill: the task of a run can't be read (${kind}), so it has none`]);
  }
  // each has its own warning when both are wrong
  assert.deepEqual(Object.keys(distill.run(new Task() as never, { user: true as never }, (run) => run.headers)), ["X-Distill-Run", "X-Distill-Capture"]);
  assert.equal(warned.length, 2);
});

test("no name can break the app's call", async () => {
  const server = await fakeServer();
  const distill = new Distill(server.url, "dk", { warn: () => {} });
  const tasks = ["Größe\n prüfen ", "x".repeat(5000), "", `${"x".repeat(99)} y`, "a\r\nX-Evil: 1", "😀".repeat(200), undefined, null];
  for (const task of tasks) {
    const user = "\ud83d\r\nX-Evil: 1";
    const status = await distill.run(task as string, { user }, async () => (await distill.fetch(`${distill.baseURL}/x`)).status);
    assert.equal(status, 200);
  }
  for (const { headers } of server.asked) assert.equal(headers["x-evil"], undefined);
  assert.equal(server.asked[3]!.headers["x-distill-task"], "x".repeat(99));
  server.close();
});

test("when the SDK itself fails, the app's call goes out as it was", async (t) => {
  const { distill, seen, warned } = make();
  t.mock.method(globalThis, "Headers", function () { throw new RangeError("dk_secret"); });
  const init = { method: "POST", body: "{}" };
  await distill.run("t", () => distill.fetch(`${distill.baseURL}/x`, init));
  t.mock.restoreAll();
  assert.equal(seen[0]!.init, init);
  assert.deepEqual(warned, ["distill: a call does not say which run it belongs to (RangeError)"]);
});

test("an answer is handed over untouched, and a broken one is the app's to see", async () => {
  const answer = new Response(new ReadableStream({ start() {} })); // one that never ends
  const { distill } = make(() => answer);
  await distill.run("t", async () => assert.equal(await distill.fetch(`${distill.baseURL}/x`), answer));
  assert.equal(answer.bodyUsed, false);
  const mine = new Error("no network");
  const broken = make(() => { throw mine; });
  await assert.rejects(broken.distill.run("t", () => broken.distill.fetch(`${URL_}/v1/x`)), mine);
  assert.equal(broken.seen.length, 1); // and not asked a second time: that would cost twice
});

test("an app that stops a call stops it", async () => {
  const server = await fakeServer({ takesMs: 500 });
  const distill = new Distill(server.url, "dk");
  const signal = AbortSignal.timeout(50);
  await assert.rejects(distill.run("t", () => distill.fetch(`${distill.baseURL}/x`, { signal })), { name: "TimeoutError" });
  server.close();
});

test("it takes an address and a key, and says so when it gets something else", () => {
  assert.equal(new Distill("https://x.org/distill/v1/", "dk").baseURL, "https://x.org/distill/v1");
  for (const [url, key] of [[undefined, "dk"], ["dk_secret", URL_], ["file:///x", "dk"], [URL_, undefined], [URL_, ""]]) {
    assert.throws(
      () => new Distill(url as string, key as string),
      (e: Error) => e instanceof TypeError && e.message.startsWith("Distill needs") && !e.message.includes("dk_secret"),
    );
  }
});
