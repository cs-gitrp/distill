/** Documents that are found during a run: every call whose text is kept can be found by each of them. */

import assert from "node:assert/strict";
import { test } from "node:test";
import { Distill, type Run } from "distill-sdk";
import { fakeServer, realGateway } from "./helpers.js";

const WHO = { user: "asha", conversation: "c" };
const body = JSON.stringify({ model: "big", messages: [{ role: "user", content: "hi" }] });

/** The documents that a call names now, and what it wants to be kept. */
const said = ({ headers }: Run) => [headers["X-Distill-Sources"], headers["X-Distill-Capture"]];

function make() {
  const warned: string[] = [];
  const distill = new Distill("https://distill.example.com", "dk", { warn: (m) => warned.push(m) });
  return { warned, run: (who: object) => distill.run("t", who, (run) => run) };
}

test("a deletion finds every text that was kept, and the calls before have none", async () => {
  const gateway = await realGateway();
  try {
    const distill = new Distill(gateway.url, gateway.key);
    const headers = { Authorization: `Bearer ${gateway.key}` };
    const ask = async () => assert.equal((await distill.fetch(`${distill.baseURL}/chat/completions`, { method: "POST", headers, body })).status, 200);
    const id = await distill.run("support", WHO, async (run) => {
      await ask();
      run.addSources(["prices.pdf"]);
      await ask();
      run.addSources(["Räume, 2.pdf", "prices.pdf"]);
      await ask();
      return run.id;
    });
    const kept = async (calls: number) => (await gateway.stored(id, calls)).calls.map(({ sources, texts }) => [sources?.length ?? 0, texts]).sort();
    assert.deepEqual(await kept(3), [[0, 0], [1, 2], [2, 2]]);
    // the whole run goes with any of its documents: the calls before may have read it already
    assert.equal(await distill.forget({ source: "Räume, 2.pdf" }), 3);
    assert.deepEqual(await kept(0), []);
    assert.equal(await distill.forget({ source: "prices.pdf" }), 0);
  } finally {
    await gateway.close();
  }
});

test("each call names what its run knew when it was made, runs inside and streams too", async (t) => {
  const server = await fakeServer();
  t.after(server.close);
  const distill = new Distill(server.url, "dk");
  const call = () => distill.fetch(`${distill.baseURL}/chat/completions`, { method: "POST", body });
  const asked = () => server.asked.splice(0).map(({ headers }) => [headers["x-distill-sources"], headers["x-distill-capture"]]);
  await distill.run("outer", { ...WHO, sources: ["a"] }, async (outer) => {
    await distill.run("inner", WHO, async (inner) => {
      await call();
      inner.addSources(new Set(["b", 7]));
      outer.addSources("cd"); // one id, and not its letters
      await call();
    });
    await call();
  });
  assert.deepEqual(asked(), [[undefined, undefined], ["b,7", "content"], ["a,cd", "content"]]);
  const pieces = distill.run("t", WHO, async function* (run) {
    for (let n = 0; n < 3; n++) {
      await call();
      yield n;
      run.addSources([n]);
    }
  });
  for await (const _ of pieces);
  assert.deepEqual(asked(), [[undefined, undefined], ["0", "content"], ["0,1", "content"]]);
});

test("an empty list says that none was used until now, and a document is named once", () => {
  const { run } = make();
  const one = run(WHO);
  one.addSources([]);
  assert.deepEqual(said(one), ["none", "content"]);
  one.addSources(["a"]);
  one.addSources([]); // another search, which found nothing
  assert.deepEqual(said(one), ["a", "content"]);
  const pages = Array.from({ length: 3_000 }, () => "d");
  const two = run({ ...WHO, sources: pages });
  two.addSources(pages);
  assert.deepEqual(said(two), ["d", "content"]);
});

test("after a document that nobody can name no text is kept", () => {
  const { run, warned } = make();
  for (const odd of [null, undefined, "", "none", ["b", null], ["b", ""], ["none", "b"]]) {
    const one = run({ ...WHO, sources: ["a"] });
    one.addSources(odd as never);
    one.addSources(["c"]); // doesn't make it any better
    assert.match(said(one)[0]!, /^a,.*c$/);
    assert.deepEqual([said(one)[1], one.headers["X-Distill-User"]], ["metadata", "asha"], JSON.stringify(odd));
  }
  assert.deepEqual(warned, []);
});

test("after what is no id the run goes on without any", () => {
  const { run, warned } = make();
  const broken = function* () {
    yield "b";
    throw new Error("asha: the session is closed");
  };
  for (const odd of [{ id: "b" }, ["b", {}], broken(), 1.5, Promise.resolve(["b"]), Array.from({ length: 1000 }, (_, n) => `document-${n}`)]) {
    const one = run({ ...WHO, sources: ["a"] });
    for (const sources of [odd, ["c"], {}]) one.addSources(sources as never);
    assert.deepEqual(one.headers, { "X-Distill-Run": one.id, "X-Distill-Task": "t", "X-Distill-Capture": "metadata" });
    const [why, ...more] = warned.splice(0);
    assert.match(why!, /from here on the server keeps no text/);
    assert.ok(!why!.includes("asha") && !more.length);
  }
  const wrong = run({ user: {}, conversation: "c" }); // what is wrong with the user isn't mended by documents
  wrong.addSources(["a"]);
  assert.deepEqual([...said(wrong), warned.length], [undefined, "metadata", 1]);
});

test("a list that adds some itself while it is read", () => {
  const { run, warned } = make();
  const search = (one: Run, more: unknown) =>
    (function* () {
      yield "a";
      one.addSources(more as never);
      yield "b";
    })();
  const good = run(WHO);
  good.addSources(search(good, ["c"]));
  assert.deepEqual(said(good), ["c,a,b", "content"]);
  const bad = run(WHO);
  bad.addSources(search(bad, {}));
  assert.deepEqual([...said(bad), warned.length], [undefined, "metadata", 1]);
});

test("a private run stays private, and one that is off says nothing", () => {
  const { run } = make();
  const secret = run({ ...WHO, private: true });
  for (const sources of [["a"], [], null, {}]) {
    secret.addSources(sources as never);
    assert.equal(said(secret)[1], "off");
  }
  const off = new Distill(undefined, undefined, { fallback: { baseURL: "https://api.example.com/v1", apiKey: "sk" }, warn: () => {} });
  off.run("t", WHO, (one) => {
    one.addSources(["a"]);
    assert.deepEqual(one.headers, {});
  });
});
