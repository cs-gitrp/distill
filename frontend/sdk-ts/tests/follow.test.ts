/** What a run gives back and somebody else goes through later: its calls are the run's, and nobody notices anything. */

import assert from "node:assert/strict";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { Readable } from "node:stream";
import { test } from "node:test";
import { Distill, type Run } from "distill-sdk";
import { fakeServer, until } from "./helpers.js";

const PRIVATE = { user: "u", conversation: "c", sources: [], private: true };

/** Makes a call with every step it takes, one before each piece, and one when it is over, however that happens. */
async function setup() {
  const server = await fakeServer();
  const warned: string[] = [];
  const distill = new Distill(server.url, "dk", { warn: (m) => warned.push(m) });
  const call = (what: string) => distill.fetch(`${distill.baseURL}/${what}`).then((response) => response.text());
  const pieces = async function* (many = 3): AsyncGenerator<string, string, string | undefined> {
    try {
      for (let n = 0; n < many; n++) {
        await call(`piece-${n}`);
        yield `${n} `;
      }
      return "end";
    } finally {
      await call("over");
    }
  };
  const bytes = () => ReadableStream.from(pieces()).pipeThrough(new TextEncoderStream());
  /** What was asked since the last time, when all of it belongs to that private run. */
  const asked = (run: Run) =>
    server.asked.splice(0).map(({ path, headers }) => {
      assert.deepEqual([headers["x-distill-run"], headers["x-distill-capture"]], [run.id, "off"], path);
      return path.replace("/v1/", "");
    });
  return { server, distill, warned, pieces, bytes, asked };
}

const ALL = ["piece-0", "piece-1", "piece-2", "over"];

test("a generator that somebody else goes through, whichever way it ends", async () => {
  const { server, distill, warned, pieces, asked } = await setup();
  let run!: Run;
  let made!: ReturnType<typeof pieces>;
  const start = () => distill.run("chat", PRIVATE, (r) => ((run = r), (made = pieces())));

  assert.equal(start(), made); // the same object, and nothing to see on it
  assert.deepEqual([Object.keys(made), String(made)], [[], "[object AsyncGenerator]"]);
  let all = "";
  for await (const piece of made) all += piece;
  assert.deepEqual([all, asked(run)], ["0 1 2 ", ALL]);

  for await (const _ of start()) break;
  assert.deepEqual(asked(run), ["piece-0", "over"]);

  const mine = new Error("mine");
  await start().next();
  await assert.rejects(made.throw(mine), mine);
  assert.deepEqual(asked(run), ["piece-0", "over"]);

  await start().return("never begun");
  assert.deepEqual(asked(run), []);

  assert.deepEqual(await Promise.all([start().next(), made.next(), made.next(), made.next()]).then((r) => r.at(-1)), { done: true, value: "end" });
  assert.deepEqual(asked(run), ALL);

  // inside another run, which is not the one that made it
  await distill.run("other", async () => { for await (const _ of start()); });
  assert.deepEqual(asked(run), ALL);

  // one that isn't async, and one that only comes after a while
  const calls = distill.run("chat", PRIVATE, function* (r) {
    run = r;
    yield distill.fetch(`${distill.baseURL}/a`);
    yield distill.fetch(`${distill.baseURL}/b`);
  });
  await Promise.all(calls);
  assert.deepEqual(asked(run).sort(), ["a", "b"]);
  const later = distill.run("chat", PRIVATE, async (r) => ((run = r), { pieces: 0 }, pieces()));
  for await (const _ of await later);
  assert.deepEqual(asked(run), ALL);
  assert.deepEqual(warned, []);
  server.close();
});

test("a stream, and an answer made of one", async () => {
  const { server, distill, pieces, bytes, asked } = await setup();
  let run!: Run;
  const ways: [string, (run: Run) => ReadableStream | Response | Promise<Response>][] = [
    ["from a generator", () => ReadableStream.from(pieces())],
    ["an answer from a generator", () => new Response(bytes())],
    ["an answer that takes a while", async () => new Response(bytes())],
  ];
  for (const [name, way] of ways) {
    const made = await distill.run("chat", PRIVATE, (r) => ((run = r), way(r)));
    assert.equal(await new Response(made instanceof Response ? made.body : made.pipeThrough(new TextEncoderStream())).text(), "0 1 2 ", name);
    assert.deepEqual(asked(run), ALL, name);
  }
  const start = () => distill.run("chat", PRIVATE, (r) => ((run = r), new Response(bytes())));
  // stopped in the middle, and by a reader who is not in the run
  const straight = distill.run("chat", PRIVATE, (r) => ((run = r), ReadableStream.from(pieces()))).getReader();
  await straight.read();
  await straight.cancel();
  assert.deepEqual(asked(run), ["piece-0", "over"]);
  const cut = start().body!.getReader();
  await cut.read();
  await cut.cancel();
  await until(() => server.asked, (all) => all.at(-1)!.path === "/v1/over"); // a pipe reads ahead, and passes it on later
  assert.ok(asked(run).length <= 3);
  for (const [name, use] of [
    ["text", (made) => made.text()],
    ["tee", (made) => Promise.all(made.body!.tee().map((half) => new Response(half).text())).then(([a, b]) => (assert.equal(a, b), a!))],
    ["clone", (made) => Promise.all([made.clone().text(), made.text()]).then(([a]) => a)],
    ["a stream of Node", async (made) => Buffer.concat(await Readable.fromWeb(made.body as never).toArray()).toString()],
  ] as [string, (made: Response) => Promise<string>][]) {
    assert.equal(await use(start()), "0 1 2 ", name);
    assert.deepEqual(asked(run), ALL, name);
  }
  server.close();
});

test("whoever reads a followed answer sees what they would see without a run", async () => {
  const { server, distill, bytes } = await setup();
  const headers = new Headers({ "Content-Type": "text/event-stream", "X-Own": "1" });
  headers.append("Set-Cookie", "a=1; Path=/");
  headers.append("Set-Cookie", "b=2; Path=/");
  const plain = () => new Response(bytes(), { status: 207, statusText: "So so", headers });
  const web = createServer(async (request, response) => {
    const made = request.url === "/run" ? distill.run("chat", PRIVATE, plain) : plain();
    response.writeHead(made.status, made.statusText, [...made.headers].flat());
    await made.body!.pipeTo(new WritableStream({ write: (part) => void response.write(part), close: () => void response.end() }));
  });
  await new Promise<void>((ready) => web.listen(0, "127.0.0.1", ready));
  const see = async (path: string) => {
    const response = await fetch(`http://127.0.0.1:${(web.address() as AddressInfo).port}${path}`);
    const seen = [...response.headers].filter(([name]) => name !== "date");
    return [response.status, response.statusText, seen, response.headers.getSetCookie(), await response.text()];
  };
  assert.deepEqual(await see("/run"), await see("/plain"));
  web.closeAllConnections();
  web.close();
  server.close();
});

test("cancelling, back-pressure and errors go through to the source", async () => {
  const { distill } = await setup();
  const mine = new Error("mine");
  const source = (highWaterMark: number, fails = false) => {
    const seen: unknown[] = [];
    const stream = new ReadableStream(
      {
        pull(to) {
          seen.push("pull");
          if (fails && seen.length > 1) throw mine;
          to.enqueue("x");
        },
        cancel: (why) => void seen.push(why),
      },
      { highWaterMark },
    );
    return { seen, stream };
  };
  const settled = () => new Promise((go) => setTimeout(go, 5));
  for (const mark of [0, 1, 3]) {
    const [a, b] = [source(mark), source(mark)];
    const both = [a.stream, distill.run("t", () => b.stream)];
    await settled();
    assert.deepEqual(b.seen, a.seen); // nobody reads it yet
    for (const stream of both) {
      const reader = stream.getReader();
      await reader.read();
      await settled();
      await reader.cancel("enough");
    }
    assert.deepEqual([b.seen, b.seen.at(-1)], [a.seen, "enough"]);
  }
  const reader = distill.run("t", () => source(0, true).stream).getReader();
  await reader.read();
  await assert.rejects(reader.read(), mine);
  await assert.rejects(reader.closed, mine);
  await distill.run("t", () => source(0).stream).cancel(); // before anybody read it
  distill.run("t", () => source(0).stream); // and one that nobody ever reads
});

test("everything else is handed over as it is", async () => {
  const { server, distill, warned } = await setup();
  class Own extends Response {}
  class Lazy<T> extends Promise<T> {}
  const locked = new ReadableStream();
  locked.getReader();
  const things: unknown[] = [
    undefined, null, 0, "next", Symbol("next"), () => {}, { next: 1 }, { stream: new ReadableStream() }, [new ReadableStream()],
    Response.json({ a: 1 }), new Response("text"), new Response(null, { status: 204 }), Response.error(), Response.redirect("https://x.org", 302),
    new Own(new ReadableStream()), Object.assign(new Response(new ReadableStream()), { cookies: {} }), locked, new Blob(["x"]).stream(),
    await distill.fetch(`${distill.baseURL}/x`), new Lazy(() => {}), Object.assign(new Promise(() => {}), { json() {} }), { then() {} },
  ];
  for (const thing of things) assert.equal(distill.run("t", () => thing), thing);
  const used = new Response(new ReadableStream({ start: (to) => to.close() }));
  await used.text();
  assert.equal(distill.run("t", () => used), used);
  const later = Response.json({ a: 1 });
  assert.equal(await distill.run("t", async () => later), later);
  assert.equal(later.bodyUsed || later.body!.locked, false);
  assert.deepEqual(warned, []);
  const frozen = Object.freeze({ next: () => ({ done: true, value: 1 }) });
  assert.equal(distill.run("t", () => frozen), frozen);
  assert.match(warned.pop()!, /^distill: a run can't follow what its work gave back.*\(TypeError\)$/);
  server.close();
});
