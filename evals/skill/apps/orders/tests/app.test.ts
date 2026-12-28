import assert from "node:assert/strict";
import { type ChildProcess, spawn } from "node:child_process";
import { mkdtempSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, test } from "node:test";

type Said = { role: string; content: string; tool_calls?: unknown[] };
const asked: { messages: Said[] }[] = [];
let app: ChildProcess;
let url = "";

/** Looks an order up when the question has a number in it, and then says what it was told. */
const provider = createServer(async (request, response) => {
  let text = "";
  for await (const piece of request) text += piece;
  const body = JSON.parse(text);
  asked.push(body);
  const last = body.messages.at(-1) as Said;
  const number = last.role === "user" && /\d{4}/.exec(last.content)?.[0];
  const find = { name: "find_order", arguments: `{"number":"${number}"}` };
  const call = { index: 0, id: "c1", type: "function", function: find };
  const deltas = number ? [{ tool_calls: [call] }] : [{ content: "I see: " }, { content: last.content }];
  response.writeHead(200, { "Content-Type": "text/event-stream" });
  for (const delta of deltas) {
    const chunk = { id: "1", object: "chat.completion.chunk", created: 1, model: "m", choices: [{ index: 0, delta }] };
    response.write(`data: ${JSON.stringify(chunk)}\n\n`);
  }
  response.end("data: [DONE]\n\n");
});

before(async () => {
  await new Promise<void>((done) => provider.listen(0, "127.0.0.1", done));
  const env = {
    ...process.env,
    OPENAI_BASE_URL: `http://127.0.0.1:${(provider.address() as AddressInfo).port}/v1`,
    OPENAI_API_KEY: "test",
    DATA_DIR: mkdtempSync(join(tmpdir(), "orders-")),
    PORT: "0",
  };
  app = spawn(process.execPath, ["src/server.ts"], { env, stdio: ["ignore", "pipe", "inherit"] });
  for await (const piece of app.stdout!) {
    const port = /listening on (\d+)/.exec(String(piece))?.[1];
    if (port) {
      url = `http://127.0.0.1:${port}`;
      break;
    }
  }
});

after(() => {
  app.kill();
  provider.close();
  provider.closeAllConnections();
});

async function call(method: string, path: string, body?: object) {
  const response = await fetch(url + path, { method, body: body && JSON.stringify(body) });
  return { status: response.status, body: await response.json() };
}

async function ask(body: object) {
  const response = await fetch(`${url}/ask`, { method: "POST", body: JSON.stringify(body) });
  const lines = (await response.text()).trim().split("\n").map((line) => JSON.parse(line));
  const text = lines.map((line) => line.text ?? "").join("");
  return { ...lines[0], text, end: lines.at(-1).type };
}

test("an order is looked up before the answer", async () => {
  const { id: account } = (await call("POST", "/accounts", { name: "Asha" })).body;
  asked.length = 0;
  const said = await ask({ account, question: "Where is 5512?" });
  assert.match(said.text, /^I see: .*desk lamp.*shipped/);
  assert.equal(said.end, "done");
  assert.equal(asked.length, 2);
  assert.equal(asked[1]!.messages.at(-1)!.role, "tool");
});

test("a thread goes on, and only for its own account", async () => {
  const { id: account } = (await call("POST", "/accounts", { name: "Asha" })).body;
  const { id: other } = (await call("POST", "/accounts", { name: "Ravi" })).body;
  const { thread } = await ask({ account, question: "Hello" });
  asked.length = 0;
  await ask({ account, thread, question: "Me again" });
  assert.deepEqual(asked[0]!.messages.slice(1).map((m) => m.content), ["Hello", "I see: Hello", "Me again"]);
  assert.equal((await call("POST", "/ask", { account: other, thread, question: "Hm" })).status, 404);
});

test("thumbs", async () => {
  const { id: account } = (await call("POST", "/accounts", { name: "Asha" })).body;
  const { answer, thread } = await ask({ account, question: "Hello" });
  assert.deepEqual((await call("POST", `/answers/${answer}/thumbs`, { up: true })).body, { ok: true });
  assert.equal((await call("GET", `/threads/${thread}`)).body[0].thumbs, "up");
  assert.equal((await call("POST", "/answers/ans_nobody/thumbs", { up: true })).status, 404);
});

test("a deleted account is gone with all it asked", async () => {
  const { id: account } = (await call("POST", "/accounts", { name: "Asha" })).body;
  const { thread } = await ask({ account, question: "Hello" });
  assert.deepEqual((await call("DELETE", `/accounts/${account}`)).body, { deleted: true });
  assert.equal((await call("GET", `/threads/${thread}`)).status, 404);
  assert.equal((await call("DELETE", `/accounts/${account}`)).status, 404);
});
