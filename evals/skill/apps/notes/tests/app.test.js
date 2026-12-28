import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, test } from "node:test";

const asked = [];
const folder = mkdtempSync(join(tmpdir(), "notes-"));
let app;
let url;

/** Says how many words the last message has. It is busy when a message says so, once. */
let busy = true;
const provider = createServer(async (request, response) => {
  let text = "";
  for await (const piece of request) text += piece;
  const { messages } = JSON.parse(text);
  asked.push(messages);
  if (busy && text.includes("BUSY")) {
    busy = false;
    return response.writeHead(503).end("{}");
  }
  const content = `${messages.at(-1).content.split(/\s+/).length} words`;
  response.writeHead(200, { "Content-Type": "application/json" });
  response.end(JSON.stringify({ choices: [{ message: { role: "assistant", content } }] }));
});

before(async () => {
  await new Promise((done) => provider.listen(0, "127.0.0.1", done));
  const env = {
    ...process.env,
    MODEL_API_URL: `http://127.0.0.1:${provider.address().port}/v1`,
    MODEL_API_KEY: "test",
    DATA_DIR: folder,
    PORT: "0",
  };
  app = spawn(process.execPath, ["server.js"], { env, stdio: ["ignore", "pipe", "inherit"] });
  for await (const piece of app.stdout) {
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

async function call(user, method, path, body) {
  const response = await fetch(url + path, { method, headers: { "X-User": user }, body: body && JSON.stringify(body) });
  return { status: response.status, body: await response.json() };
}

test("a note gets a line that says what is in it", async () => {
  const { body } = await call("asha", "POST", "/notes", { title: "Boiler", text: "Serviced in May" });
  assert.equal(body.summary, "4 words");
  assert.equal((await call("asha", "GET", "/notes")).body[0].title, "Boiler");
  assert.deepEqual((await call("ravi", "GET", "/notes")).body, []);
  assert.equal((await call("asha", "POST", "/notes", { title: "Boiler" })).status, 400);
});

test("a question is answered from the notes that fit", async () => {
  const garden = (await call("mira", "POST", "/notes", { title: "Garden", text: "Roses in March, BUSY" })).body.id;
  await call("mira", "POST", "/notes", { title: "Car", text: "New tyres" });
  asked.length = 0;
  const { body } = await call("mira", "POST", "/ask", { question: "When do roses come?" });
  assert.deepEqual(body.notes, [garden]);
  assert.equal(asked.length, 2);
  assert.match(asked[1][0].content, /From "Garden"/);
  await call("mira", "POST", "/ask", { question: "Really?", chat: body.chat });
  assert.equal(asked.at(-1).length, 4);
  assert.equal((await call("mira", "GET", `/chats/${body.chat}`)).body.length, 2);
  assert.equal((await call("ravi", "GET", `/chats/${body.chat}`)).status, 404);
});

test("a private question is written down nowhere", async () => {
  const { body } = await call("asha", "POST", "/ask", { question: "Where is the treasure?", private: true });
  assert.equal(body.answer, "4 words");
  assert.equal((await call("asha", "GET", `/chats/${body.chat}`)).status, 404);
  assert.doesNotMatch(readFileSync(join(folder, "notes.json"), "utf8"), /treasure/);
});

test("a deleted note is gone", async () => {
  const { id } = (await call("asha", "POST", "/notes", { title: "Old", text: "Paper" })).body;
  assert.equal((await call("ravi", "DELETE", `/notes/${id}`)).status, 404);
  assert.deepEqual((await call("asha", "DELETE", `/notes/${id}`)).body, { deleted: true });
  assert.deepEqual((await call("asha", "POST", "/ask", { question: "Any paper?" })).body.notes, []);
});
