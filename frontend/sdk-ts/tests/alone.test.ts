/** A call that belongs to no run is said once in a program, so this file has it for itself and takes nothing of helpers.ts. */

import assert from "node:assert/strict";
import { test } from "node:test";
import { Distill } from "distill-sdk";

const fetch = async () => new Response("ok");
const fallback = { baseURL: "https://api.example.com/v1", apiKey: "sk" };

test("a call outside every run is one warning, and only when it asks a model and doesn't say whose it is", async () => {
  const warned: string[] = [];
  const warn = (message: string) => void warned.push(message);
  const distill = new Distill("https://x.org/distill", "dk", { fetch, warn });
  const post = (path: string, headers = {}) => distill.fetch(`${distill.baseURL}${path}`, { method: "POST", headers });

  const run = distill.run("t", (run) => run);
  await distill.run("t", { private: true }, () => post("/chat/completions"));
  await post("/chat/completions", run.headers);
  for (const name of ["X-Distill-Run", "x-distill-task"]) await post("/chat/completions", { [name]: "by-hand" });
  await post("/chat/completions", { "X-Distill-Capture": "off" });
  await distill.fetch(`${distill.baseURL}/models`);
  for (const path of ["/forget", "/runs/r/outcome", "/ingest/jsonl"]) await post(path);
  await distill.fetch("https://api.example.com/v1/chat/completions", { method: "POST" });
  assert.deepEqual(warned, []);
  const off = new Distill(undefined, undefined, { fallback, fetch, warn });
  await off.fetch(`${off.baseURL}/chat/completions`, { method: "POST" });
  assert.equal(warned.splice(0).length, 1); // that it is off

  const raises = new Distill("https://x.org", "dk", { fetch, warn: (message) => { warn(message); throw new Error("mine"); } });
  const request = new Request(`${raises.baseURL}/responses`, { method: "post", body: "{}" });
  assert.equal(await (await raises.fetch(request)).text(), "ok"); // also when the app's logger is broken
  await post("/chat/completions");
  assert.equal(warned.length, 1);
  assert.match(warned[0]!, /^distill: a call belongs to no run\. .*private.*run\.headers/);
});
