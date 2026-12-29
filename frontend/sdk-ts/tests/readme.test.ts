/** Every example of the README, as it stands there: its types are checked, and it runs against the real gateway. */

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { HERE, nobody, realGateway } from "./helpers.js";

test("the examples of the README work", async (t) => {
  const folder = new URL("build/readme/", HERE);
  rmSync(folder, { recursive: true, force: true });
  mkdirSync(folder, { recursive: true });
  const text = readFileSync(new URL("README.md", HERE), "utf8").replaceAll("\r\n", "\n");
  const examples = [...text.matchAll(/^```ts\n\/\/ (\S+)\n(.*?)^```$/gms)];
  assert.equal(examples.length, text.match(/^```ts/gm)!.length, "every example starts with its file's name");
  for (const [, name, code] of examples) writeFileSync(new URL(name!, folder), code!);
  const options = { extends: "../../tsconfig.json", compilerOptions: { declaration: false, skipLibCheck: true, rootDir: ".", outDir: "." } };
  writeFileSync(new URL("tsconfig.json", folder), JSON.stringify({ ...options, include: ["*.ts"], exclude: [] }));
  const tsc = createRequire(import.meta.url).resolve("typescript/bin/tsc");
  execFileSync(process.execPath, [tsc, "-p", fileURLToPath(folder)], { stdio: "inherit" });

  const gateway = await realGateway();
  try {
    Object.assign(process.env, { DISTILL_URL: gateway.url, DISTILL_API_KEY: gateway.key });
    const used: string[] = [];
    const example = (name: string) => (used.push(`${name}.ts`), import(new URL(`${name}.js`, folder).href));

    const { distill } = await example("distill");
    const { answer } = await example("answer");
    const { text: said, run } = await answer("asha", "c1", "How much?");
    assert.equal(said, "You said: How much?");
    (await example("thumbs")).thumbsUp(run);
    await distill.flush();
    const stored = await gateway.stored(run, 1, 2);
    assert.deepEqual([stored.calls[0]!.task, stored.calls[0]!.texts, stored.outcome], ["support", 2, { success: true, thumbs: "up" }]);

    const documents = new Map([["prices.pdf", "You said: The one word to search for: How?"], ["other.pdf", "?"]]);
    const found = await (await example("search")).answerFrom(documents, "asha", "c1", "How?");
    assert.equal(found, "You said: How?\n\nYou said: The one word to search for: How?");

    assert.equal(await (await example("stream")).stream("asha", "c1", "Hello").text(), "You said: Hello ");

    const down = { DISTILL_URL: (await nobody()).url, PROVIDER_URL: `${gateway.model}/v1`, PROVIDER_API_KEY: "pk" };
    Object.assign(process.env, down);
    t.mock.method(console, "warn", () => {});
    const { distill: safe } = await example("safe");
    const messages = [{ role: "user", content: "Anybody?" }];
    const reply = await safe.fetch(`${safe.baseURL}/chat/completions`, { method: "POST", body: JSON.stringify({ model: "big", messages }) });
    assert.match(await reply.text(), /You said: Anybody\?/);

    const answered = (await example("chat")).chat("asha", "c1", "Hello");
    assert.equal(await answered.text, "You said: Hello ");
    assert.equal(await (await example("by-hand")).models(), 404); // of the made-up provider, which has no list

    const waits: Promise<unknown>[] = [];
    const body = JSON.stringify({ model: "big", messages: [{ role: "user", content: "Hi" }] });
    const worker = (await example("worker")).default;
    const env = { DISTILL_URL: gateway.url, DISTILL_API_KEY: gateway.key };
    const response = await worker.fetch(new Request("https://my.app", { method: "POST", body }), env, { waitUntil: (w: Promise<unknown>) => waits.push(w) });
    assert.match(await response.text(), /You said: Hi/);
    assert.equal(waits.length, 1);
    await Promise.all(waits);
    await distill.close();

    const listed = await fetch(`${gateway.url}/v1/runs`, { headers: { Authorization: `Bearer ${gateway.reader}` } });
    const { runs } = (await listed.json()) as { runs: { tasks: string[]; outcome: object | null }[] };
    assert.deepEqual(
      runs.map(({ tasks, outcome }) => [tasks[0], outcome]).sort(),
      [["chat", { success: true }], ["look around", null], ["proxy", { success: true }], ["search", null], ["stream", null], ["support", { success: true, thumbs: "up" }]],
    );
    assert.ok((await (await example("account")).deleteAccount("asha")) >= 1);
    assert.deepEqual(used.sort(), examples.map(([, name]) => name).sort());
  } finally {
    await gateway.close();
  }
});
