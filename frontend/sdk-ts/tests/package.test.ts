/** What people install: both kinds of module, the types of both, and what a page gets. */

import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test, type TestContext } from "node:test";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";
import { Distill } from "distill-sdk";
import { build } from "esbuild";
import { HERE } from "./helpers.js";

const here = fileURLToPath(HERE);
const require = createRequire(import.meta.url);
const run = (cwd: string, ...command: string[]) => {
  const { status, stdout, stderr } = spawnSync(process.execPath, command, { cwd, encoding: "utf8" });
  assert.equal(status, 0, stdout + stderr);
  return stdout;
};
// npm is a script for a shell on Windows
const npm = (cwd: string, command: string) => execFileSync(`npm ${command}`, { cwd, encoding: "utf8", shell: true });

// without the package's own scripts: they would build it again under the other tests
const pack = (folder: string) => JSON.parse(npm(here, `pack --json --ignore-scripts --pack-destination "${folder}"`))[0];

function folderFor(t: TestContext) {
  const folder = mkdtempSync(join(tmpdir(), "distill-sdk-"));
  t.after(() => rmSync(folder, { recursive: true, force: true }));
  return folder;
}

test("publint and arethetypeswrong find nothing", (t) => {
  const folder = folderFor(t);
  run(here, join(here, "node_modules/publint/src/cli.js"), "--strict", "--pack", "false");
  run(here, join(here, "node_modules/@arethetypeswrong/cli/dist/index.js"), join(folder, pack(folder).filename));
});

test("installed from its file, it works with import and with require, and both know the same run", (t) => {
  const folder = folderFor(t);
  const packed = pack(folder);
  assert.deepEqual(
    packed.files.map(({ path }: { path: string }) => path).filter((path: string) => !/^dist\/(cjs\/)?\w+\.(js|d\.ts)$/.test(path)).sort(),
    ["README.md", "dist/cjs/package.json", "package.json"],
  );
  writeFileSync(join(folder, "package.json"), "{}");
  npm(folder, `install --offline --no-audit --no-fund ./${packed.filename}`);
  writeFileSync(
    join(folder, "both.mjs"),
    `import { createRequire } from "node:module";
    import { Distill } from "distill-sdk";
    const { Distill: Required } = createRequire(import.meta.url)("distill-sdk");
    const seen = [];
    const fetch = async (url, init) => (seen.push(new Headers(init?.headers)), new Response());
    const [a, b] = [Distill, Required].map((D) => new D("https://x.org", "dk", { fetch }));
    await a.run("t", { private: true }, () => b.run("u", () => b.fetch(b.baseURL + "/x")));
    const id = a.run("t", async function* (run) { await b.fetch(b.baseURL + "/x"); yield run.id; });
    for await (const mine of id) console.log(mine === seen[1].get("x-distill-run"));
    console.log(Distill === Required, seen[0].get("x-distill-capture"));`,
  );
  assert.equal(run(folder, "both.mjs"), "true\nfalse off\n");
  const uses = `import { Distill, type Run } from "distill-sdk";
    const fallback = { baseURL: "https://api.x.org/v1", apiKey: "pk" };
    const distill = new Distill("https://x.org", "dk", { fetch, fallback, waitUntil: (sent) => void sent });
    distill.run("t", async function* () { yield 1; }) satisfies AsyncGenerator<number>;
    distill.run("t", { user: 7, sources: new Set(["a"]) }, async (run) => run.id) satisfies Promise<string>;
    distill.run("t", (run: Run) => run.outcome({ thumbs: "up" })) satisfies void;
    distill.fetch satisfies typeof fetch;
    // @ts-expect-error: an id, not the whole user
    distill.run("t", { user: { id: 7 } }, () => {});
    // @ts-expect-error: up or down
    distill.outcome("id", { thumbs: "sideways" });`;
  for (const name of ["a.mts", "b.cts"]) writeFileSync(join(folder, name), uses);
  // with a browser's types and without Node's, and nothing is skipped
  const compilerOptions = { noEmit: true, strict: true, module: "nodenext", target: "es2022", lib: ["es2022", "dom"], types: [], skipLibCheck: false };
  writeFileSync(join(folder, "tsconfig.json"), JSON.stringify({ compilerOptions, files: ["a.mts", "b.cts"] }));
  run(folder, require.resolve("typescript/bin/tsc"));
});

const bundled = async (conditions: string[], platform: "browser" | "neutral" = "neutral") => {
  const stdin = { contents: `export { Distill } from "distill-sdk"`, resolveDir: here };
  const { outputFiles } = await build({ stdin, bundle: true, write: false, minify: true, format: "esm", platform, conditions, external: ["node:async_hooks"] });
  return outputFiles[0]!.text;
};

test("a page or a phone app gets a refusal and nothing else, and a server gets it all, in a few kB", async () => {
  for (const code of [await bundled([], "browser"), await bundled(["browser"]), await bundled(["react-native"])]) {
    assert.ok(code.length < 500);
    const { Distill } = await import(`data:text/javascript,${encodeURIComponent(code)}`);
    assert.throws(() => new Distill("https://x.org", "dk"), /key is a secret/);
  }
  // as Cloudflare's and Vercel's own bundlers ask for it
  for (const conditions of [["workerd", "worker", "browser"], ["edge-light", "browser"], ["node"]]) {
    const code = await bundled(conditions);
    assert.match(code, /from\s*"node:async_hooks"/);
    assert.ok(gzipSync(code).length < 6_500, `${gzipSync(code).length} bytes`);
  }
  assert.equal(JSON.parse(readFileSync(new URL("package.json", HERE), "utf8")).dependencies, undefined);
});

test("a page that got hold of the server's half is refused too", () => {
  const { process } = globalThis;
  Object.assign(globalThis, { window: { document: {} } });
  new Distill("https://x.org", "dk"); // a test of a component, in Node with a made-up page
  try {
    globalThis.process = undefined as never;
    assert.throws(() => new Distill("https://x.org", "dk"), /readable in this page/);
  } finally {
    globalThis.process = process;
    delete (globalThis as { window?: unknown }).window;
  }
});
