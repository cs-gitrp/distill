import { spawn } from "node:child_process";
import { createServer, type IncomingHttpHeaders } from "node:http";
import type { AddressInfo } from "node:net";
import { createInterface } from "node:readline";
import type { TestContext } from "node:test";
import { fileURLToPath } from "node:url";
import { Distill } from "distill-sdk";

export const HERE = new URL("../", import.meta.url); // the package's folder, seen from build/

// That a call belongs to no run is said once in a program. Here it has been said, as most tests are about something else
const alone = new Distill("https://x.org", "dk", { fetch: async () => new Response(), warn: () => {} });
await alone.fetch(`${alone.baseURL}/chat/completions`, { method: "POST" });

export interface Asked {
  method: string;
  path: string;
  headers: IncomingHttpHeaders;
  body: string;
}

export interface Answer {
  status?: number;
  takesMs?: number;
  headers?: Record<string, string>;
  body?: string;
}

/** Stands in for Distill, or for the model's provider, and remembers what it was told. */
export async function fakeServer(answer: Answer = {}, at = 0) {
  const asked: Asked[] = [];
  const open: string[] = []; // the paths it is at work on
  const most = { open: 0, forOne: 0 };
  const http = createServer((request, response) => {
    const path = request.url!;
    let body = "";
    open.push(path);
    most.open = Math.max(most.open, open.length);
    most.forOne = Math.max(most.forOne, open.filter((one) => one === path).length);
    response.on("close", () => open.splice(open.indexOf(path), 1));
    request.setEncoding("utf8").on("data", (more) => (body += more));
    request.on("end", () => {
      asked.push({ method: request.method!, path, headers: request.headers, body });
      const reply = () => response.writeHead(answer.status ?? 200, answer.headers).end(answer.body ?? "{}");
      if (answer.takesMs) setTimeout(reply, answer.takesMs).unref();
      else reply();
    });
  });
  await new Promise<void>((ready) => http.listen(at, "127.0.0.1", ready));
  http.unref(); // a test that fails doesn't get to close it
  const { port } = http.address() as AddressInfo;
  const close = () => {
    http.closeAllConnections();
    http.close();
  };
  return { url: `http://127.0.0.1:${port}`, port, asked, most, answer, close };
}

/** An address where nobody is. */
export async function nobody() {
  const server = await fakeServer();
  server.close();
  return server;
}

/** Makes the pauses before another try fifty times shorter, and says how long they would have been. */
export function hurry(t: TestContext): number[] {
  const { setTimeout: real } = globalThis;
  const pauses: number[] = [];
  globalThis.setTimeout = ((then: () => void, ms: number, ...more: []) => {
    if (ms !== 500 && ms !== 2_000) return real(then, ms, ...more);
    pauses.push(ms);
    return real(then, ms / 50);
  }) as never;
  t.after(() => (globalThis.setTimeout = real));
  return pauses;
}

export interface Stored {
  calls: {
    task: string;
    user: string | null;
    conversation: string | null;
    sources: string[] | null;
    status: number;
    streamed: boolean;
    completed: boolean;
    endpoint: string;
    texts: number;
  }[];
  outcome: Record<string, unknown>;
}

/** The real gateway, in a process of its own (server.py). */
export async function realGateway() {
  const { VIRTUAL_ENV: _, ...env } = process.env;
  const python = spawn("uv", ["run", "--no-sync", "python", fileURLToPath(new URL("tests/server.py", HERE))], {
    cwd: fileURLToPath(new URL("../../backend/", HERE)),
    env,
    stdio: ["pipe", "pipe", "inherit"],
  });
  const over = new Promise<void>((done) => python.on("exit", () => done()));
  const first = await Promise.race([
    new Promise<string>((said) => createInterface(python.stdout).once("line", said)),
    over.then(() => Promise.reject(new Error("the gateway did not start: run `uv sync --all-packages` in backend/"))),
  ]);
  const told = JSON.parse(first) as { url: string; key: string; reader: string; model: string };
  const ask = async (path: string, body?: unknown) => {
    const how = body === undefined ? {} : { method: "POST", body: JSON.stringify(body) };
    return (await fetch(`${told.model}/window/${path}`, how)).json();
  };
  return {
    ...told,
    /** What is in the store about a run, once so many calls and outcomes are there, and the texts that follow them. */
    async stored(run: string, calls = 1, outcomes = 0): Promise<Stored> {
      const found = () => ask(`stored?run=${run}`) as Promise<Stored>;
      await until(found, (s) => s.calls.length >= calls && Object.keys(s.outcome).length >= outcomes);
      const health = async () => (await (await fetch(`${told.url}/v1/health`)).json()) as { capture: { waiting: number; texts_waiting: number } };
      await until(health, ({ capture }) => capture.waiting + capture.texts_waiting === 0);
      return found();
    },
    /** How many calls that began since then are in the store and belong to no run of an app. */
    nameless: (since: number) => ask(`nameless?since=${since / 1000}`) as Promise<number>,
    codes: (ids: [kind: string, id: string][]) => ask("codes", ids) as Promise<string[]>,
    asPython: (runs: object[]) => ask("python", runs) as Promise<Record<string, string>[]>,
    asked: () => ask("asked") as Promise<{ headers: Record<string, string>; body: unknown }[]>,
    async close() {
      python.stdin.end();
      await over;
    },
  };
}

export async function until<T>(look: () => T | Promise<T>, good: (seen: T) => boolean, ms = 10_000): Promise<T> {
  for (const end = Date.now() + ms; ; await new Promise((go) => setTimeout(go, 20))) {
    const seen = await look();
    if (good(seen)) return seen;
    if (Date.now() > end) throw new Error(`timed out, and saw ${JSON.stringify(seen)}`);
  }
}
