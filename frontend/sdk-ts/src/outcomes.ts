/** Sends outcomes beside the app: of eight runs at once, and of one run one after the other, because the last word on it
 * counts. */

import { type Fetch, nameOf } from "./fetch.js";
import { quoted } from "./headers.js";

const HELD = 10_000; // runs whose outcome waits to be sent
const AT_ONCE = 8;
const PAUSES_MS = [500, 2_000]; // before an outcome is tried a second and a third time
const GIVE_UP = 3; // outcomes in a row that didn't get through: then the server is away
const MOST_READ = 2_000; // bytes of a reply
const AT_THE_END_MS = 2_000; // for what is left when the program has nothing else to do
const FOREVER = 2 ** 31 - 1; // a timer that is set for longer goes off at once

type Said = Record<string, unknown>;

interface Sending {
  said: Said;
  /** When its next step is over at the latest. */
  until: number;
  stop: AbortController;
}

interface Trouble {
  what: string;
  /** Whether it is worth another try. */
  again: boolean;
}

/** All that have something to send, for the end of the program. */
const busy = new Set<Outcomes>();
let watching = false;

export class Outcomes {
  readonly #waiting = new Map<string, Said>();
  readonly #sending = new Map<string, Sending>();
  #failed = 0; // in a row
  #lost = 0; // because too many were waiting
  #all: { sent: Promise<void>; settle: () => void } | undefined;
  #headers: Headers | undefined;

  constructor(
    private baseURL: string,
    private readonly key: string,
    private readonly fetch: Fetch,
    private readonly timeoutMs: number,
    private readonly warn: (message: string) => void,
  ) {
    this.timeoutMs = Math.min(timeoutMs, FOREVER);
  }

  /** Never waits. The promise is kept, and never broken, once nothing is waiting any more. */
  add(run: string, said: Said): Promise<void> {
    this.#headers ??= new Headers({ Authorization: `Bearer ${this.key}`, "Content-Type": "application/json" });
    const before = this.#waiting.get(run);
    if (before || this.#waiting.size < HELD) this.#waiting.set(run, { ...before, ...said });
    else if (this.#lost++ % 100 === 0) this.warn(`distill: ${HELD} outcomes are waiting already, and ${this.#lost} were dropped so far`);
    if (!this.#all) {
      let settle!: () => void;
      this.#all = { sent: new Promise((done) => (settle = done)), settle };
      watchTheEnd(this);
    }
    queueMicrotask(() => this.#next()); // the app goes on first, and may say more about the same run
    return this.#all.sent;
  }

  async flush(timeoutMs: number): Promise<void> {
    let timer: ReturnType<typeof setTimeout> | undefined;
    await Promise.race([this.#all?.sent, new Promise((done) => (timer = setTimeout(done, Math.min(timeoutMs, FOREVER))))]);
    clearTimeout(timer);
  }

  async close(timeoutMs: number): Promise<void> {
    await this.flush(timeoutMs);
    this.giveUp();
  }

  /** What is left now is lost. */
  giveUp(): void {
    const left = this.#waiting.size + this.#sending.size;
    const stops = [...this.#sending.values()].map(({ stop }) => stop);
    this.#waiting.clear();
    this.#sending.clear();
    for (const stop of stops) stop.abort();
    if (left) this.warn(`distill: ${left} outcomes were not sent in time`);
    this.#next();
  }

  #next(): void {
    for (const [run, { said, until }] of this.#sending) {
      if (Date.now() <= until) continue;
      // Cloudflare ends whatever a request has left running, its timers too. Somebody else has to send it then
      this.#sending.delete(run);
      this.#waiting.set(run, { ...said, ...this.#waiting.get(run) });
    }
    for (const run of this.#waiting.keys()) {
      if (this.#sending.size >= AT_ONCE) return;
      if (!this.#sending.has(run)) void this.#send(run);
    }
    if (this.#sending.size || !this.#all) return;
    if (this.#lost > 1) this.warn(`distill: ${this.#lost} outcomes were dropped in all, because too many were waiting`);
    this.#lost = 0;
    busy.delete(this);
    this.#all.settle();
    this.#all = undefined;
  }

  async #send(run: string): Promise<void> {
    const sending: Sending = { said: this.#waiting.get(run)!, until: Infinity, stop: new AbortController() };
    this.#waiting.delete(run);
    this.#sending.set(run, sending);
    let trouble: Trouble | undefined;
    for (const pause of [0, ...PAUSES_MS]) {
      if (pause) {
        sending.until = Date.now() + pause + 1_000;
        await new Promise((go) => letGo(setTimeout(go, pause)));
        if (this.#sending.get(run) !== sending) return;
      }
      trouble = await this.#try(run, sending);
      if (this.#sending.get(run) !== sending) return; // given up, which has said so, or somebody else took over
      if (!trouble?.again) break;
    }
    this.#sending.delete(run);
    if (trouble) this.warn(`distill: an outcome ${trouble.what}`);
    this.#failed = trouble?.again ? this.#failed + 1 : 0;
    if (this.#failed >= GIVE_UP) {
      this.#failed = 0;
      if (this.#waiting.size) this.warn(`distill: the server can't be reached, so ${this.#waiting.size} more outcomes were dropped`);
      this.#waiting.clear();
    }
    this.#next();
  }

  /** One limit for all of it, from the connection to the end of the reply. */
  async #try(run: string, sending: Sending): Promise<Trouble | undefined> {
    sending.until = Date.now() + this.timeoutMs + 1_000;
    sending.stop = new AbortController();
    const { signal } = sending.stop;
    const timer = letGo(setTimeout(() => sending.stop.abort(), this.timeoutMs));
    const stopped = new Promise<never>((_, no) => {
      signal.addEventListener("abort", () => no(new DOMException("", "TimeoutError")));
    });
    try {
      return await Promise.race([this.#post(run, sending.said, signal), stopped]);
    } catch (e) {
      return { what: `could not be sent (${nameOf(e)})`, again: true };
    } finally {
      clearTimeout(timer);
    }
  }

  async #post(run: string, said: Said, signal: AbortSignal): Promise<Trouble | undefined> {
    const { fetch } = this;
    const how = { method: "POST", headers: this.#headers!, body: JSON.stringify(said), redirect: "manual", signal } as const;
    const path = `/runs/${quoted(run)}/outcome`;
    const url = this.baseURL + path;
    let response = await fetch(url, how);
    const port = httpsPort(url, response);
    if (port !== undefined) {
      const safer = new URL(this.baseURL);
      safer.protocol = "https:";
      safer.port = port;
      this.baseURL = safer.href; // from now on, so that the key isn't sent in the open again
      response.body?.cancel().catch(() => {});
      response = await fetch(this.baseURL + path, how);
    }
    const { status } = response;
    const text = await beginning(response); // also when all is well: the connection is free only after that
    return status === 200 ? undefined : { what: `was not taken (${status}): ${text}`, again: status === 429 || status >= 500 };
  }
}

/** The port of the same server's https, when it sends us there from its http address. The key goes to no other host, and
 * another path is no outcome taken: it may be a page to sign in, which says 200 to everything. */
export function httpsPort(from: string, response: Response): string | undefined {
  const to = [301, 302, 307, 308].includes(response.status) && response.headers.get("location");
  if (!to || !URL.canParse(to, from)) return undefined;
  const [here, there] = [new URL(from), new URL(to, from)];
  if (here.protocol !== "http:" || there.protocol !== "https:") return undefined;
  return there.hostname + there.pathname + there.search === here.hostname + here.pathname ? there.port : undefined;
}

/** With the app's own `fetch` the body can also be a stream of Node, and `for` knows both. */
export async function beginning({ body }: Response): Promise<string> {
  const decoder = new TextDecoder();
  let text = "";
  let read = 0;
  for await (const part of body ?? []) {
    text += decoder.decode(part.subarray(0, MOST_READ), { stream: true });
    if ((read += part.byteLength) >= MOST_READ) break;
  }
  return text.slice(0, 200);
}

/** A program that has nothing else to do doesn't wait for this timer. */
function letGo<T>(timer: T): T {
  (timer as { unref?: () => void }).unref?.();
  return timer;
}

/** In Node, Bun and Deno, once for all: what waits gets a little more time, and what is lost is said. */
function watchTheEnd(mine: Outcomes): void {
  const { process } = globalThis as { process?: Partial<NodeJS.Process> };
  if (!process?.on) return;
  busy.add(mine);
  if (watching) return;
  watching = true;
  process.on("beforeExit", () => busy.forEach((it) => void it.close(AT_THE_END_MS)));
  process.on("exit", () => busy.forEach((it) => it.giveUp()));
}
