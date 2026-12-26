/** Sends outcomes beside the app: one after the other, because the last word on a run counts. */

import type { Fetch } from "./fetch.js";
import { quoted } from "./headers.js";

const HELD = 1_000; // outcomes waiting to be sent; more than that means the server is away
const FOREVER = 2 ** 31 - 1; // a timer that is set for longer goes off at once
const GIVE_UP = 3; // tries in a row that reached nobody. A program can't end by itself while something is being sent

interface Sender {
  since: number; // when it began with the outcome it is at
  stop: AbortController;
  done: Promise<void>;
}

export class Outcomes {
  #waiting: { run: string; said: object }[] = [];
  #sender: Sender | undefined;

  constructor(
    private readonly baseURL: string,
    private readonly key: string,
    private readonly fetch: Fetch,
    private readonly timeoutMs: number,
    private readonly warn: (message: string) => void,
  ) {
    this.timeoutMs = Math.min(timeoutMs, FOREVER);
  }

  /** Never waits. The promise is kept, and never broken, once nothing is waiting any more. */
  add(run: string, said: object): Promise<void> {
    if (this.#waiting.length < HELD) this.#waiting.push({ run, said });
    else this.warn(`distill: an outcome was dropped, ${HELD} are waiting already`);
    // Cloudflare ends whatever a request has left running, its timers too. Then the next one takes over
    if (!this.#sender || Date.now() - this.#sender.since > this.timeoutMs + 1_000) {
      const sender: Sender = { since: Date.now(), stop: new AbortController(), done: Promise.resolve() };
      this.#sender = sender;
      sender.done = this.#send(sender);
    }
    return this.#sender.done;
  }

  async flush(timeoutMs: number): Promise<void> {
    let timer: ReturnType<typeof setTimeout> | undefined;
    await Promise.race([this.#sender?.done, new Promise((done) => (timer = setTimeout(done, Math.min(timeoutMs, FOREVER))))]);
    clearTimeout(timer);
  }

  async close(timeoutMs: number): Promise<void> {
    await this.flush(timeoutMs);
    if (!this.#sender) return;
    this.warn(`distill: ${this.#waiting.length + 1} outcomes were not sent in time`);
    this.#waiting = [];
    const { stop } = this.#sender;
    this.#sender = undefined;
    stop.abort();
  }

  async #send(sender: Sender): Promise<void> {
    await null; // the app goes on first
    let unreached = 0;
    for (let next; (next = this.#waiting.shift()); ) {
      sender.since = Date.now();
      sender.stop = new AbortController();
      const { signal } = sender.stop;
      const timer = setTimeout(() => sender.stop.abort(), this.timeoutMs);
      const stopped = new Promise<never>((_, no) => {
        signal.addEventListener("abort", () => no(new DOMException("", "TimeoutError")));
      });
      let trouble: string | undefined;
      try {
        trouble = await Promise.race([this.#post(next.run, next.said, signal), stopped]);
        unreached = 0;
      } catch (e) {
        const { name, cause } = e as { name?: string; cause?: { code?: string } };
        trouble = `could not be sent (${cause?.code ?? name})`; // and not its message, which can quote the key
        unreached++;
      }
      clearTimeout(timer);
      if (sender !== this.#sender) return; // closed, which has said so, or another one took over
      if (trouble) this.warn(`distill: an outcome ${trouble}`);
      if (unreached >= GIVE_UP && this.#waiting.length) {
        this.warn(`distill: the server can't be reached, so ${this.#waiting.length} more outcomes were dropped`);
        this.#waiting = [];
      }
    }
    if (sender === this.#sender) this.#sender = undefined;
  }

  async #post(run: string, said: object, signal: AbortSignal): Promise<string | undefined> {
    const { fetch } = this;
    const response = await fetch(`${this.baseURL}/runs/${quoted(run)}/outcome`, {
      method: "POST",
      headers: { Authorization: `Bearer ${this.key}`, "Content-Type": "application/json" },
      body: JSON.stringify(said),
      redirect: "manual",
      signal,
    });
    const text = await response.text(); // also when all is well: the connection is free only after that
    return response.status === 200 ? undefined : `was not taken (${response.status}): ${text.slice(0, 200)}`;
  }
}
