import { AsyncLocalStorage } from "node:async_hooks";
import { type Around, type Fetch, labelled, send } from "./fetch.js";
import { type Id, shown, whose } from "./headers.js";
import { Outcomes } from "./outcomes.js";

export type { Id };

/** What a run is about. Text is only kept when it can be found again to be deleted, so a run has to name its user, its
 * conversation and its sources. Without one of them the server keeps counts only, unless the app is set up there to
 * keep more. */
export interface About {
  user?: Id | null | undefined;
  conversation?: Id | null | undefined;
  /** Ids of the documents that were used. An empty list says that none was; leave it out when you don't know. */
  sources?: Id | Iterable<Id> | null | undefined;
  /** Nothing is kept, not even counts, also in the runs that start inside this one. */
  private?: boolean | undefined;
}

export interface Outcome {
  success?: boolean | null | undefined;
  /** From 0 to 1. */
  score?: number | null | undefined;
  thumbs?: "up" | "down" | null | undefined;
  /** A short code, such as "ticket_reopened". */
  event?: string | null | undefined;
}

export interface Options {
  /** For an app that has a `fetch` of its own, with a proxy for instance. */
  fetch?: Fetch | undefined;
  /** The longest an outcome may take to be sent, in milliseconds. */
  timeoutMs?: number | undefined;
  /** Told about every outcome that is on its way, so that a serverless platform stays up until it has been sent:
   * `waitUntil` of `@vercel/functions` or `cloudflare:workers`, or `after` of `next/server`. */
  waitUntil?: ((sent: Promise<unknown>) => void) | undefined;
  /** Hears what went wrong, instead of `console.warn`. */
  warn?: ((message: string) => void) | undefined;
}

export interface Run {
  /** Random, and says nothing about anybody. Keep it to say later how the run went. */
  readonly id: string;
  readonly private: boolean;
  /** For a call that doesn't know its run by itself: `create(…, { headers: run.headers })`. */
  readonly headers: Record<string, string>;
  /** How it went. The last word on each counts, and it may come long after the run. Of a private run nothing is
   * sent. */
  outcome(said: Outcome): void;
}

const PRIVATE = "private_"; // how the id of a private run begins, so that later nobody sends how it went

// One for all copies of this package: a bundler or a mix of `import` and `require` easily makes two
const shared = globalThis as { [key: symbol]: AsyncLocalStorage<Around> | undefined };
const current = (shared[Symbol.for("distill.run")] ??= new AsyncLocalStorage<Around>());

/**
 * One for the whole app. `key` is the app's own key for Distill, and a secret: this is for servers.
 *
 *     const distill = new Distill("https://distill.example.com", process.env.DISTILL_API_KEY!);
 *     const openai = new OpenAI({ baseURL: distill.baseURL, apiKey: …, fetch: distill.fetch });
 *
 *     await distill.run("support", { user: user.id, conversation: chat.id, sources: [document.id] }, async (run) => {
 *       await openai.chat.completions.create(…); // carries the run by itself
 *       run.outcome({ success: true });
 *     });
 *
 * It never breaks the app: what goes wrong in here is a warning, and the app's own call goes on.
 */
export class Distill {
  /** What a client takes as its `baseURL`. */
  readonly baseURL: string;
  /** Makes every request to Distill say which run it belongs to. Requests to anywhere else don't: whose conversation it
   * is, is nobody else's business. */
  readonly fetch: typeof globalThis.fetch;
  readonly #outcomes: Outcomes;
  readonly #warn: (message: string) => void;
  readonly #waitUntil: Options["waitUntil"];

  constructor(baseURL: string, key: string, options: Options = {}) {
    const { window, process } = globalThis as { window?: { document?: unknown }; process?: NodeJS.Process };
    if (window?.document && !process?.versions?.node) throw new Error("Distill's key would be readable in this page");
    const root = address(baseURL);
    if (!key) throw new TypeError("Distill needs the app's key");
    this.baseURL = `${root.href.replace(/\/$/, "")}/v1`;
    const warn = options.warn ?? ((message) => console.warn(message));
    this.#warn = (message) => {
      try {
        warn(message);
      } catch {} // the app's logger is not worth a request
    };
    const own = options.fetch ?? globalThis.fetch;
    this.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
      let call;
      try {
        call = labelled(root, this, current.getStore(), input, init);
      } catch (e) {
        this.#warn(`distill: a call does not say which run it belongs to (${(e as Error)?.name})`);
      }
      return call ? send(own, call) : own(input, init);
    }) as typeof globalThis.fetch;
    this.#outcomes = new Outcomes(this.baseURL, key, own, options.timeoutMs ?? 5_000, this.#warn);
    this.#waitUntil = options.waitUntil;
  }

  /** One piece of work, such as answering a question, however many calls it takes. The calls made inside `work` belong to
   * it, at any depth and after any `await`. Gives back what `work` gives back. */
  run<T>(task: string, work: (run: Run) => T): T;
  run<T>(task: string, who: About, work: (run: Run) => T): T;
  run<T>(task: string, a: About | ((run: Run) => T), b?: (run: Run) => T): T {
    const [who, work] = typeof a === "function" ? [{}, a] : [a, b!];
    const hidden = Boolean(who?.private) || (current.getStore()?.private ?? false);
    const id = (hidden ? PRIVATE : "") + crypto.randomUUID().replaceAll("-", "");
    const [ids, trouble] = whose(who?.user, who?.conversation, who?.sources);
    if (trouble) this.#warn(`distill: the ids of a run ${trouble}, so the server keeps no text of it`);
    const headers: Record<string, string> = { "X-Distill-Run": id, "X-Distill-Task": shown(task), ...ids };
    if (hidden) headers["X-Distill-Capture"] = "off";
    const run: Run = {
      id,
      private: hidden,
      get headers() {
        return { ...headers };
      },
      outcome: (said) => this.outcome(id, said),
    };
    return current.run({ of: this, id, private: hidden, headers }, () => work(run));
  }

  /** The same as `run.outcome`, for when only the run's id is left, such as a thumbs-up on yesterday's answer. */
  outcome(run: string, said: Outcome): void {
    try {
      const { success, score, thumbs, event } = said;
      const told = Object.entries({ success, score, thumbs, event }).filter(([, value]) => value != null);
      if (!run) throw new TypeError("no run");
      if (!told.length || run.startsWith(PRIVATE)) return;
      const sent = this.#outcomes.add(run, Object.fromEntries(told));
      this.#waitUntil?.(sent);
    } catch (e) {
      this.#warn(`distill: an outcome could not be sent (${(e as Error)?.name})`);
    }
  }

  /** Waits until the outcomes so far have been sent, or the time is up. For the end of a serverless request. */
  flush(timeoutMs = 5_000): Promise<void> {
    return this.#outcomes.flush(timeoutMs);
  }

  /** The same, and gives up what is left then. For the end of the program, before `process.exit()`. */
  close(timeoutMs = 5_000): Promise<void> {
    return this.#outcomes.close(timeoutMs);
  }
}

function address(baseURL: string): URL {
  try {
    const url = new URL(baseURL.trim().replace(/\/+$/, "").replace(/\/v1$/, ""));
    if (/^https?:$/.test(url.protocol)) return url;
  } catch {}
  // without what it was given: that may be the key, in the wrong place
  throw new TypeError("Distill needs its server's address, such as https://distill.example.com, and then the app's key");
}
