import { AsyncLocalStorage } from "node:async_hooks";
import { Fallback, isAway, OWN, type Provider } from "./fallback.js";
import { type Around, type Asked, type Call, type Fetch, hushed, isOurs, labelled, methodOf, pathOf, read, send } from "./fetch.js";
import { follow } from "./follow.js";
import { forget, NotForgotten, type Whom } from "./forget.js";
import { type About, type Id, saidOf } from "./headers.js";
import { Outcomes } from "./outcomes.js";

export { NotForgotten };
export type { About, Id, Provider, Whom };

export interface Outcome {
  success?: boolean | null | undefined;
  /** From 0 to 1. */
  score?: number | null | undefined;
  thumbs?: "up" | "down" | null | undefined;
  /** A short code, such as "ticket_reopened": up to 40 letters without accents, digits and _, and no digit first. */
  event?: string | null | undefined;
}

export interface Options {
  /** Where calls to the model go while Distill can't be reached. Without it they fail then. */
  fallback?: Provider | undefined;
  /** For an app that has a `fetch` of its own, with a proxy for instance. */
  fetch?: Fetch | undefined;
  /** The longest one try to send an outcome may take, in milliseconds. */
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
  /** For a call that doesn't know its run by itself: `create(…, { headers: run.headers })`. They don't change by
   * themselves, so take them again after `addSources`. */
  readonly headers: Record<string, string>;
  /** Documents that were found during the run: say them before the call that reads them. Every call from here on names
   * them, and those that the run named before. An empty list says that none was used until now.
   *
   * It changes nothing about the calls before it. If the run hadn't named any sources by then, the server keeps counts of
   * those calls and no text. A run inside this one names its own sources. */
  addSources(sources: Id | Iterable<Id>): void;
  /** How it went. The last word on each counts, and it may come long after the run. Of a private run nothing is
   * sent. */
  outcome(said: Outcome): void;
}

const PRIVATE = "private_"; // how the id of a private run begins, so that later nobody sends how it went
let alone = false; // whether it was said that a call belongs to no run. Once is enough

/** What the server takes. It refuses an outcome as a whole, so what doesn't fit stays here and the rest is sent. */
const KINDS: Record<keyof Outcome, [fits: (value: unknown) => boolean, words: string]> = {
  success: [(it) => typeof it === "boolean", "true or false"],
  score: [(it) => typeof it === "number" && it >= 0 && it <= 1, "a number from 0 to 1"],
  thumbs: [(it) => it === "up" || it === "down", '"up" or "down"'],
  event: [
    (it) => typeof it === "string" && /^[A-Za-z_][A-Za-z0-9_]{0,39}$/.test(it),
    'a short code such as "ticket_reopened": up to 40 letters without accents, digits and _, and no digit first',
  ],
};

// One for all copies of this package: a bundler or a mix of `import` and `require` easily makes two
const shared = globalThis as { [key: symbol]: AsyncLocalStorage<Around> | undefined };
const current = (shared[Symbol.for("distill.run")] ??= new AsyncLocalStorage<Around>());

/**
 * One for the whole app. `key` is the app's own key for Distill, and a secret: this is for servers.
 *
 *     const distill = new Distill("https://distill.example.com", process.env.DISTILL_API_KEY!);
 *     const openai = new OpenAI({ baseURL: distill.baseURL, apiKey: distill.apiKey, fetch: distill.fetch });
 *
 *     await distill.run("support", { user: user.id, conversation: chat.id, sources: [document.id] }, async (run) => {
 *       await openai.chat.completions.create(…); // carries the run by itself
 *       run.outcome({ success: true });
 *     });
 *
 * It never breaks the app: what goes wrong in here is a warning, and the app's own call goes on. But the calls go through
 * Distill's server, and when that can't be reached they fail, unless there is a `fallback`. And `forget`, which deletes,
 * throws when it didn't happen.
 */
export class Distill {
  /** What a client takes as its `baseURL`. */
  readonly baseURL: string;
  /** Without an address, but with a `fallback`, it is off, as on a developer's machine: the calls go straight to the
   * provider, and nothing is recorded or sent. */
  readonly off: boolean;
  /** Makes every request to Distill say which run it belongs to. Requests to anywhere else don't: whose conversation it
   * is, is nobody else's business. */
  readonly fetch: typeof globalThis.fetch;
  readonly #same: string;
  readonly #outcomes: Outcomes;
  readonly #warn: (message: string) => void;
  readonly #waitUntil: Options["waitUntil"];
  readonly #forget: (whom: Whom, timeoutMs: number) => Promise<number>;
  readonly #key: string;

  constructor(baseURL: string | undefined, key: string | undefined, options: Options = {}) {
    const { window, process } = globalThis as { window?: { document?: unknown }; process?: NodeJS.Process };
    if (window?.document && !process?.versions?.node) throw new Error("Distill's key would be readable in this page");
    const provider = baseURL ? undefined : options.fallback;
    this.off = provider !== undefined;
    const root = address(provider?.baseURL ?? baseURL ?? "");
    this.#key = (provider ? provider.apiKey : key) ?? "";
    if (!this.#key) throw new TypeError("Distill needs the app's key");
    this.baseURL = provider ? provider.baseURL.replace(/\/+$/, "") : `${root.href.replace(/\/$/, "")}/v1`;
    this.#same = `${this.baseURL} ${this.#key}`;
    const warn = options.warn ?? ((message) => console.warn(message));
    this.#warn = (message) => {
      try {
        warn(message);
      } catch {} // the app's logger is not worth a request
    };
    const own = options.fetch ?? globalThis.fetch;
    if (this.off) this.#warn("distill: off, because it was given no address. Calls go straight to the model provider");
    const fallback = !this.off && options.fallback && new Fallback(root, this.#key, options.fallback, own, this.#warn);
    this.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
      if (this.off) {
        let plain: ReturnType<typeof hushed>;
        try {
          plain = hushed(read(input, init), root);
        } catch {} // an address that `fetch` itself will refuse
        return own(...(plain ?? [input, init]));
      }
      let asked: Asked | undefined;
      let call: Call | undefined;
      try {
        asked = read(input, init);
        call = labelled(root, this.#same, current.getStore(), asked);
        if (!call && !alone && asksAModel(asked, root)) {
          alone = true;
          this.#warn(
            "distill: a call belongs to no run. It is recorded like any other, even if it was meant to be private. Make it " +
              "inside `distill.run`, or give it `run.headers` where a run doesn't reach. This is said only once",
          );
        }
      } catch (e) {
        this.#warn(`distill: a call does not say which run it belongs to (${(e as Error)?.name})`);
      }
      const go = () => (call ? send(own, call) : own(asked?.input ?? input, asked ? asked.init : init));
      return asked && fallback ? fallback.send(asked, go) : go();
    }) as typeof globalThis.fetch;
    this.#outcomes = new Outcomes(this.baseURL, this.#key, own, options.timeoutMs ?? 5_000, this.#warn);
    this.#waitUntil = options.waitUntil;
    this.#forget = (whom, timeoutMs) => forget(this.baseURL, this.#key, own, whom, timeoutMs, isAway(this.baseURL));
  }

  /** What a client takes as its `apiKey`: the app's key for Distill, or for the provider when it is off. */
  get apiKey(): string {
    return this.#key;
  }

  /** One piece of work, such as answering a question, however many calls it takes. The calls made inside `work` belong to
   * it, at any depth and after any `await`. Gives back what `work` gives back. When that is a generator, a
   * `ReadableStream` or a `Response` made of one, the calls made while somebody reads it belong to the run too.
   *
   * What else is still at work after that is not followed, such as a stream of Node, a queue, or a stream inside another
   * object. Its calls need `run.headers`. Without them a private run doesn't reach them, and they are recorded. */
  run<T>(task: string, work: (run: Run) => T): T;
  run<T>(task: string, who: About, work: (run: Run) => T): T;
  run<T>(task: string, a: About | ((run: Run) => T), b?: (run: Run) => T): T {
    const [who, work] = typeof a === "function" ? [{}, a] : [a, b!];
    let hidden = current.getStore()?.private ?? false;
    try {
      hidden ||= Boolean(who?.private);
    } catch {
      hidden = true; // nobody can say that it isn't
    }
    const id = (hidden ? PRIVATE : "") + crypto.randomUUID().replaceAll("-", "");
    const headers: Record<string, string> = { "X-Distill-Run": id };
    const addSources = saidOf(headers, task, who ?? {}, hidden, this.#warn);
    const { off } = this;
    const run: Run = {
      id,
      private: hidden,
      get headers() {
        return off ? {} : { ...headers }; // then a call with these goes to the provider
      },
      addSources,
      outcome: (said) => this.outcome(id, said),
    };
    const around: Around = { of: this.#same, id, private: hidden, headers };
    const inside = <U>(step: () => U): U => current.run(around, step);
    return follow(inside(() => work(run)), inside, this.#warn);
  }

  /** The same as `run.outcome`, for when only the run's id is left, such as a thumbs-up on yesterday's answer. */
  outcome(run: string, said: Outcome): void {
    try {
      if (!run) throw new TypeError("no run");
      if (this.off || run.startsWith(PRIVATE)) return;
      const told: Record<string, unknown> = {};
      for (const [kind, [fits, words]] of Object.entries(KINDS)) {
        const value = said[kind as keyof Outcome];
        if (value == null) continue;
        if (fits(value)) told[kind] = value;
        else this.#warn(`distill: the ${kind} of an outcome was left out, as it has to be ${words}`);
      }
      if (!Object.keys(told).length) return;
      const sent = this.#outcomes.add(run, told);
      this.#waitUntil?.(sent);
    } catch (e) {
      this.#warn(`distill: an outcome could not be sent (${(e as Error)?.name})`);
    }
  }

  /** Deletes what is kept about one user, conversation or document, and refuses its text from now on. Gives back how many
   * records that were. Call it where the app deletes them itself, and await it: when nobody said that it happened, after
   * `timeoutMs` at the latest, it throws `NotForgotten`, and the app has to ask again later. */
  async forget(whom: Whom, timeoutMs = 30_000): Promise<number> {
    if (!this.off) return this.#forget(whom, timeoutMs);
    this.#warn("distill: a deletion was not sent, because Distill is off here. What it kept while it was on is still there");
    return 0;
  }

  /** Waits until no outcome is left to send, or the time is up. For the end of a serverless request. */
  flush(timeoutMs = 5_000): Promise<void> {
    return this.#outcomes.flush(timeoutMs);
  }

  /** The same, and gives up what is left then. For the end of the program, before `process.exit()`. */
  close(timeoutMs = 5_000): Promise<void> {
    return this.#outcomes.close(timeoutMs);
  }
}

/** Not an order to Distill itself, such as a deletion, and not a look at the list of models. */
function asksAModel(asked: Asked, root: URL): boolean {
  return methodOf(asked) === "POST" && isOurs(asked.url, root) && !OWN.test(pathOf(asked.url, root));
}

function address(baseURL: string): URL {
  try {
    const url = new URL(baseURL.trim().replace(/\/+$/, "").replace(/\/v1$/, ""));
    if (/^https?:$/.test(url.protocol)) return url;
  } catch {}
  // without what it was given: that may be the key, in the wrong place
  throw new TypeError("Distill needs its server's address, such as https://distill.example.com, and then the app's key");
}
