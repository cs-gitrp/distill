/** Distill down is not the app down: while nobody answers there, calls to the model go straight to its provider. */

import { ASTRAY, type Asked, type Fetch, FOR_ONE, isOurs, keep, nameOf, OURS, pathOf } from "./fetch.js";

/** The model provider's own address, such as `https://api.openai.com/v1`, and the app's own key there. */
export interface Provider {
  baseURL: string;
  apiKey: string;
}

const AWAY_MS = 30_000; // so long nobody asks Distill again
const NOBODY = [502, 503, 504]; // what a server in front of Distill says when Distill doesn't answer it
// Orders to Distill itself. No provider should hear whose text is to be deleted
export const OWN = /^\/(runs|forget|ingest|registry|deletions|learned-from|board|slices|health)(\/|$)/;

/** Distill's address, and when to try it again. For all objects together, as some apps make one for each request. */
const away = new Map<string, number>();

/** Whether a call found out in the last half minute that nobody answers there. */
export function isAway(baseURL: string): boolean {
  return Date.now() < (away.get(baseURL) ?? 0);
}

export class Fallback {
  readonly #to: string = "";
  readonly #ours: string;

  constructor(
    private readonly root: URL,
    private readonly key: string,
    private readonly provider: Provider,
    private readonly fetch: Fetch,
    private readonly warn: (message: string) => void,
  ) {
    this.#ours = `${root.href.replace(/\/$/, "")}/v1`;
    try {
      const to = new URL(provider.baseURL);
      this.#to = to.href.replace(/\/+$/, "");
      new Headers({ Authorization: provider.apiKey });
      // Distill never gets the provider's key, whichever of its two schemes is written here
      if (/^https?:$/.test(to.protocol) && provider.apiKey && !place(to).startsWith(place(root))) return;
    } catch {}
    // without what it was given, which may be the key in the wrong place
    throw new TypeError("The fallback needs the model provider's own address, such as https://api.openai.com/v1, and its key");
  }

  /** The answer of Distill, or of the provider when there was none. */
  async send(asked: Asked, toDistill: () => Promise<Response>): Promise<Response> {
    const path = pathOf(asked.url, this.root);
    if (!isOurs(asked.url, this.root) || OWN.test(path)) return toDistill();
    const until = away.get(this.#ours);
    if (until !== undefined && Date.now() < until) return this.#direct(asked, path);
    const twice = keep(asked);
    if (until !== undefined) {
      if (!twice) return this.#direct(asked, path);
      away.set(this.#ours, Date.now() + AWAY_MS); // this call tries Distill again, and the others don't wait for it
    }
    let response: Response | undefined;
    let trouble: any;
    try {
      response = await toDistill();
      const marked = [...response.headers.keys()].some((name) => name.startsWith(OURS)); // Distill's own refusals too
      if (marked || !NOBODY.includes(response.status)) {
        if (until !== undefined && away.delete(this.#ours)) this.warn("distill: Distill answers again, and calls go through it");
        return response;
      }
    } catch (e) {
      trouble = e;
      if (answering(trouble, asked) || (twice && !(await this.#makesSense(asked, path)))) throw e;
    }
    if (!away.has(this.#ours)) {
      const why = response?.status ?? nameOf(trouble);
      this.warn(`distill: Distill can't be reached (${why}), so calls go straight to the provider and are not recorded`);
    }
    away.set(this.#ours, Date.now() + AWAY_MS);
    if (twice) {
      response?.body?.cancel().catch(() => {});
      return this.#direct(asked, path);
    }
    if (response) return response;
    throw trouble;
  }

  async #direct(asked: Asked, path: string): Promise<Response> {
    const { fetch } = this; // Cloudflare refuses one that is called as a method
    return fetch(...(await this.#forProvider(asked, path)));
  }

  async #forProvider({ init, request, url, headers: said, again }: Asked, path: string): Promise<[string, RequestInit]> {
    const headers = new Headers(said);
    for (const [name, value] of said) {
      if (name.startsWith(OURS) || FOR_ONE.includes(name) || value.includes(this.key)) headers.delete(name);
    }
    headers.set("Authorization", `Bearer ${this.provider.apiKey}`);
    const how = {
      method: init?.method ?? request?.method ?? "GET",
      body: init?.body ?? (request?.body ? await (again?.() ?? request.arrayBuffer()) : null),
      redirect: init?.redirect ?? request?.redirect ?? "follow",
      signal: init?.signal ?? request?.signal ?? null,
    };
    return [this.#to + path + url.search, { ...init, ...how, headers }];
  }

  /** A call that no server could be sent (a GET with a body, for instance) says nothing about Distill. */
  async #makesSense(asked: Asked, path: string): Promise<boolean> {
    try {
      new Request(...(await this.#forProvider(asked, path)));
      return true;
    } catch {
      return false;
    }
  }
}

/** Host, port and path. Port 80 and port 443 are the two doors of one server. */
function place({ host, pathname }: URL): string {
  return `${host.replace(/:(80|443)$/, "")}${pathname.replace(/\/+$/, "")}/`;
}

/** Somebody stopped waiting: the app, or its client. Distill may well be at work on the answer, and a second one would
 * cost twice. A redirect is an answer too. */
function answering(trouble: any, asked: Asked): boolean {
  const signal = asked.init?.signal ?? asked.request?.signal;
  const late = ["AbortError", "TimeoutError"].includes(trouble?.name) || trouble?.cause?.code === "UND_ERR_HEADERS_TIMEOUT";
  return Boolean(signal?.aborted) || late || trouble?.cause?.code === ASTRAY;
}
