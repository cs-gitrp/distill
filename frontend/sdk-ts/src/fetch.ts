/** A `fetch` that says which run a call belongs to, to Distill's own address and to nobody else. */

export type Fetch = (input: string | URL | Request, init?: RequestInit) => Promise<Response>;

/** Plain data, because two copies of this package in one app (one imported, one required) share it. */
export interface Around {
  /** Distill's address and the app's key: two objects that have the same are the same Distill. */
  of: string;
  id: string;
  private: boolean;
  headers: Record<string, string>;
}

/** What the app asked for, whichever way it said it. */
export interface Asked {
  input: string | URL | Request;
  init: RequestInit | undefined;
  request: Request | undefined;
  url: URL;
  headers: Headers;
  /** The body of its Request, as often as needed. */
  again?: () => Promise<ArrayBuffer>;
}

export const OURS = "x-distill-";
export const FOR_ONE = ["authorization", "cookie", "host", "proxy-authorization"]; // headers for one address only
const MOST_HOPS = 20; // as in fetch itself
export const ASTRAY = "DISTILL_REDIRECT";

export function isOurs(url: URL, root: URL): boolean {
  return url.origin === root.origin && url.pathname.startsWith(`${root.pathname.replace(/\/$/, "")}/v1/`);
}

/** What an address of ours asks for, such as "/chat/completions". */
export function pathOf(url: URL, root: URL): string {
  return url.pathname.slice(`${root.pathname.replace(/\/$/, "")}/v1`.length);
}

/** By its looks: an app's own `fetch` may come with a `Request` of its own. */
function isRequest(it: unknown): it is Request {
  return typeof it === "object" && it !== null && "url" in it && "headers" in it;
}

/** Can be sent only once: a stream of the web, or one of Node. */
export function isStream(body: unknown): boolean {
  return typeof body === "object" && body !== null && (Symbol.asyncIterator in body || "getReader" in body || "pipe" in body);
}

/** What went wrong, and not the message, which can quote a key. Bun writes the code elsewhere than Node. */
export function nameOf(trouble: any): string {
  const code = trouble?.cause?.code ?? trouble?.code;
  return typeof code === "string" ? code : String(trouble?.name);
}

export function methodOf({ init, request }: Asked): string {
  return (init?.method ?? request?.method ?? "GET").toUpperCase();
}

export function read(input: string | URL | Request, init: RequestInit | undefined): Asked {
  // a Request in the place of the options is allowed, and can't be spread. One's own settings with a `url` in them can
  if (isRequest(init) && !Object.hasOwn(init, "url")) [input, init] = [new Request(input, init), undefined];
  const request = isRequest(input) ? input : undefined;
  const url = new URL(request ? request.url : String(input));
  return { input, init, request, url, headers: new Headers(init?.headers ?? request?.headers) };
}

/** Before a Request is sent, which uses up its body: keeps a copy, for the case that it has to be sent to another
 * address too. Says whether what the app asked for can be sent twice. */
export function keep(asked: Asked): boolean {
  if (asked.init?.body != null) return !isStream(asked.init.body);
  if (asked.again || !asked.request?.body) return true;
  try {
    const copy = asked.request.clone();
    let bytes: Promise<ArrayBuffer> | undefined;
    asked.again = () => (bytes ??= copy.arrayBuffer());
    return true;
  } catch {
    return false;
  }
}

/** The call with its run's headers, or undefined when there is nothing to say: then the app's call stays as it is. */
export function labelled(root: URL, of: string, around: Around | undefined, asked: Asked): Call | undefined {
  const { url, request, init } = asked;
  const headers = new Headers(asked.headers);
  const byHand = headers.get("x-distill-run");
  if (!isOurs(url, root)) {
    if (!byHand || byHand !== around?.id) return undefined;
    for (const name of [...headers.keys()]) if (name.startsWith(OURS)) headers.delete(name);
  } else {
    if (around && around.of === of && !byHand) {
      // what the call says of itself stands, such as "off"
      for (const [name, value] of Object.entries(around.headers)) if (!headers.has(name)) headers.set(name, value);
    }
    if (around?.private) headers.set("X-Distill-Capture", "off");
  }
  const names = [...headers].filter(([name]) => name.startsWith(OURS));
  if (!names.length && !byHand) return undefined;
  const follow = (init?.redirect ?? request?.redirect ?? "follow") === "follow";
  if (follow) keep(asked); // a redirect may need the body again
  return { root, asked, headers, names, follow };
}

/** When it is off: what the app wrote on a call for Distill itself, such as the name of a step, isn't for the provider.
 * Only there, because the same call may be meant for a Distill that is on. Undefined when there is nothing to take off. */
export function hushed({ input, init, url, headers }: Asked, provider: URL): [Asked["input"], RequestInit] | undefined {
  const names = [...headers.keys()].filter((name) => name.startsWith(OURS));
  if (!names.length || url.origin !== provider.origin) return undefined;
  const rest = new Headers(headers);
  for (const name of names) rest.delete(name);
  return [input, { ...init, headers: rest }];
}

export interface Call {
  root: URL;
  asked: Asked;
  headers: Headers;
  names: [string, string][];
  follow: boolean;
}

/** Sends it. A redirect is followed here and not by fetch, which would take the names along to any address. */
export async function send(fetch: Fetch, call: Call): Promise<Response> {
  const { root, asked, names } = call;
  const { input, init, request } = asked;
  if (!call.follow) return fetch(input, { ...init, headers: call.headers });
  let { headers } = call;
  let { url, again } = asked;
  let method = methodOf(asked);
  let body = init?.body;
  let response = await fetch(input, { ...init, headers, redirect: "manual" });
  for (let hop = 1; ; hop++) {
    const to = [301, 302, 303, 307, 308].includes(response.status) && response.headers.get("location");
    if (!to) return response;
    const from = url;
    url = new URL(to, from);
    // fetch refuses the same: too many, a file:// address, and a stream, which can't be sent a second time
    const streamed = isStream(body) && response.status !== 303;
    if (hop > MOST_HOPS || !/^https?:$/.test(url.protocol) || streamed) {
      const why = new Error("Distill's server gave a redirect that can't be followed");
      throw new TypeError("fetch failed", { cause: Object.assign(why, { code: ASTRAY }) });
    }
    response.body?.cancel().catch(() => {});
    headers = new Headers(headers);
    if (response.status === 303 ? !["GET", "HEAD"].includes(method) : response.status < 303 && method === "POST") {
      method = "GET";
      body = null;
      again = undefined;
      for (const name of ["encoding", "language", "length", "location", "type"]) headers.delete(`content-${name}`);
    } else if (again && !body) {
      body = await again();
    }
    if (url.origin !== from.origin) for (const name of FOR_ONE) headers.delete(name);
    for (const [name, value] of names) {
      if (isOurs(url, root)) headers.set(name, value);
      else headers.delete(name);
    }
    const signal = init?.signal ?? request?.signal ?? null;
    response = await fetch(url.href, { ...init, method, headers, body: body ?? null, signal, redirect: "manual" });
  }
}
