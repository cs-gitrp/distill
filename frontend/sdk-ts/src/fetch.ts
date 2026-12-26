/** A `fetch` that says which run a call belongs to, to Distill's own address and to nobody else. */

export type Fetch = (input: string | URL | Request, init?: RequestInit) => Promise<Response>;

/** Plain data, because two copies of this package in one app (one imported, one required) share it. */
export interface Around {
  of: object;
  id: string;
  private: boolean;
  headers: Record<string, string>;
}

const OURS = "x-distill-";
const MOST_HOPS = 20; // as in fetch itself

export function isOurs(url: URL, root: URL): boolean {
  return url.origin === root.origin && url.pathname.startsWith(`${root.pathname.replace(/\/$/, "")}/v1/`);
}

/** By its looks: an app's own `fetch` may come with a `Request` of its own. */
function isRequest(it: unknown): it is Request {
  return typeof it === "object" && it !== null && "url" in it && "headers" in it;
}

/** The call with its run's headers, or undefined when there is nothing to say: then the app's call stays as it is. */
export function labelled(
  root: URL,
  of: object,
  around: Around | undefined,
  input: string | URL | Request,
  init: RequestInit | undefined,
): Call | undefined {
  // a Request in the place of the options is allowed, and can't be spread. One's own settings with a `url` in them can
  if (isRequest(init) && !Object.hasOwn(init, "url")) [input, init] = [new Request(input, init), undefined];
  const request = isRequest(input) ? input : undefined;
  const url = new URL(request ? request.url : String(input));
  const headers = new Headers(init?.headers ?? request?.headers);
  const byHand = headers.get("x-distill-run");
  if (!isOurs(url, root)) {
    if (!byHand || byHand !== around?.id) return undefined;
    for (const name of [...headers.keys()]) if (name.startsWith(OURS)) headers.delete(name);
  } else {
    if (around && around.of === of && !byHand) {
      for (const [name, value] of Object.entries(around.headers)) headers.set(name, value);
    }
    if (around?.private) headers.set("X-Distill-Capture", "off");
  }
  const names = [...headers].filter(([name]) => name.startsWith(OURS));
  if (!names.length && !byHand) return undefined;
  const follow = (init?.redirect ?? request?.redirect ?? "follow") === "follow";
  // sending a request uses up its body, and a redirect may need it again
  const spare = follow && request?.body && init?.body == null ? request.clone() : undefined;
  return { root, input, init: init ?? {}, request, spare, url, headers, names, follow };
}

export interface Call {
  root: URL;
  input: string | URL | Request;
  init: RequestInit;
  request: Request | undefined;
  spare: Request | undefined;
  url: URL;
  headers: Headers;
  names: [string, string][];
  follow: boolean;
}

/** Sends it. A redirect is followed here and not by fetch, which would take the names along to any address. */
export async function send(fetch: Fetch, call: Call): Promise<Response> {
  const { root, init, request, names } = call;
  if (!call.follow) return fetch(call.input, { ...init, headers: call.headers });
  let { url, headers, spare } = call;
  let method = (init.method ?? request?.method ?? "GET").toUpperCase();
  let body = init.body;
  let response = await fetch(call.input, { ...init, headers, redirect: "manual" });
  for (let hop = 1; ; hop++) {
    const to = [301, 302, 303, 307, 308].includes(response.status) && response.headers.get("location");
    if (!to) return response;
    const from = url;
    url = new URL(to, from);
    // fetch refuses the same: too many, a file:// address, and a stream, which can't be sent a second time
    const streamed = body instanceof ReadableStream && response.status !== 303;
    if (hop > MOST_HOPS || !/^https?:$/.test(url.protocol) || streamed) {
      throw new TypeError("fetch failed", { cause: new Error("Distill's server gave a redirect that can't be followed") });
    }
    response.body?.cancel().catch(() => {});
    headers = new Headers(headers);
    if (response.status === 303 ? !["GET", "HEAD"].includes(method) : response.status < 303 && method === "POST") {
      method = "GET";
      body = null;
      spare = undefined;
      for (const name of ["encoding", "language", "length", "location", "type"]) headers.delete(`content-${name}`);
    } else if (spare && !body) {
      body = await spare.arrayBuffer();
    }
    if (url.origin !== from.origin) {
      for (const name of ["authorization", "cookie", "host", "proxy-authorization"]) headers.delete(name);
    }
    for (const [name, value] of names) {
      if (isOurs(url, root)) headers.set(name, value);
      else headers.delete(name);
    }
    const signal = init.signal ?? request?.signal ?? null;
    response = await fetch(url.href, { ...init, method, headers, body: body ?? null, signal, redirect: "manual" });
  }
}
