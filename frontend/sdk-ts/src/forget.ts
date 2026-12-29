/** Deletes what Distill keeps about somebody. The one thing here that throws: a deletion that got lost in silence would be a
 * promise to a person that nobody keeps. */

import { type Fetch, nameOf } from "./fetch.js";
import { type Id, written } from "./headers.js";
import { beginning, httpsPort } from "./outcomes.js";

/** One of them, by the id that the runs gave. */
export interface Whom {
  user?: Id | null | undefined;
  conversation?: Id | null | undefined;
  source?: Id | null | undefined;
  /** The `id` of a run. */
  run?: string | null | undefined;
}

/** Nobody said that it was deleted, so it may still be there. Keep the id and ask again later. */
export class NotForgotten extends Error {
  override name = "NotForgotten";
}

const PAUSES_MS = [0, 500, 2_000]; // before each try

/** Asks up to three times, and not after `timeoutMs`. `once` is for when Distill is known to be away: it may be back, so it
 * is asked, but the app hears sooner that nobody answered. */
export async function forget(baseURL: string, key: string, fetch: Fetch, whom: Whom, timeoutMs: number, once: boolean): Promise<number> {
  const end = Date.now() + timeoutMs;
  const signal = () => AbortSignal.timeout(Math.max(0, end - Date.now()));
  const named = Object.entries(whom).filter(([, id]) => id != null);
  // with two, does it mean this chat of this user, or both? And without any it is a mistake, not nobody
  if (named.length !== 1) throw new TypeError("`forget` takes one of user, conversation, source and run, and it can't be empty");
  const [kind, raw] = named[0]!;
  if (!["user", "conversation", "source", "run"].includes(kind)) throw new TypeError("`forget` takes a user, a conversation, a source or a run");
  const id = spelled(kind, raw);
  const how = {
    method: "POST",
    headers: { Authorization: `Bearer ${key}`, "Content-Type": "application/json" },
    body: JSON.stringify({ kind, id }),
    redirect: "manual",
  } as const;
  let url = `${baseURL}/forget`;
  let trouble = "";
  for (const pause of once ? [0] : PAUSES_MS) {
    if (pause && Date.now() + pause >= end) break;
    if (pause) await new Promise((go) => setTimeout(go, pause));
    let response: Response;
    let text: string;
    try {
      response = await fetch(url, { ...how, signal: signal() });
      const port = httpsPort(url, response);
      if (port !== undefined) {
        const safer = new URL(url);
        safer.protocol = "https:";
        safer.port = port;
        url = safer.href;
        response.body?.cancel().catch(() => {});
        response = await fetch(url, { ...how, signal: signal() });
      }
      text = await beginning(response);
    } catch (e) {
      trouble = nameOf(e);
      continue;
    }
    if (response.status === 200) return removed(text);
    trouble = `${response.status}: ${text}`;
    if (response.status !== 429 && response.status < 500) break;
  }
  throw new NotForgotten(`Distill did not delete it (${trouble})`);
}

/** As in the headers of a run, where the records got it from. */
function spelled(kind: string, raw: unknown): string {
  try {
    const id = kind === "run" && typeof raw === "string" ? raw : written(kind, raw); // a run is filed by the letters of its header
    if (id) return id;
  } catch {}
  throw new TypeError(`the ${kind} to forget is empty, or no id`);
}

function removed(text: string): number {
  try {
    const { removed } = JSON.parse(text) as { removed: unknown };
    if (typeof removed === "number") return removed;
  } catch {}
  // a page to sign in says 200 as well
  throw new NotForgotten("something answered in Distill's place, so nothing was deleted");
}
