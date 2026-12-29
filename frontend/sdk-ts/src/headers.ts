/** What a call says about its run, written letter for letter as the Python SDK writes it: a deletion finds a record by
 * its id, so one id must not have two spellings. */

/** A text or a whole number. Of an id that is an object, such as MongoDB's, `String(id)`. */
export type Id = string | number | bigint;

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

const MOST_IDS = 4_000; // letters: servers on the way refuse a request whose headers are much longer
// What Python's strip() takes away. JavaScript's trim() takes a byte order mark too, and leaves the separators.
const SPACE = /[\t-\r\x1c-\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]/;

/** The headers for a run. When something is wrong with its ids none is sent, and the server keeps no text of the run,
 * because nobody could find it again to delete it. A task that can't be read costs only its name. */
export function saidOf(task: unknown, who: About, warn: (message: string) => void): Record<string, string> {
  const name: Record<string, string> = {};
  try {
    name["X-Distill-Task"] = shown(String(task));
  } catch {
    warn(`distill: the task of a run can't be read (${kindOf(task)}), so it has none`);
  }
  try {
    const { user, conversation, sources } = who;
    const [u, c] = [written("user", user), written("conversation", conversation)];
    const listed = sources == null || one(sources) ? [sources] : [...(sources as Iterable<unknown>)];
    const ids = listed.map((source) => written("sources", source));
    const s = ids.length ? ids.filter(Boolean).join(",") : "none";
    if (u.length + c.length + s.length > MOST_IDS) throw new NoIds("are too long to send");
    const said = { ...name, ...(u && { "X-Distill-User": u }), ...(c && { "X-Distill-Conversation": c }), ...(s && { "X-Distill-Sources": s }) };
    // "none" is the word for no documents, so one that is called that can't be named
    const all = u && c && s && !ids.includes("") && !ids.includes("none");
    return all ? { ...said, "X-Distill-Capture": "content" } : said;
  } catch (e) {
    const why = e instanceof NoIds ? e.message : "can't be read";
    warn(`distill: the ids of a run ${why}, so the server keeps no text of it`);
    return name;
  }
}

/** The name of its class or type, never what is in it. */
function kindOf(it: unknown): string {
  try {
    return (typeof it === "object" && it?.constructor?.name) || typeof it;
  } catch {
    return typeof it;
  }
}

/** A name for people to read. A header has room for plain English letters only, and no spaces at its ends. */
function shown(name: string): string {
  const start = [...strip(name).slice(0, 200)].slice(0, 100); // a letter takes one or two places
  return strip(start.map((c) => (c >= " " && c <= "~" ? c : quoted(c))).join(""));
}

/** Percent-encoded like Python's quote(). Half an emoji becomes a question mark. */
export function quoted(text: string): string {
  const escaped = encodeURIComponent(text.replace(/\p{Surrogate}/gu, "?"));
  return escaped.replace(/[!'()*]/g, (c) => `%${c.charCodeAt(0).toString(16).toUpperCase()}`);
}

class NoIds extends Error {}

/** An id as a header carries it. */
export function written(field: string, raw: unknown): string {
  if (raw == null) return "";
  let text = "";
  try {
    text = String(raw);
  } catch {}
  let kind = kindOf(raw);
  let fits = ["string", "number", "bigint"].includes(typeof raw);
  if (typeof raw === "object") {
    // A forgotten `await` or `.id` would file everybody's calls under one name, and a list or an error is no name either
    fits = !(!text || text.startsWith("[object ") || Symbol.iterator in raw || raw instanceof Error);
  } else if (typeof raw === "number" && !Number.isSafeInteger(raw)) {
    fits = false;
    kind = "a number that isn't whole, or too long to be exact";
  }
  if (!fits) throw new NoIds(`include something that is no id (${field}: ${kind})`);
  return quoted(strip(text));
}

/** One id on its own, not its letters. */
function one(sources: unknown): boolean {
  return typeof sources !== "object" || !(Symbol.iterator in (sources as object));
}

function strip(text: string): string {
  let start = 0;
  let end = text.length;
  while (start < end && SPACE.test(text.charAt(start))) start++;
  while (end > start && SPACE.test(text.charAt(end - 1))) end--;
  return text.slice(start, end);
}
