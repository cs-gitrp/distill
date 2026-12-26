/** What a call says about its run, written letter for letter as the Python SDK writes it: a deletion finds a record by
 * its id, so one id must not have two spellings. */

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

/** The headers for a run, and what is wrong with its ids, if anything. Then none is sent and the server keeps no text of
 * the run, because nobody could find it again to delete it. */
export function saidOf(task: unknown, who: About): [Record<string, string>, string?] {
  const name: Record<string, string> = {};
  try {
    name["X-Distill-Task"] = shown(String(task));
    const { user, conversation, sources } = who;
    const [u, c] = [written(user), written(conversation)];
    const ids = sources == null ? [""] : (one(sources) ? [sources] : [...(sources as Iterable<unknown>)]).map(written);
    const s = ids.length ? ids.filter(Boolean).join(",") : "none";
    if (u.length + c.length + s.length > MOST_IDS) return [name, "are too long to send"];
    const said = { ...name, ...(u && { "X-Distill-User": u }), ...(c && { "X-Distill-Conversation": c }), ...(s && { "X-Distill-Sources": s }) };
    // "none" is the word for no documents, so one that is called that can't be named
    const all = u && c && s && !ids.includes("") && !ids.includes("none");
    return [all ? { ...said, "X-Distill-Capture": "content" } : said];
  } catch (e) {
    return [name, e instanceof NoId ? e.message : "can't be read"];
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

class NoId extends Error {}

function written(raw: unknown): string {
  if (raw == null) return "";
  const text = String(raw);
  // A forgotten `await` or `.id` would file everybody's calls under this one name
  if (typeof raw === "object" ? text.startsWith("[object ") : !["string", "number", "bigint"].includes(typeof raw)) {
    throw new NoId(`include something that is no id (${typeof raw})`);
  }
  if (Number.isNaN(raw)) throw new NoId("include something that is no id (NaN)");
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
