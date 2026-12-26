/** What a call says about its run, written letter for letter as the Python SDK writes it: a deletion finds a record by
 * its id, so one id must not have two spellings. */

export type Id = string | number | bigint;

const MOST_IDS = 4_000; // letters: servers on the way refuse a request whose headers are much longer
// What Python's strip() takes away. JavaScript's trim() takes a byte order mark too, and leaves the separators.
const SPACE = /[\t-\r\x1c-\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]/;

/** The headers for these ids, and what is wrong with the ids, if anything. Then none is sent and the server keeps no text
 * of the run, because nobody could find it again to delete it. */
export function whose(user: unknown, conversation: unknown, sources: unknown): [Record<string, string>, string?] {
  const said: Record<string, string> = {};
  let whole = true;
  try {
    for (const [name, raw] of [["User", user], ["Conversation", conversation]] as const) {
      const id = written(raw);
      if (id) said[`X-Distill-${name}`] = id;
      else whole = false;
    }
    const ids = sources == null ? [""] : (one(sources) ? [sources] : [...(sources as Iterable<unknown>)]).map(written);
    const named = ids.filter(Boolean).join(",");
    if (named || !ids.length) said["X-Distill-Sources"] = named || "none";
    // "none" is the word for no documents, so one that is called that can't be named
    if (ids.includes("") || ids.includes("none")) whole = false;
  } catch (e) {
    return [{}, e instanceof NoId ? e.message : "can't be read"];
  }
  if (Object.values(said).join("").length > MOST_IDS) return [{}, "are too long to send"];
  if (whole) said["X-Distill-Capture"] = "content";
  return [said];
}

/** A name for people to read. A header has room for plain English letters only, and no spaces at its ends. */
export function shown(name: unknown): string {
  const start = [...strip(String(name)).slice(0, 200)].slice(0, 100); // a letter takes one or two places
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
