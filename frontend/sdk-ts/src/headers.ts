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
  /** Ids of the documents that were used. An empty list says that none was; leave it out when you don't know yet, and call
   * `run.addSources` when you do. */
  sources?: Id | Iterable<Id> | null | undefined;
  /** Nothing is kept, not even counts, also in the runs that start inside this one. */
  private?: boolean | undefined;
}

const MOST_IDS = 4_000; // letters: servers on the way refuse a request whose headers are much longer
// What Python's strip() takes away. JavaScript's trim() takes a byte order mark too, and leaves the separators.
const SPACE = /[\t-\r\x1c-\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]/;

/** Writes the headers of a run, and gives back how it names more documents. It is one object all the time, because every
 * context of the run holds it. When something is wrong with an id, the run has none from then on, and the server keeps no
 * text of it, because nobody could find it again to delete it. A task that can't be read costs only its name. */
export function saidOf(headers: Record<string, string>, task: unknown, who: About, hidden: boolean, warn: (message: string) => void) {
  try {
    headers["X-Distill-Task"] = shown(String(task));
  } catch {
    warn(`distill: the task of a run can't be read (${kindOf(task)}), so it has none`);
  }
  let [user, conversation] = ["", ""];
  let documents: Set<string> | undefined; // none as long as the app hasn't said
  let lost = false;
  const say = (read: () => void) => {
    let [u, c, s, keep] = ["", "", "", "metadata"];
    try {
      read(); // the app's own code may run in here
      if (lost) return;
      s = documents ? (documents.size ? [...documents].filter(Boolean).join(",") : "none") : "";
      if (user.length + conversation.length + s.length > MOST_IDS) throw new NoIds("are too long to send");
      [u, c] = [user, conversation];
      // "none" is the word for no documents, so a deletion can't name one that is called that, or one without an id
      if (!documents?.has("") && !documents?.has("none")) keep = u && c && s && "content";
    } catch (e) {
      if (lost) return;
      lost = true;
      s = "";
      warn(`distill: the ids of a run ${e instanceof NoIds ? e.message : "can't be read"}, so from here on the server keeps no text of it`);
    }
    const said = { User: u, Conversation: c, Sources: s, Capture: hidden ? "off" : keep };
    for (const [name, value] of Object.entries(said)) {
      if (value) headers[`X-Distill-${name}`] = value;
      else delete headers[`X-Distill-${name}`];
    }
  };
  const add = (sources: unknown) => {
    const more = sources == null || one(sources) ? [sources] : [...(sources as Iterable<unknown>)];
    const ids = more.map((source) => written("sources", source));
    documents = new Set([...(documents ?? []), ...ids]);
  };
  say(() => {
    [user, conversation] = [written("user", who.user), written("conversation", who.conversation)];
    const { sources } = who;
    if (sources != null) add(sources);
  });
  return (sources: unknown) => say(() => add(sources));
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
