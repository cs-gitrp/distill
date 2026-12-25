import type { Entry } from "./types.ts";

export const STAMPS: Record<Entry["kind"], string> = {
  preregister: "Announced before",
  result: "Result",
  decision: "Decided",
  lesson: "Lesson",
  denied: "Refused",
};
/** The sentence of an entry, and the key it is stored under. */
export const HEADLINE: Record<Entry["kind"], string> = { preregister: "experiment", result: "outcome", decision: "decision", lesson: "lesson", denied: "action" };
const NAMES: Record<string, string> = {
  hypothesis: "We expect",
  data: "Data",
  eval: "Measured by",
  bar: "Has to reach",
  decision_rule: "How it is decided",
  slice: "The job",
  dataset: "Fingerprint of the data",
  rule: "The limits",
  places: "Results that count",
  metrics: "Measured",
  evidence: "Where to look",
  why: "Why",
  of: "Answers entry",
  corrects: "Corrects entry",
  card: "Fingerprint of the proof",
  approved: "Yes to the proof",
  rolled_back: "Ends the yes to",
};

export function headline(e: Entry): string {
  const said = String(e.body[HEADLINE[e.kind]] ?? "");
  return e.kind === "result" ? { passed: "It passed", missed: "It missed the bar", undecided: "Can't tell yet", stopped: "It was stopped" }[said] ?? said : said;
}

/** Everything else the entry says, as plain name and text, `without` some of its fields. */
export function rest(e: Entry, without: string[] = []): [string, string][] {
  return Object.entries(e.body)
    .filter(([k]) => k !== HEADLINE[e.kind] && !without.includes(k))
    .map(([k, v]) => [NAMES[k] ?? tidy(k), say(v)]);
}

const tidy = (key: string) => (key.charAt(0).toUpperCase() + key.slice(1)).replaceAll("_", " ");
function say(v: unknown): string {
  if (Array.isArray(v)) return v.map(say).join("; ");
  if (typeof v === "number") return String(Math.round(v * 1e4) / 1e4);
  if (typeof v === "boolean" || v === null) return v ? "yes" : v === null ? "none" : "no";
  if (v && typeof v === "object") return Object.entries(v).map(([k, x]) => `${k.replaceAll("_", " ")}: ${say(x)}`).join("; ");
  return String(v);
}

/** Splits a text at paths of files in the repository, so they can be links. */
export function paths(text: string): { text: string; path?: string }[] {
  return text
    .split(/((?:evals|results|docs|adr|backend|config)\/[\w./-]*\w)/)
    .filter(Boolean)
    .map((t) => (/^(evals|results|docs|adr|backend|config)\//.test(t) ? { text: t, path: t } : { text: t }));
}

/** The entry's stored text with its sentence changed, the way a forger would. */
export function forge(text: string, e: Entry, to: string): string {
  const key = JSON.stringify(HEADLINE[e.kind]);
  return text.replace(`${key}:${JSON.stringify(e.body[HEADLINE[e.kind]])}`, () => `${key}:${JSON.stringify(to)}`);
}
