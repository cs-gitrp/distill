import { PLAIN } from "./proof.ts";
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
/** In the order somebody would ask for them. The rest is small print. */
const NAMES: Record<string, string> = {
  why: "Why",
  hypothesis: "We expect",
  bar: "Has to reach",
  decision_rule: "How it is decided",
  eval: "Measured by",
  data: "Data",
  training: "Training",
  stops: "When it stops",
  baselines: "Compared with",
  metrics: "Measured",
  evidence: "Where to look",
  slice: "The job",
  rung: "Step before training",
  on: "Asked",
  original: "The model of today",
  limits: "The limits",
  rule: "The rule",
  search: "The search",
  looked_at: "Looked at",
  lists: "From these lists",
  prices: "Prices",
  places: "Results that count",
  extra_margin: "Margin for the rest",
  dataset: "Fingerprint of the data",
  cases: "Fingerprint of the must-pass cases",
  bars: "The bars",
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

/** What a result comes down to, in sentences, where its numbers would only be a heap. */
export function short(e: Entry): string | null {
  const m = e.body.metrics as Record<string, unknown> | undefined;
  if (e.kind !== "result" || !m) return null;
  const gates = (m.gates ?? m.conditions) as { name?: string; ok: boolean | null }[] | undefined;
  const spared = m.calls_that_no_longer_need_the_original as Record<string, number> | undefined;
  if (spared) {
    const pair = String(m.chosen_without_empty_pairs ?? m.chosen);
    const share = spared[pair.split(",")[0]!];
    const note = String(m.note ?? "");
    return `The pair that passed is “${pair}”. It spares the original ${say(share ? Math.round(share * 1000) / 10 : 0)}% of the calls. ${note.charAt(0).toUpperCase()}${note.slice(1)}${note ? "." : ""}`.trim();
  }
  if (!gates?.every((g) => g.name)) return null;
  const which = (ok: boolean | null) => gates.filter((g) => g.ok === ok).map((g) => `“${PLAIN[g.name!] ?? CONDITION[g.name!] ?? tidy(g.name!)}”`);
  const [no, open, yes] = [which(false), which(null), which(true)];
  const n = (m.quality as { n?: number } | undefined)?.n;
  return [n && `${n} questions.`, no.length && `Not met: ${no.join(", ")}.`, open.length && `Can’t tell: ${open.join(", ")}.`, yes.length && `Met: ${yes.join(", ")}.`].filter(Boolean).join(" ");
}
/** The conditions of the steps before training have shorter names: backend/evals/src/distill_evals/rungs.py. */
const CONDITION: Record<string, string> = {
  about: PLAIN.quality!,
  exact: PLAIN["finds the exact answer"]!,
  opinion: PLAIN["knows when an opinion is asked"]!,
  cost: PLAIN["cost against the current model"]!,
  "p95 time": PLAIN["p95 latency against the current model"]!,
};

/** Everything else the entry says, as a plain name and its text, or a list of them, `without` some of its fields. `small`
 *  is what only somebody who checks the entry reads: numbers, settings and fingerprints. */
export function rest(e: Entry, without: string[] = []): { name: string; says: string | string[]; small: boolean }[] {
  const order = Object.keys(NAMES);
  const place = (k: string) => (order.indexOf(k) + order.length + 1) % (order.length + 1); // what has no name comes last
  const told = short(e);
  const all = Object.entries(e.body)
    .filter(([k]) => k !== HEADLINE[e.kind] && !without.includes(k))
    .sort(([a], [b]) => place(a) - place(b))
    .map(([k, v]) => ({
      name: NAMES[k] ?? tidy(k),
      says: Array.isArray(v) && v.some((x) => x && typeof x === "object") ? v.map((x) => offer(x) ?? say(x)) : say(v),
      small: (k === "metrics" && told !== null) || !(place(k) <= order.indexOf("evidence") || k in LINKED || (typeof v === "string" && / .* .* /.test(v))),
    }));
  return told ? [{ name: "In short", says: told, small: false }, ...all] : all;
}
/** They point at another entry, or at a proof. */
const LINKED = { of: 1, corrects: 1, approved: 1, rolled_back: 1 };

/** A model somebody sells, and why it wasn't asked. */
function offer(v: unknown): string | null {
  const { model, provider, via, cost, in_the_way: why } = v as { model?: string; provider?: string; via?: string | null; cost?: number; in_the_way?: string[] };
  if (!model || !provider || typeof cost !== "number" || !Array.isArray(why)) return null;
  return `${model} from ${provider}${via ? ` through ${via}` : ""}, ${Math.round(cost * 100)}% of today’s price or more. ${why.length ? `In the way: ${why.join("; ")}.` : "Nothing in the way."}`;
}

const tidy = (key: string) => (key.charAt(0).toUpperCase() + key.slice(1)).replaceAll("_", " ");
function say(v: unknown): string {
  if (Array.isArray(v)) return v.map(say).join("; ") || "none";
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
  if (to === headline(e)) return text; // nothing was changed: a result is shown in other words than it is stored
  const key = JSON.stringify(HEADLINE[e.kind]);
  return text.replace(`${key}:${JSON.stringify(e.body[HEADLINE[e.kind]])}`, () => `${key}:${JSON.stringify(to)}`);
}
