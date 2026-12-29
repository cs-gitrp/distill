export type Step = {
  kind: string;
  name: string;
  at: number;
  first: number;
  took: number;
  in: number;
  out: number;
  usd: number;
  pages: number[];
  passages: number;
  query: string | null;
  said: string;
  cut_short: boolean;
};
export type Run = { id: string; question: string; steps: Step[] };
export type Recording = {
  recorded: string;
  /** Who really answered. In a rehearsal that is a far smaller model, and `giant` is false. */
  model: string;
  giant: boolean;
  price: { model: string; provider: string; seen: string };
  inr: { rate: number; seen: string };
  least: number;
  runs: Run[];
};

export const length = (r: Run) => Math.max(...r.steps.map((s) => s.at + s.took));

/** What a step looks like at one moment of the run: not started, working, saying (streamed), or done. */
export function stage(s: Step, now: number): { is: "waiting" | "working" | "saying" | "done"; share: number } {
  if (now < s.at) return { is: "waiting", share: 0 };
  if (now >= s.at + s.took) return { is: "done", share: 1 };
  if (now < s.at + s.first) return { is: "working", share: 0 };
  return { is: "saying", share: (now - s.at - s.first) / Math.max(0.001, s.took - s.first) };
}

/** Money is counted when a call has finished, which is when its tokens are known. */
export const spent = (r: Run, now: number) => r.steps.reduce((sum, s) => sum + (now >= s.at + s.took ? s.usd : 0), 0);

export type Said =
  | { kind: "text"; text: string }
  | { kind: "searches"; list: string[] }
  | { kind: "checks"; list: { supported: string; evidence: string }[] }
  | { kind: "nothing" };

/** Reads a reply the way the app does. What doesn't fit is shown as the plain text it is. */
export function said(s: Step): Said {
  if (!s.said) return { kind: "nothing" };
  try {
    const data = JSON.parse(s.said) as { question?: unknown; sub_questions?: unknown; results?: unknown };
    if (typeof data.question === "string") return { kind: "text", text: data.question };
    if (Array.isArray(data.sub_questions)) return { kind: "searches", list: data.sub_questions.map(String) };
    if (Array.isArray(data.results))
      return { kind: "checks", list: data.results.map((r: Record<string, unknown>) => ({ supported: String(r.supported ?? "?"), evidence: String(r.evidence ?? "") })) };
  } catch {
    // not JSON: an ordinary answer
  }
  return { kind: "text", text: s.said };
}

export type Line = { item: boolean; parts: { text: string; bold: boolean }[] };
/** An answer comes with marks for bold words and lists. Read here, so that nobody sees the marks themselves. */
export const lines = (text: string): Line[] =>
  text.split(/\s*\n\s*/).filter(Boolean).map((line) => ({
    item: /^[-*•] /.test(line),
    parts: line.replace(/^[-*•] /, "").split(/(\*\*.+?\*\*)/).filter(Boolean).map((t) => ({ text: t.replaceAll("**", ""), bold: t.length > 4 && t.startsWith("**") && t.endsWith("**") })),
  }));

const VERDICTS = [["yes", "backed"], ["partial", "partly backed"], ["no", "not backed"]] as const;
/** The verdicts of a check counted, as one short sentence. */
export function counted(list: { supported: string }[]): string {
  const parts = VERDICTS.map(([is, name]) => [list.filter((c) => c.supported === is).length, name] as const).filter(([n]) => n);
  return `${list.length} ${list.length === 1 ? "claim" : "claims"} checked${parts.length ? `: ${parts.map(([n, name]) => `${n} ${name}`).join(", ")}` : ""}.`;
}

/** What the model was handed, in one line; `pages` says where the passages stand as well. */
export function given(s: Step, pages = true): string {
  if (s.kind === "translate") return "the question";
  if (s.kind === "rewrite") return `the conversation so far, and “${s.query}”`;
  if (s.query) return `“${s.query}”`;
  if (s.passages) return `${s.passages} ${s.passages === 1 ? "passage" : "passages"}${pages && s.pages.length ? ` from page${s.pages.length > 1 ? "s" : ""} ${list(s.pages)}` : ""}`;
  return "the question";
}
const list = (n: number[]) => (n.length < 2 ? String(n[0]) : `${n.slice(0, -1).join(", ")} and ${n.at(-1)}`);

export const clock = (s: number) => (s < 60 ? `${s.toFixed(1)} s` : `${Math.floor(s / 60)} min ${String(Math.floor(s % 60)).padStart(2, "0")} s`);

const NUMBERS = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve"];
/** Small numbers as words, to start a sentence with. */
export const number = (n: number) => NUMBERS[n] ?? String(n);
