import { number } from "./replay.ts";
import type { Entry } from "./types.ts";

export type Gate = { name: string; value: number | null; limit: string; ok: boolean | null };
export type Rule = { margin: number; cost: number; latency: number; control_gap: number | null };
export type Answer = "promote" | "reject" | "cant_tell";
export type Measure = { student: number | null; original: number | null; unit: string; source: string };
/** What backend/evals/src/distill_evals/card.py makes. */
export type Card = {
  slice: string;
  student: string;
  original: string;
  announced: { entry: number; at: string; hash: string; plan: Record<string, unknown> };
  measured_at: string;
  rule: Rule;
  answer: Answer;
  quality: { n: number; mean: number; low: number; high: number; discordant: number };
  gates: Gate[];
  more_goldens: number;
  numbers: Record<string, Measure>;
  must_pass: { asked: number; must: number; failed: Record<string, string>; failed_only_reported: Record<string, string> };
  failures: { count: number; shown: Record<string, unknown>[] };
  caveats: string[];
  hash: string;
};

/** Each condition in everyday words, in the order they are judged. Every one has to hold. */
export const PLAIN: Record<string, string> = {
  quality: "Finds what the giant finds",
  "finds the exact answer": "Finds the exact answer too",
  "knows when an opinion is asked": "Knows when an opinion is asked",
  "sees the questions that ask for an opinion": "Sees the few that do ask for one",
  "the exam catches a wrong model": "The exam catches a wrong model",
  "must-pass cases": "Gets every must-pass case right",
  "solved in every try": "Solves it on every try",
  "cost against the current model": "Costs far less",
  "p95 latency against the current model": "Is not slower",
  "red team": "Falls for no new attack",
  "judge checked against people": "Is scored by a rule people trust",
};
/** What the first student will be judged on, known before anything is announced: evals/bars/2026-12-25-phase1-l4-method.json and -added-1.json. */
export const CONDITIONS = Object.keys(PLAIN).filter((n) => n !== "solved in every try" && n !== "red team");
export const RULE: Rule = { margin: 0.03, cost: 1 / 3, latency: 1.1, control_gap: 0.1 };
export const EXTRA_MARGIN = 0.05;

/** Where the line is, from the rule itself, so that the words can't say another number than the one that decided. */
export function limit(name: string, rule = RULE, extra = EXTRA_MARGIN, must?: number): string {
  const points = (share: number) => `${+(share * 100).toFixed(1)} points`;
  const times = (x: number) => (Math.abs(x - 1 / 3) < 0.001 ? "a third of the giant’s cost" : `${+x.toFixed(3)} times the giant’s cost`);
  return (
    {
      quality: `at most ${points(rule.margin)} behind, 95% sure`,
      "finds the exact answer": `at most ${points(extra)} behind, 95% sure`,
      "knows when an opinion is asked": `at most ${points(extra)} behind, 95% sure`,
      "sees the questions that ask for an opinion": "nearer to the giant than to a model that never does",
      "the exam catches a wrong model": `one that is wrong on purpose ends ${points(rule.control_gap ?? 0)} behind, or more`,
      "must-pass cases": must ? `all ${must} of them` : "all of them",
      "solved in every try": `at most ${points(rule.margin + 0.02)} behind`,
      "cost against the current model": `at most ${times(rule.cost)}`,
      "p95 latency against the current model": `at most ${+rule.latency.toFixed(3)} times the giant’s time`,
      "red team": "none that only the new one falls for",
      "judge checked against people": "only when a model does the scoring",
    }[name] ?? ""
  );
}

export const points = (share: number) => {
  const p = share * 100;
  return `${p < 0 ? "−" : p > 0 ? "+" : ""}${Math.abs(p).toFixed(1)}`;
};

/** The answer in words, and what it means for the job. */
export function verdict(c: Card): { word: string; tone: "good" | "bad" | "open"; says: string } {
  const margin = +(c.rule.margin * 100).toFixed(1);
  const failed = c.gates.filter((g) => g.ok === false && g.name !== "must-pass cases").map((g) => `“${PLAIN[g.name] ?? g.name}”`);
  const wrong = Object.keys(c.must_pass?.failed ?? {}).length;
  if (c.answer === "promote")
    return { word: "PROVED", tone: "good", says: `Not worse by more than ${margin} points: at worst ${points(c.quality.low)}. Every other condition is met too.` };
  const open = c.gates.filter((g) => g.ok === null).map((g) => `“${PLAIN[g.name] ?? g.name}”`);
  if (c.answer === "reject") {
    const close = open.length ? ` ${number(open.length)} more ${open.length === 1 ? "is" : "are"} too close to call.` : "";
    const cases = wrong ? `${number(wrong)} of the ${c.must_pass.must} questions nobody may miss came out wrong. ` : "";
    const rest = failed.length ? `${wrong ? "Also not met" : "Not met"}: ${failed.join(", ")}.` : "";
    return { word: "NOT GOOD ENOUGH", tone: "bad", says: `${cases}${rest}${close} The giant keeps the job.`.replace(/\s+/g, " ") };
  }
  const more = c.more_goldens ? ` About ${c.more_goldens} more questions would settle the first.` : "";
  return { word: "CAN'T TELL", tone: "open", says: `Not settled: ${open.join(", ")}.${more} Until then the giant keeps the job.` };
}

export function reading(g: Gate, must?: number): string {
  if (g.value === null) return g.name === "judge checked against people" && g.ok ? "no judge used" : "not measured";
  if (["quality", "solved in every try", "finds the exact answer", "knows when an opinion is asked"].includes(g.name)) return `${points(g.value)} points at worst`;
  if (g.name === "sees the questions that ask for an opinion") return `${Math.round(g.value * 100)}% of the giant’s lead`;
  if (g.name === "the exam catches a wrong model") return `${points(-g.value)} points`;
  if (g.name === "must-pass cases") return must ? `${Math.round(g.value * must)} of ${must} right` : `${Math.floor(g.value * 1000) / 10}% passed`;
  if (g.name.includes("against the current model")) return `${g.value < 0.1 ? g.value.toFixed(3) : g.value.toFixed(2)} times the giant’s`;
  return String(g.value);
}

/** A measured number the way it is said. A card keeps four decimals of a share, so more than whole percents could be rounded twice. */
export const amount = (value: number | null, unit: string) =>
  value === null ? "–" : unit === "share of questions" ? `${Math.round(value * 100)}%` : String(value);

/** What came of the students so far, newest last, in one or two sentences. */
export function told(answers: Answer[]): string {
  const n = answers.length;
  if (!n) return "Its first real student hasn’t sat the exam yet. The result goes up here, whichever way it goes.";
  const which = ["first", "second", "third", "fourth", "fifth"][n - 1] ?? `${n}th`;
  const last = { promote: "passed", reject: "failed, so nothing changed", cant_tell: "was too close to call, so nothing changed" }[answers.at(-1)!];
  const before = answers.slice(0, -1).filter((a) => a === "promote").length;
  const earlier = n === 2 ? ` The one before it ${before ? "passed" : "didn’t pass"}.` : n > 2 ? ` Of the ${n - 1} before it, ${before || "none"} passed.` : "";
  return `Its ${which} real student ${last}.${earlier}`;
}

/** What is tried before anybody trains a model, from the logbook: the last word about each. */
export type Step = { rung: number; name: string; asks: string; says: string; ok: "true" | "false" | "wait"; seq: number };
const RUNGS: Record<number, [string, string]> = {
  1: ["A cheaper model, ready made", "Does somebody sell one that does the job for a third of the price?"],
  2: ["Better instructions", "Can the small one do it untrained, if it is asked better?"],
};
export function steps(book: Entry[], slice: string): Step[] {
  return Object.entries(RUNGS).flatMap(([n, [name, asks]]) => {
    const about = book.findLast((e) => e.body.slice === slice && e.body.rung === +n && (e.kind === "decision" || e.kind === "preregister"));
    if (!about) return [];
    const result = about.kind === "preregister" ? book.findLast((e) => e.kind === "result" && e.body.of === about.seq) : about;
    const came = { passed: "good enough", missed: "not good enough", undecided: "can’t tell", stopped: "stopped", skipped: "not asked yet" }[String(result?.body.outcome)];
    return [{ rung: +n, name, asks, says: came ?? "no result yet", ok: came === "good enough" ? "true" : came === "not good enough" ? "false" : "wait", seq: (result ?? about).seq } as Step];
  });
}

/** Who said yes to this card, and whether that still holds: the last decision about it counts. */
export function standing(card: Card | null, book: Entry[]): { by: string; at: string; ended: { at: string; why: string } | null } | null {
  const about = book.filter((e) => card && e.kind === "decision" && (e.body.approved === card.hash || e.body.rolled_back === card.hash));
  const yes = about.find((e) => e.body.approved);
  if (!yes) return null;
  const end = about.find((e) => e.body.rolled_back); // for good: the server never lets that card in again
  return { by: String(yes.body.by), at: yes.at, ended: end ? { at: end.at, why: String(end.body.why) } : null };
}
