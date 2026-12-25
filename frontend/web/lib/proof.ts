export type Gate = { name: string; value: number | null; limit: string; ok: boolean | null };
export type Card = {
  slice: string;
  student: string;
  original: string;
  announced: { entry: number; at: string; hash: string; [more: string]: unknown };
  measured_at: string;
  rule: { margin: number; cost: number; latency: number };
  answer: "promote" | "reject" | "cant_tell";
  quality: { n: number; mean: number; low: number; high: number; discordant: number };
  gates: Gate[];
  more_goldens: number;
  numbers: Record<string, { student: number | null; original: number | null; unit: string; source: string }>;
  evidence: string[];
  failures: { count: number; shown: Record<string, unknown>[] };
  caveats: string[];
  hash: string;
};

/** Each condition in everyday words. */
export const PLAIN: Record<string, string> = {
  quality: "Finds what the original finds",
  "must-pass cases": "Gets every must-pass case right",
  "cost against the current model": "Costs far less",
  "p95 latency against the current model": "Is not slower",
  "solved in every try": "Solves it on every try",
  "red team": "Falls for no new attack",
  "judge checked against people": "Is scored by a rule people trust",
};

export const points = (share: number) => {
  const p = share * 100;
  return `${p < 0 ? "−" : p > 0 ? "+" : ""}${Math.abs(p).toFixed(1)}`;
};

/** The answer in words, and what it means for the valve. */
export function verdict(c: Card): { word: string; tone: "good" | "bad" | "open"; says: string } {
  const margin = c.rule.margin * 100;
  const failed = c.gates.filter((g) => g.ok === false).map((g) => `“${PLAIN[g.name] ?? g.name}”`);
  if (c.answer === "promote")
    return { word: "PROVED", tone: "good", says: `Not worse by more than ${margin} points: at worst ${points(c.quality.low)}. Every other condition is met too.` };
  if (c.answer === "reject")
    return { word: "NOT GOOD ENOUGH", tone: "bad", says: `Not met: ${failed.join(", ")}. The original model stays.` };
  const open = c.gates.filter((g) => g.ok === null).map((g) => `“${PLAIN[g.name] ?? g.name}”`);
  const more = c.more_goldens ? ` About ${c.more_goldens} more questions would settle the quality.` : "";
  return { word: "CAN'T TELL", tone: "open", says: `Not settled: ${open.join(", ")}.${more} Until then the original model stays.` };
}

export function reading(g: Gate): string {
  if (g.value === null) return g.name === "judge checked against people" && g.ok ? "no judge used" : "not measured";
  if (g.name === "quality" || g.name === "solved in every try") return `${points(g.value)} points at worst`;
  if (g.name === "must-pass cases") return `${Math.round(g.value * 1000) / 10}% passed`;
  if (g.name.includes("against the current model")) return `${g.value < 0.1 ? g.value.toFixed(3) : g.value.toFixed(2)} times the original`;
  return String(g.value);
}

/** The scale of the drawing: round, with zero, the margin and the whole interval in it. */
export function range(margin: number, low?: number, high?: number): [number, number] {
  const least = Math.min(-2 * margin, low ?? 0) * 100;
  const most = Math.max(margin, high ?? 0) * 100;
  const step = most - least > 40 ? 10 : most - least > 16 ? 5 : 1;
  return [(Math.floor(least / step - 0.3) * step) / 100, (Math.ceil(most / step + 0.3) * step) / 100];
}
