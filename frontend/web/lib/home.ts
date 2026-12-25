import type { Run } from "./replay";
import type { Cut, Still } from "./types";

export type Job = { id: string; name: string; does: string; calls: number; usd: number; share: number };

/** The kinds of call in the recording by what they cost, dearest first. What was not sorted comes last. */
export function jobs(still: Still): Job[] {
  const all = still.cuts.reduce((sum, c) => sum + c.usd, 0);
  const last = (c: Cut) => (c.id === "loose" ? 1 : 0);
  return [...still.cuts]
    .sort((a, b) => last(a) - last(b) || b.usd - a.usd)
    .map(({ id, name, does, calls, usd }) => ({ id, name, does, calls, usd, share: all ? usd / all : 0 }));
}

export type Tiny = { asked: string; said: string; in: number; out: number };

/** The shortest rewording in the recording: a question that went in and nearly the same question that came out. */
export function tiny(runs: Run[]): Tiny | null {
  const all = runs
    .flatMap((r) => r.steps)
    .filter((s) => (s.cut === "rewrite" || s.cut === "rephrase") && s.query && s.said && !s.cut_short)
    .map((s) => ({ asked: s.query!.trim(), said: s.said!.trim(), in: s.in, out: s.out }))
    .filter((s) => s.said.length < 90 && s.asked.length < 90 && changed(s).length > 0 && Math.abs(words(s.asked) - words(s.said)) < 3);
  return all.sort((a, b) => changed(a).length - changed(b).length || a.asked.length - b.asked.length)[0] ?? null;
}

const words = (t: string) => t.split(/\s+/).length;
const bare = (w: string) => w.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");

/** Which words of the answer were not in the question, by their place. */
export function changed(t: Pick<Tiny, "asked" | "said">): number[] {
  const had = new Set(t.asked.split(/\s+/).map(bare));
  return t.said.split(/\s+/).flatMap((w, i) => (had.has(bare(w)) ? [] : [i]));
}

/** Questions of the recording, short enough to read while they fall. */
export function questions(runs: Run[], longest = 58): string[] {
  const all = runs.flatMap((r) => [r.question, ...r.steps.map((s) => s.query ?? "")]).filter((q) => q && q.length <= longest);
  return [...new Set(all)];
}
