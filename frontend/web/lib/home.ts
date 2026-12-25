import { said, type Run } from "./replay.ts";

export type Tiny = { asked: string; said: string; in: number; out: number };

/** The shortest rewording in the recording: a line that went in and nearly the same line that came out. A follow-up put
 *  in full words is the job Distill starts with, so one of those comes before a rephrased search. */
export function tiny(runs: Run[]): Tiny | null {
  const all = runs
    .flatMap((r) => r.steps)
    .filter((s) => s.query && !s.cut_short)
    .map((s) => {
      const it = said(s);
      return { kind: s.kind, asked: s.query!.trim(), said: it.kind === "text" ? it.text.trim() : "", in: s.in, out: s.out };
    })
    .filter((s) => s.said && s.said.length < 90 && s.asked.length < 90 && changed(s).count > 0);
  const best = (kind: string) => all.filter((s) => s.kind === kind).sort((a, b) => changed(a).count - changed(b).count || a.asked.length - b.asked.length)[0];
  return best("rewrite") ?? best("rephrase") ?? null;
}

const bare = (w: string) => w.toLowerCase().replace(/[^\p{L}\p{M}\p{N}]/gu, ""); // the vowel signs of Hindi are marks

/** How many words had to be put in, taken out or replaced, and which of the new line's words are new, by their place. */
export function changed(t: Pick<Tiny, "asked" | "said">): { count: number; fresh: number[] } {
  const [a, b] = [t.asked, t.said].map((x) => x.split(/\s+/).map(bare)) as [string[], string[]];
  const d = [...a, ""].map((_, i) => [...b, ""].map((_, j) => (i && j ? 0 : i + j)));
  for (let i = 1; i <= a.length; i++)
    for (let j = 1; j <= b.length; j++) d[i]![j] = a[i - 1] === b[j - 1] ? d[i - 1]![j - 1]! : 1 + Math.min(d[i - 1]![j - 1]!, d[i - 1]![j]!, d[i]![j - 1]!);
  const fresh: number[] = [];
  let [i, j] = [a.length, b.length];
  while (j > 0) {
    const same = i > 0 && a[i - 1] === b[j - 1];
    if (!same && i > 0 && d[i]![j] === d[i - 1]![j]! + 1) i--; // taken out
    else {
      if (!same) fresh.unshift(j - 1);
      if (same || (i > 0 && d[i]![j] === d[i - 1]![j - 1]! + 1)) i--; // kept, or put in the place of another
      j--;
    }
  }
  return { count: d[a.length]![b.length]!, fresh };
}

/** Questions of the recording, short enough to read while they fall. A small recording has too few of them, and then
 *  test questions fall too. */
export function falling(runs: Run[], more: string[], longest = 44, enough = 8): string[] {
  const all = [...new Set(runs.flatMap((r) => [r.question, ...r.steps.map((s) => s.query ?? "")]).filter((q) => q && q.length <= longest))];
  return all.length < enough ? [...new Set([...all, ...more])] : all;
}
