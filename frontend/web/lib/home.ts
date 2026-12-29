/** One line that went in and nearly the same line that came out. */
export type Pair = { asked: string; said: string };

const bare = (w: string) => w.toLowerCase().replace(/[^\p{L}\p{M}\p{N}]/gu, ""); // the vowel signs of Hindi are marks

/** Which words of the old line are gone and which of the new line are new, by their place. */
export function changed(t: Pair): { gone: number[]; fresh: number[] } {
  const [a, b] = [t.asked, t.said].map((x) => x.split(/\s+/).map(bare)) as [string[], string[]];
  const d = [...a, ""].map((_, i) => [...b, ""].map((_, j) => (i && j ? 0 : i + j)));
  for (let i = 1; i <= a.length; i++)
    for (let j = 1; j <= b.length; j++) d[i]![j] = a[i - 1] === b[j - 1] ? d[i - 1]![j - 1]! : 1 + Math.min(d[i - 1]![j - 1]!, d[i - 1]![j]!, d[i]![j - 1]!);
  const [gone, fresh]: [number[], number[]] = [[], []];
  let [i, j] = [a.length, b.length];
  while (i > 0 || j > 0) {
    const same = i > 0 && j > 0 && a[i - 1] === b[j - 1];
    const swapped = i > 0 && j > 0 && d[i]![j] === d[i - 1]![j - 1]! + 1;
    const out = !same && i > 0 && d[i]![j] === d[i - 1]![j]! + 1;
    if (!same && (out || swapped)) gone.unshift(i - 1);
    if (!same && !out) fresh.unshift(j - 1);
    if (same || out || swapped) i--;
    if (!out) j--;
  }
  return { gone, fresh };
}
