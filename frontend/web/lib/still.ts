import type { Still } from "./types.ts";

/** What has run through the still up to a moment of the recording. */
export type Level = { calls: number[]; usd: number[]; next: number };

export const empty = (cuts: number): Level => ({ calls: Array(cuts).fill(0), usd: Array(cuts).fill(0), next: 0 });

/** Adds every call up to `at` seconds to the level and returns the ones that were new. */
export function advance(level: Level, still: Still, at: number): number[] {
  const fresh: number[] = [];
  while (level.next < still.stream.length && still.stream[level.next]![0] <= at) {
    const [, cut, tokensIn, tokensOut] = still.stream[level.next]!;
    level.calls[cut] = (level.calls[cut] ?? 0) + 1;
    level.usd[cut] = (level.usd[cut] ?? 0) + (tokensIn * still.price.in + tokensOut * still.price.out) / 1e6;
    fresh.push(level.next++);
  }
  return fresh;
}

export const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);

/** The end of a round scale that holds `value` with some room: 1, 2, 2.5 or 5 times a power of ten. */
export function scale(value: number): number {
  if (!(value > 0)) return 1;
  const unit = 10 ** Math.floor(Math.log10(value));
  return ([1, 2, 2.5, 5, 10].find((k) => k * unit >= value * 1.05) ?? 20) * unit;
}

export type Currency = "INR" | "USD";

/** Money as people read it: ₹1,23,456, ₹12.40, ₹0.0312. Small amounts keep three figures that mean something. */
export function money(usd: number, currency: Currency, rate: number): string {
  const v = currency === "INR" ? usd * rate : usd;
  const sign = currency === "INR" ? "₹" : "$";
  const digits = v === 0 || v >= 1000 ? 0 : v >= 1 ? 2 : Math.min(6, 2 - Math.floor(Math.log10(v)));
  return sign + v.toLocaleString(currency === "INR" ? "en-IN" : "en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

export const count = (n: number) => n.toLocaleString("en-IN");

export function day(iso: string): string {
  return new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "Asia/Kolkata" });
}

export function stamp(iso: string): string {
  const time = new Date(iso).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", timeZone: "Asia/Kolkata" });
  return `${day(iso)}, ${time} IST`;
}
