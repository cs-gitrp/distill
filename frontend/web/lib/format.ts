export type Currency = "INR" | "USD";

/** Money as people read it: ₹1,23,456, ₹12.40, ₹0.0312. Small amounts keep three figures that mean something. */
export function money(usd: number, currency: Currency, rate: number): string {
  const v = currency === "INR" ? usd * rate : usd;
  const sign = currency === "INR" ? "₹" : "$";
  const digits = v === 0 || v >= 1000 ? 0 : v >= 1 ? 2 : Math.min(6, 2 - Math.floor(Math.log10(v)));
  return sign + v.toLocaleString(currency === "INR" ? "en-IN" : "en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** Hindi letters need more room above and below, and a screen reader the right voice. */
export const tongue = (text: string) => (/\p{Script=Devanagari}/u.test(text) ? "hi" : undefined);

export const count = (n: number) => n.toLocaleString("en-IN");

export function day(iso: string): string {
  return new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "Asia/Kolkata" });
}
