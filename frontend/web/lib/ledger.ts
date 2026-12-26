import type { Entry } from "./types.ts";

export type Line = { text: string; hash: string };
/** What the first entry carries, as nothing came before it. */
export const START = "0".repeat(64);

export async function fingerprint(text: string): Promise<string> {
  const bytes = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(bytes)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

/** The entry, read from the very text its hash was made from: what is shown is what is checked. */
export function read(line: Line): Entry {
  const [seq, at, kind, body, prev] = JSON.parse(line.text) as [number, string, Entry["kind"], Entry["body"], string];
  return { seq, at, kind, body, prev, hash: line.hash };
}

/** Checks one entry: its hash fits its text, and it names the hash of the entry before it. */
export async function holds(lines: Line[], i: number): Promise<boolean> {
  const line = lines[i]!;
  return (await fingerprint(line.text)) === line.hash && read(line).prev === (lines[i - 1]?.hash ?? START);
}
