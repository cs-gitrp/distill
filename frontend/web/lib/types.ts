/** One call of the recording: seconds since the start, which cut, tokens in, tokens out, milliseconds. */
export type Call = [at: number, cut: number, tokensIn: number, tokensOut: number, ms: number];

export type Cut = {
  id: string;
  name: string;
  does: string;
  calls: number;
  in: number;
  out: number;
  median_ms: number;
  usd: number;
};

export type Still = {
  label: string;
  recorded: string;
  minutes: number;
  runs: number;
  calls: number;
  price: { model: string; provider: string; in: number; out: number; seen: string; source: string };
  inr: { rate: number; seen: string; source: string };
  cuts: Cut[];
  stream: Call[];
};

export type Entry = {
  seq: number;
  at: string;
  kind: "preregister" | "result" | "decision" | "lesson" | "denied";
  body: Record<string, unknown>;
  prev: string;
  hash: string;
};
