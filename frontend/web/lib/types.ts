export type Entry = {
  seq: number;
  at: string;
  kind: "preregister" | "result" | "decision" | "lesson" | "denied";
  body: Record<string, unknown>;
  prev: string;
  hash: string;
};
