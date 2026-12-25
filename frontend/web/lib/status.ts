import type { Entry } from "./types.ts";

export type Status = { stage: "original" | "announced" | "failed" | "unsure" | "proved"; words: string; why: string };

/** Where a cut stands, read from the ledger and nothing else. The newest experiment about it decides. */
export function statusOf(cut: string, ledger: Entry[]): Status {
  const plan = ledger.findLast((e) => e.kind === "preregister" && e.body.slice === `documind/${cut}`);
  const lock = "The valve is locked: no small model has been proved for this cut.";
  if (!plan) return { stage: "original", words: "Original model", why: lock };
  const result = ledger.find((e) => e.kind === "result" && e.body.of === plan.seq);
  if (!result) {
    return { stage: "announced", words: "Test announced", why: "The valve is locked: the test is written down, the result isn't in." };
  }
  if (result.body.outcome === "passed") {
    return { stage: "proved", words: "Proved, waiting for a person", why: "Proved. It still takes a person to turn this one, on the proof sheet." };
  }
  return result.body.outcome === "missed"
    ? { stage: "failed", words: "Small model failed", why: "The valve is locked: the small model missed the bar set for it." }
    : { stage: "unsure", words: "Can't tell yet", why: "The valve is locked: too few questions to be sure." };
}
