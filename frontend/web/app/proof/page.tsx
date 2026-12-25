import type { Metadata } from "next";
import { existsSync, readFileSync } from "node:fs";
import { Proof } from "@/components/proof/Proof";
import book from "@/data/ledger.json";
import data from "@/data/proof.json";
import { read } from "@/lib/ledger";
import type { Card } from "@/lib/proof";
import { day } from "@/lib/format";

export const metadata: Metadata = {
  title: "Proof",
  description: "The evidence for one switch: what was announced before the test, what came out, and who approved it.",
};

const SLICE = "documind/rewrite";
const SAMPLE = ".next/sample-card.json"; // to try the page with made-up cards on the development server, never in a build

export default function Page() {
  let cards = data.cards as unknown as Card[];
  let ledger = book.map(read);
  if (process.env.NODE_ENV === "development" && existsSync(SAMPLE)) {
    const sample = JSON.parse(readFileSync(SAMPLE, "utf-8"));
    cards = sample.card ? [sample.card] : [];
    ledger = sample.plan ? [...ledger, sample.plan] : ledger;
  }
  const plan = ledger.findLast((e) => e.kind === "preregister" && e.body.slice === SLICE) ?? null;
  const card = cards.findLast((c) => c.slice === SLICE && c.announced.entry === plan?.seq) ?? null;
  const yes = card && ledger.findLast((e) => e.kind === "decision" && e.body.approved === card.hash);
  return <Proof name="Rewrite a follow-up question" plan={plan} card={card} approved={yes ? `By ${String(yes.body.by)} on ${day(yes.at.slice(0, 10))}.` : null} />;
}
