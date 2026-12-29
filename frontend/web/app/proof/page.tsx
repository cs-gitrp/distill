import type { Metadata } from "next";
import { existsSync, readFileSync } from "node:fs";
import { Proof } from "@/components/proof/Proof";
import book from "@/data/ledger.json";
import data from "@/data/proof.json";
import { read } from "@/lib/ledger";
import { standing, steps, type Card } from "@/lib/proof";

export const metadata: Metadata = {
  title: "Proof",
  description: "The evidence for one switch: what was announced before the test, what came out, and who approved it.",
};

const SLICE = "documind/rewrite";
const SAMPLE = ".next/sample-proof.json"; // { cards, ledger }: made up, to try the page on the development server, never in a build

export default function Page() {
  let cards = data.cards as unknown as Card[];
  let ledger = book.map(read);
  if (process.env.NODE_ENV === "development" && existsSync(SAMPLE)) ({ cards, ledger } = JSON.parse(readFileSync(SAMPLE, "utf-8")));
  const plan = ledger.findLast((e) => e.kind === "preregister" && e.body.slice === SLICE && !e.body.rung) ?? null;
  const mine = cards.filter((c) => c.slice === SLICE);
  const card = mine.findLast((c) => c.announced.entry === plan?.seq) ?? null;
  return <Proof name="Rewrite a follow-up question" steps={steps(ledger, SLICE)} plan={plan} card={card} earlier={mine.filter((c) => c !== card)} yes={standing(card, ledger)} />;
}
