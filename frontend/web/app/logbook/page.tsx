import type { Metadata } from "next";
import { Logbook } from "@/components/logbook/Logbook";

export const metadata: Metadata = {
  title: "Logbook",
  description: "From 24 December 2026 every test is written down before it runs, with the score it has to reach. The result comes after, good or bad.",
};

export default function Page() {
  return <Logbook />;
}
