import type { Metadata } from "next";
import { Logbook } from "@/components/logbook/Logbook";

export const metadata: Metadata = {
  title: "Logbook",
  description: "Every small model’s exam is written down before it runs, with the score it has to reach. The result comes after, good or bad.",
};

export default function Page() {
  return <Logbook />;
}
