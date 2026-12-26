import type { Metadata } from "next";
import { Replay } from "@/components/replay/Replay";

export const metadata: Metadata = {
  title: "Replay",
  description: "One question to an AI agent, call by call: what the model was given, what it said, how long it took and what it cost.",
};

export default function Page() {
  return <Replay />;
}
