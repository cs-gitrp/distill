"use client";
import { Slipped } from "@/components/lost/Slipped";

export default function Broken({ reset }: { error: Error; reset: () => void }) {
  return <Slipped again={reset} />;
}
