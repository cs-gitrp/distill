import type { Metadata } from "next";
import { Lost } from "@/components/lost/Lost";

export const metadata: Metadata = { title: "No such page" };

export default function Page() {
  return <Lost />;
}
