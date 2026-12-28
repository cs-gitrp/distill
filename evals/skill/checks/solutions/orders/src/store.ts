/** Accounts, threads and answers, in one file. */
import { randomBytes } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { join } from "node:path";

export interface Answer {
  id: string;
  thread: string;
  question: string;
  text: string;
  thumbs?: "up" | "down";
  run?: string | undefined;
}

interface Data {
  accounts: Record<string, { name: string }>;
  threads: Record<string, { account: string }>;
  answers: Record<string, Answer>;
  /** Accounts that are deleted here and not yet at Distill. */
  toForget?: string[];
}

const folder = process.env.DATA_DIR ?? "data";
const file = join(folder, "orders.json");

export const data: Data = existsSync(file)
  ? JSON.parse(readFileSync(file, "utf8"))
  : { accounts: {}, threads: {}, answers: {} };

export function save(): void {
  mkdirSync(folder, { recursive: true });
  writeFileSync(`${file}.new`, JSON.stringify(data, null, 2));
  renameSync(`${file}.new`, file);
}

export function newId(kind: string): string {
  return `${kind}_${randomBytes(8).toString("hex")}`;
}

export function answersOf(thread: string): Answer[] {
  return Object.values(data.answers).filter((answer) => answer.thread === thread);
}

export function deleteAccount(id: string): boolean {
  if (!data.accounts[id]) return false;
  delete data.accounts[id];
  for (const [thread, { account }] of Object.entries(data.threads)) {
    if (account !== id) continue;
    for (const answer of answersOf(thread)) delete data.answers[answer.id];
    delete data.threads[thread];
  }
  (data.toForget ??= []).push(id);
  save();
  return true;
}
