import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { needed, pick, plain, said, type Case } from "../lib/lesson.ts";

const read = (path: string) => JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
const lesson = read("../data/lesson.json") as { copy: Case[]; exam: Case[] };
const real = read("../../../evals/must_pass/documind-rewrite.json").cases as { id: string; history: { content: string }[]; message: string; has: string[][]; report_only?: string }[];

test("every question a visitor answers is word for word one of the real must-pass cases", () => {
  for (const c of [...lesson.copy, ...lesson.exam]) {
    const r = real.find((x) => x.id === c.id)!;
    assert.deepEqual([c.asked, plain(c)], r.history.map((h) => h.content), c.id);
    assert.equal(said(c), r.message);
    assert.ok(c.answer.map(pick).includes(c.right), `${c.id} can be answered`);
    assert.equal(Boolean(c.teacher_fails), Boolean(r.report_only), `${c.id}: what is said about the big model`);
  }
});

test("a conversation seen in training is never in the exam", () => {
  assert.ok(!lesson.exam.some((e) => lesson.copy.some((c) => c.id === e.id || c.asked === e.asked)));
});

test("the number of questions needed is the one the backend works out", () => {
  assert.equal(needed(), 436);
  assert.equal(needed(0.1), 872);
});
