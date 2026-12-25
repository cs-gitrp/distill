import assert from "node:assert/strict";
import { test } from "node:test";
import { changed, jobs, questions, tiny } from "../lib/home.ts";

const step = (cut: string, query: string | null, said: string, cut_short = false) => ({ cut, query, said, cut_short, in: 60, out: 200 }) as never;
const run = (question: string, ...steps: never[]) => ({ id: "r", question, steps }) as never;

test("jobs come dearest first and the unsorted ones last", () => {
  const cut = (id: string, usd: number) => ({ id, name: id, does: "", calls: 1, in: 0, out: 0, median_ms: 0, usd });
  const got = jobs({ cuts: [cut("loose", 6), cut("plan", 1), cut("answer", 3)] } as never);
  assert.deepEqual(got.map((j) => [j.id, j.share]), [["answer", 0.3], ["plan", 0.1], ["loose", 0.6]]);
  assert.deepEqual(jobs({ cuts: [] } as never), []);
});

test("the tiniest rewording is the one that changes the fewest words", () => {
  const got = tiny([run("q", step("rephrase", "What do updates provide?", "What do updates offer?"), step("rephrase", "Same.", "Same."), step("rephrase", "a b", "c d e"), step("answer", "x", "y"), step("rewrite", "a", "b", true))]);
  assert.equal(got?.said, "What do updates offer?");
  assert.deepEqual(changed(got!), [3]);
  assert.equal(tiny([]), null);
});

test("falling questions are short and not repeated", () => {
  assert.deepEqual(questions([run("short", step("plan", "short", ""), step("plan", "x".repeat(80), ""))]), ["short"]);
});
