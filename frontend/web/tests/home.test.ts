import assert from "node:assert/strict";
import { test } from "node:test";
import data from "../data/runs.json" with { type: "json" };
import { changed, falling, tiny } from "../lib/home.ts";
import type { Recording } from "../lib/replay.ts";

const step = (kind: string, query: string | null, said: string, cut_short = false) => ({ kind, query, said, cut_short, in: 60, out: 200 }) as never;
const run = (question: string, ...steps: never[]) => ({ id: "r", question, steps }) as never;

test("the recording on the site can always fill the first lesson", () => {
  assert.ok(tiny((data as Recording).runs));
});

test("the tiniest rewording is the one that changes the fewest words", () => {
  const got = tiny([run("q", step("rephrase", "What do updates provide?", "What do updates offer?"), step("rephrase", "Same.", "Same."), step("rephrase", "a b", "c d e"), step("answer", "x", "y"), step("rewrite", "a", "b", true))]);
  assert.equal(got?.said, "What do updates offer?");
  assert.deepEqual(changed(got!), { count: 1, fresh: [3] });
  assert.equal(tiny([]), null);
});

test("a follow-up in full words comes first, read out of the reply it came in", () => {
  const got = tiny([run("and for pets?", step("rephrase", "a b", "a c"), step("rewrite", "and for pets?", '{"question": "What is the deposit for pets?", "asks_for_opinion": false}'))]);
  assert.equal(got?.said, "What is the deposit for pets?");
  assert.deepEqual(changed(got!), { count: 4, fresh: [0, 1, 2, 3] });
});

test("a word that went missing, moved or changed only its vowel sign is counted", () => {
  const count = (asked: string, said: string) => changed({ asked, said }).count;
  assert.equal(count("What are the main health risks of mold?", "What are the health risks of damp mold?"), 2);
  assert.equal(count("the big red box", "the red box"), 1);
  assert.equal(count("कमरे की कीमत", "कमरा का कीमत"), 2);
  assert.equal(count("Same words, here", "same words here!"), 0);
  assert.deepEqual(changed({ asked: "b c", said: "a b c" }), { count: 1, fresh: [0] });
});

test("falling questions are short and not repeated", () => {
  const runs = [run("short", step("plan", "short", ""), step("plan", "x".repeat(80), ""))];
  assert.deepEqual(falling(runs, [], 44, 1), ["short"]);
  assert.deepEqual(falling(runs, ["why?", "short"]), ["short", "why?"], "too few of them: test questions fall too");
});
