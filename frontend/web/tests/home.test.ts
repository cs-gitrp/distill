import assert from "node:assert/strict";
import { test } from "node:test";
import data from "../data/runs.json" with { type: "json" };
import { changed } from "../lib/home.ts";

test("the first lesson puts one vague word into full words, and changes nothing else", () => {
  const { gone, fresh } = changed(data.lesson);
  assert.equal(gone.length, 1);
  assert.ok(fresh.length > 0 && fresh.every((at, i) => at === fresh[0]! + i));
});

test("a word that went missing, moved or changed only its vowel sign is seen", () => {
  assert.deepEqual(changed({ asked: "What are the main health risks of mold?", said: "What are the health risks of damp mold?" }), { gone: [3], fresh: [6] });
  assert.deepEqual(changed({ asked: "the big red box", said: "the red box" }), { gone: [1], fresh: [] });
  assert.deepEqual(changed({ asked: "कमरे की कीमत", said: "कमरा का कीमत" }), { gone: [0, 1], fresh: [0, 1] });
  assert.deepEqual(changed({ asked: "Same words, here", said: "same words here!" }), { gone: [], fresh: [] });
  assert.deepEqual(changed({ asked: "b c", said: "a b c" }), { gone: [], fresh: [0] });
  assert.deepEqual(changed({ asked: "and for pets?", said: "What does a pet cost?" }).gone, [0, 1, 2]);
});

test("questions fall on the page in one line, each of them once", () => {
  assert.ok(data.falling.length >= 12 && data.falling.every((q) => q.length <= 44));
  assert.equal(new Set(data.falling.map((q) => q.toLowerCase())).size, data.falling.length);
});
