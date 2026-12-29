import assert from "node:assert/strict";
import { test } from "node:test";
import data from "../data/runs.json" with { type: "json" };
import { clock, counted, given, length, lines, said, spent, stage, type Run, type Step } from "../lib/replay.ts";

const step = (more: Partial<Step>): Step => ({ kind: "answer", name: "x", at: 10, first: 2, took: 6, in: 1, out: 1, usd: 0.5, pages: [], passages: 0, query: null, said: "", cut_short: false, ...more });

test("a step waits, works, speaks and is done, in that order", () => {
  const s = step({});
  assert.deepEqual([9, 11, 14, 16].map((t) => stage(s, t).is), ["waiting", "working", "saying", "done"]);
  assert.equal(stage(s, 14).share, 0.5);
  assert.equal(stage(step({ first: 6 }), 15.9).is, "working"); // not streamed: it all comes at the end
});

test("every recorded run ends finished, with all its money counted", () => {
  for (const r of data.runs as Run[]) {
    const end = length(r);
    assert.ok(r.steps.every((s) => stage(s, end).is === "done"), r.id);
    assert.ok(Math.abs(spent(r, end) - r.steps.reduce((a, s) => a + s.usd, 0)) < 1e-12);
    assert.equal(spent(r, 0), 0);
    for (const s of r.steps) assert.ok(said(s) && given(s));
  }
});

test("replies are read like the app reads them, odd ones stay as they are", () => {
  assert.deepEqual(said(step({ said: '{"sub_questions": ["a", "b"]}' })), { kind: "searches", list: ["a", "b"] });
  assert.equal(said(step({ said: '{"results": [{"supported": "no"}]}' })).kind, "checks");
  assert.deepEqual(said(step({ said: '{"question": "What is the deposit?"}' })), { kind: "text", text: "What is the deposit?" });
  assert.deepEqual(said(step({ said: '{"broken' })), { kind: "text", text: '{"broken' });
  assert.deepEqual(said(step({ said: "" })), { kind: "nothing" });
});

test("the marks in an answer are read, not shown", () => {
  assert.deepEqual(lines("Two ways:\n\n- **First**: a [1]\n- b"), [
    { item: false, parts: [{ text: "Two ways:", bold: false }] },
    { item: true, parts: [{ text: "First", bold: true }, { text: ": a [1]", bold: false }] },
    { item: true, parts: [{ text: "b", bold: false }] },
  ]);
  assert.deepEqual(lines("half **way")[0]!.parts, [{ text: "half way", bold: false }]);
  assert.ok((data as { runs: Run[] }).runs.every((r) => r.steps.every((s) => { const it = said(s); return it.kind !== "text" || lines(it.text).every((l) => l.parts.every((p) => !p.text.includes("**"))); })));
});

test("small words", () => {
  assert.equal(given(step({ kind: "rewrite", query: "and pets?" })), "the conversation so far, and “and pets?”");
  assert.equal(given(step({ passages: 7, pages: [1, 4, 5] })), "7 passages from pages 1, 4 and 5");
  assert.equal(given(step({ passages: 1, pages: [3] })), "1 passage from page 3");
  assert.equal(given(step({ passages: 7, pages: [1, 4, 5] }), false), "7 passages");
  assert.equal(given(step({ kind: "translate", query: "कब से?" })), "the question");
  assert.equal(counted(["yes", "no", "yes", "partial"].map((supported) => ({ supported }))), "4 claims checked: 2 backed, 1 partly backed, 1 not backed.");
  assert.equal(counted([{ supported: "yes" }]), "1 claim checked: 1 backed.");
  assert.equal(clock(3.14), "3.1 s");
  assert.equal(clock(125), "2 min 05 s");
});
