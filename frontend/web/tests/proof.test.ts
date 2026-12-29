import assert from "node:assert/strict";
import { test } from "node:test";
import { readFileSync } from "node:fs";
import { amount, CONDITIONS, EXTRA_MARGIN, limit, points, reading, RULE, standing, steps, told, verdict, type Card } from "../lib/proof.ts";
import type { Entry } from "../lib/types.ts";

const card = (answer: Card["answer"], gates: Card["gates"], more = 0) =>
  ({ answer, gates, more_goldens: more, must_pass: { asked: 38, must: 36, failed: { a: "", b: "", c: "", d: "" }, failed_only_reported: {} }, rule: { margin: 0.03 }, quality: { low: -0.012, high: 0.02, mean: 0, n: 400 } }) as unknown as Card;

test("before anything is announced the page already names every condition, with the registered numbers", () => {
  const bars = (file: string) => JSON.parse(readFileSync(new URL(`../../../evals/bars/${file}`, import.meta.url), "utf8"));
  const added = bars("2026-12-25-phase1-l4-method.json").added_conditions;
  assert.equal(-100 * EXTRA_MARGIN, added.finds_the_exact_answer.value);
  assert.equal(-100 * EXTRA_MARGIN, added.knows_when_an_opinion_is_asked.value);
  assert.equal(100 * RULE.control_gap!, added.the_exam_catches_a_wrong_model.value);
  assert.equal(CONDITIONS.length, 9);
  assert.ok(CONDITIONS.includes(bars("2026-12-25-phase1-l4-added-1.json").added_condition.name));
  for (const c of CONDITIONS) assert.ok(limit(c), c);
  assert.equal(limit("quality"), "at most 3 points behind, 95% sure");
  assert.equal(limit("cost against the current model"), "at most a third of the giant’s cost");
  assert.equal(limit("cost against the current model", { ...RULE, cost: 0.2 }), "at most 0.2 times the giant’s cost");
  assert.equal(limit("must-pass cases", RULE, EXTRA_MARGIN, 32), "all 32 of them");
});

test("the home page tells what became of the students, all of them", () => {
  assert.match(told([]), /hasn’t sat/);
  assert.match(told(["reject"]), /^Its first real student failed/);
  assert.equal(told(["reject", "promote"]), "Its second real student passed. The one before it didn’t pass.");
  assert.match(told(["reject", "promote", "cant_tell"]), /^Its third .* Of the 2 before it, 1 passed\.$/);
});

test("what was tried before training: the last word about each step, and nothing that wasn't tried", () => {
  const e = (seq: number, kind: Entry["kind"], body: Entry["body"]): Entry => ({ seq, at: "2026-12-26T00:00:00Z", kind, body: { slice: "a/b", ...body }, prev: "", hash: "" });
  const book = [e(4, "decision", { rung: 1, outcome: "skipped" }), e(5, "preregister", { rung: 2 }), e(6, "preregister", { rung: 2, slice: "c/d" })];
  const told = () => steps(book, "a/b").map((s) => [s.rung, s.says, s.ok, s.seq]);
  assert.deepEqual(told(), [[1, "not asked yet", "wait", 4], [2, "no result yet", "wait", 5]]);
  book.push(e(7, "result", { of: 5, outcome: "missed" }));
  assert.deepEqual(told()[1], [2, "not good enough", "false", 7]);
  assert.deepEqual(steps([], "a/b"), []);
});

test("a yes holds until it is taken back, and then for good", () => {
  const says = (body: object, at: string) => ({ kind: "decision", at, body }) as Entry;
  const yes = says({ approved: "h", by: "Asha" }, "1");
  const mine = { hash: "h" } as Card;
  assert.equal(standing(mine, []), null);
  assert.equal(standing(mine, [says({ approved: "other", by: "Asha" }, "1")]), null);
  assert.deepEqual(standing(mine, [yes]), { by: "Asha", at: "1", ended: null });
  assert.deepEqual(standing(mine, [yes, says({ rolled_back: "h", why: "slow" }, "2")])?.ended, { at: "2", why: "slow" });
  assert.deepEqual(standing(mine, [yes, says({ rolled_back: "h", why: "slow" }, "2"), yes])?.ended, { at: "2", why: "slow" });
});

test("the words follow the answer, never more than it says", () => {
  assert.match(verdict(card("promote", [])).says, /at worst −1\.2/);
  const no = verdict(card("reject", [{ name: "must-pass cases", value: 0.9, limit: "all", ok: false }]));
  assert.equal(no.tone, "bad");
  assert.match(no.says, /^Four of the 36 questions nobody may miss came out wrong\. The giant keeps/);
  const open = { name: "quality", value: -0.064, limit: "", ok: null };
  const both = verdict(card("reject", [open, { name: "must-pass cases", value: 0.9, limit: "all", ok: false }, { ...open, name: "finds the exact answer" }]));
  assert.match(both.says, /^Four of the 36 questions nobody may miss came out wrong\. Two more are too close to call\. The giant keeps the job\.$/);
  const dear = { name: "cost against the current model", value: 0.5, limit: "", ok: false };
  assert.match(verdict({ ...card("reject", [dear]), must_pass: { asked: 38, must: 36, failed: {}, failed_only_reported: {} } }).says, /^Not met: “Costs far less”\. The giant/);
  assert.match(verdict(card("cant_tell", [{ name: "quality", value: -0.04, limit: "", ok: null }], 300)).says, /About 300 more/);
});

test("numbers read well", () => {
  assert.equal(points(-0.0305), "−3.0");
  assert.equal(points(0), "0.0");
  assert.equal(amount(0.9435, "share of questions"), "94%"); // 518 of 549 is 94.353%: a second decimal is gone already
  assert.equal(amount(14.53, "USD for a million questions"), "14.53");
  assert.equal(reading({ name: "must-pass cases", value: 32 / 36, limit: "all", ok: false }, 36), "32 of 36 right");
  assert.equal(reading({ name: "must-pass cases", value: 1, limit: "all", ok: true }), "100% passed");
  assert.equal(reading({ name: "cost against the current model", value: 0.021, limit: "", ok: true }), "0.021 times the giant’s");
  assert.equal(reading({ name: "sees the questions that ask for an opinion", value: 0.93, limit: "", ok: true }), "93% of the giant’s lead");
  assert.equal(reading({ name: "judge checked against people", value: null, limit: "", ok: true }), "no judge used");
  assert.equal(reading({ name: "judge checked against people", value: null, limit: "", ok: null }), "not measured");
  assert.equal(reading({ name: "quality", value: null, limit: "", ok: null }), "not measured");
});
