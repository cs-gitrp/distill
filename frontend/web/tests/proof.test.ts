import assert from "node:assert/strict";
import { test } from "node:test";
import { points, range, reading, verdict, type Card } from "../lib/proof.ts";

const card = (answer: Card["answer"], gates: Card["gates"], more = 0) =>
  ({ answer, gates, more_goldens: more, rule: { margin: 0.03 }, quality: { low: -0.012, high: 0.02, mean: 0, n: 400 } }) as unknown as Card;

test("the drawing always holds zero, the line and the whole interval", () => {
  for (const [low, high] of [[-0.012, 0.02], [-0.4, -0.2], [0.1, 0.3], [undefined, undefined], [-1, 1]] as const) {
    const [from, to] = range(0.03, low, high);
    assert.ok(from < -0.03 && to > 0 && from < (low ?? 0) && to > (high ?? 0), `${from} ${to}`);
  }
});

test("the words follow the answer, never more than it says", () => {
  assert.match(verdict(card("promote", [])).says, /at worst −1\.2/);
  const no = verdict(card("reject", [{ name: "must-pass cases", value: 0.9, limit: "all", ok: false }]));
  assert.equal(no.tone, "bad");
  assert.match(no.says, /every must-pass case/);
  assert.match(verdict(card("cant_tell", [{ name: "quality", value: -0.04, limit: "", ok: null }], 300)).says, /About 300 more/);
});

test("numbers read well", () => {
  assert.equal(points(-0.0305), "−3.0");
  assert.equal(points(0), "0.0");
  assert.equal(reading({ name: "must-pass cases", value: 1, limit: "all", ok: true }), "100% passed");
  assert.equal(reading({ name: "cost against the current model", value: 0.021, limit: "", ok: true }), "0.021 times the original");
  assert.equal(reading({ name: "judge checked against people", value: null, limit: "", ok: true }), "no judge used");
  assert.equal(reading({ name: "judge checked against people", value: null, limit: "", ok: null }), "not measured");
  assert.equal(reading({ name: "quality", value: null, limit: "", ok: null }), "not measured");
});
