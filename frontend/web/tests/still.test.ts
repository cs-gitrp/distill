import assert from "node:assert/strict";
import { test } from "node:test";
import { advance, empty, money, scale, sum } from "../lib/still.ts";
import type { Still } from "../lib/types.ts";
import real from "../data/still.json" with { type: "json" };

const still = real as unknown as Still;

test("the meters end exactly where the recording's own totals are", () => {
  const level = empty(still.cuts.length);
  for (let t = 0; t <= still.minutes * 60 + 60; t += 7) advance(level, still, t);
  assert.equal(sum(level.calls), still.calls);
  still.cuts.forEach((c, i) => {
    assert.equal(level.calls[i], c.calls);
    assert.ok(Math.abs(level.usd[i]! - c.usd) < 1e-5, c.name);
  });
});

test("the same moment twice adds nothing", () => {
  const level = empty(still.cuts.length);
  assert.ok(advance(level, still, 0).length > 0);
  assert.deepEqual(advance(level, still, 0), []);
});

test("a scale is round and has room", () => {
  assert.deepEqual([0, 0.9, 0.97, 3, 7, 0.0042].map(scale), [1, 1, 2, 5, 10, 0.005]);
});

test("money is readable at every size", () => {
  assert.equal(money(0, "INR", 90), "₹0");
  assert.equal(money(2000, "INR", 90), "₹1,80,000");
  assert.equal(money(1.5, "USD", 90), "$1.50");
  assert.equal(money(0.000347, "USD", 90), "$0.000347");
  assert.equal(money(0.000347, "INR", 90), "₹0.0312");
});
