import assert from "node:assert/strict";
import { test } from "node:test";
import { count, day, money } from "../lib/format.ts";

test("money keeps the figures that mean something, in both currencies", () => {
  assert.equal(money(0, "INR", 90), "₹0");
  assert.equal(money(0.000115, "INR", 92.89), "₹0.0107");
  assert.equal(money(0.5, "INR", 90), "₹45.00");
  assert.equal(money(1400, "INR", 90), "₹1,26,000");
  assert.equal(money(1400, "USD", 90), "$1,400");
});

test("dates and counts", () => {
  assert.equal(day("2026-12-24"), "24 December 2026");
  assert.equal(count(234567), "2,34,567");
});
