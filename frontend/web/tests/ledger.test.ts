import assert from "node:assert/strict";
import { test } from "node:test";
import { holds } from "../lib/ledger.ts";
import book from "../data/ledger.json" with { type: "json" };

test("the browser's check agrees with Python's on the real ledger", async () => {
  for (let i = 0; i < book.length; i++) assert.ok(await holds(book, i), `entry ${i + 1}`);
});

test("a changed word or a missing entry shows", async () => {
  const changed = book.map((l, i) => (i === 0 ? { ...l, text: l.text.replace("ledger", "Ledger") } : l));
  assert.equal(await holds(changed, 0), false);
  assert.equal(await holds(book.slice(1), 0), false);
});
