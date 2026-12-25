import assert from "node:assert/strict";
import { test } from "node:test";
import { holds, read } from "../lib/ledger.ts";
import { statusOf } from "../lib/status.ts";
import type { Entry } from "../lib/types.ts";
import book from "../data/ledger.json" with { type: "json" };

test("the browser's check agrees with Python's on the real ledger", async () => {
  for (let i = 0; i < book.length; i++) assert.ok(await holds(book, i), `entry ${i + 1}`);
});

test("a changed word or a missing entry shows", async () => {
  const changed = book.map((l, i) => (i === 0 ? { ...l, text: l.text.replace("ledger", "Ledger") } : l));
  assert.equal(await holds(changed, 0), false);
  assert.equal(await holds(book.slice(1), 0), false);
});

test("a cut's status comes from its newest experiment", () => {
  const e = (seq: number, kind: Entry["kind"], body: Entry["body"]): Entry => ({ seq, at: "", kind, body, prev: "", hash: "" });
  const plan = e(1, "preregister", { slice: "documind/rewrite" });
  const stage = (l: Entry[]) => statusOf("rewrite", l).stage;
  assert.equal(stage([]), "original");
  assert.equal(stage([e(1, "preregister", { slice: "documind/plan" })]), "original");
  assert.equal(stage([plan]), "announced");
  assert.equal(stage([plan, e(2, "result", { of: 1, outcome: "missed" })]), "failed");
  assert.equal(stage([plan, e(2, "result", { of: 1, outcome: "undecided" })]), "unsure");
  const again = e(3, "preregister", { slice: "documind/rewrite" });
  assert.equal(stage([plan, e(2, "result", { of: 1, outcome: "missed" }), again]), "announced");
  assert.equal(stage([plan, again, e(4, "result", { of: 3, outcome: "passed" })]), "proved");
  assert.equal(read(book[0]!).seq, 1);
});
