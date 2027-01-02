import assert from "node:assert/strict";
import { test } from "node:test";
import book from "../data/ledger.json" with { type: "json" };
import { holds, read } from "../lib/ledger.ts";
import { forge, headline, paths, rest, short } from "../lib/logbook.ts";

test("every real entry can be told: a sentence, and no raw objects", () => {
  for (const line of book) {
    const e = read(line);
    assert.ok(headline(e).length > 3);
    for (const { name, says } of rest(e)) for (const text of [says].flat()) assert.ok(name && text && !text.includes("[object"), name);
  }
});

test("sentences come first, in the order somebody asks for them; numbers and lists are small print", () => {
  const body = { slice: "a/b", limits: { p95_s: 0.2 }, stops: "After 600 questions, or 80 minutes.", looked_at: [{ model: "m", provider: "P", via: "R", cost: 0.4319, in_the_way: ["its price"] }, { seen: [] }], experiment: "Do they?", bar: "At most 3 behind.", surprise: "one more sentence here" };
  const all = rest({ seq: 9, at: "2026-12-26T00:00:00Z", kind: "preregister", body, prev: "", hash: "" });
  assert.deepEqual(all.filter((f) => !f.small).map((f) => f.name), ["Has to reach", "When it stops", "Surprise"]);
  assert.deepEqual(all.filter((f) => f.small).map((f) => f.name), ["The job", "The limits", "Looked at"]);
  assert.deepEqual(all.find((f) => f.name === "Looked at")!.says, ["m from P through R, 43% of today’s price or more. In the way: its price.", "seen: none"]);
});

test("a result says what it comes down to, and its heap of numbers is small print", () => {
  const all = book.map(read);
  const say = (seq: number) => short(all.find((e) => e.seq === seq)!);
  assert.equal(say(4), null);
  assert.match(say(6)!, /^Not met: “Finds the exact answer too”, “Gets every must-pass case right”, “Costs far less”, “Is not slower”\. Met: “Finds what the giant finds”/);
  assert.match(say(9)!, /^The pair that passed is “factcg, then the original”\. It spares the original 5% of the calls\. Hhem is never sure/);
  assert.match(say(10)!, /^549 questions\. Not met: “Gets every must-pass case right”\. Can’t tell: “Finds what the giant finds”, “Finds the exact answer too”\. Met: /);
  for (const seq of [6, 9, 10]) {
    const fields = rest(all.find((e) => e.seq === seq)!);
    assert.equal(fields[0]!.name, "In short");
    assert.ok(fields.find((f) => f.name === "Measured")!.small);
  }
});

test("a forged sentence is shown and caught, the same sentence is not", async () => {
  const result = { kind: "result" as const, body: { of: 1, outcome: "missed" } }; // shown as "It missed the bar"
  assert.equal(forge('{"of":1,"outcome":"missed"}', { ...read(book[0]!), ...result }, "It missed the bar"), '{"of":1,"outcome":"missed"}');
  for (let i = 0; i < book.length; i++) {
    const e = read(book[i]!);
    const as = (said: string) => book.map((l, j) => (j === i ? { ...l, text: forge(l.text, e, said) } : l));
    const forged = as(`${headline(e)}, honest`);
    assert.equal(headline(read(forged[i]!)), `${headline(e)}, honest`);
    assert.equal(await holds(forged, i), false);
    assert.equal(await holds(as(headline(e)), i), true);
  }
});

test("files become links, words stay words", () => {
  assert.deepEqual(paths("see evals/bars/a-1.json; then stop"), [{ text: "see " }, { text: "evals/bars/a-1.json", path: "evals/bars/a-1.json" }, { text: "; then stop" }]);
  assert.deepEqual(paths("results are in"), [{ text: "results are in" }]);
});
