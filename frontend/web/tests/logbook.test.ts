import assert from "node:assert/strict";
import { test } from "node:test";
import book from "../data/ledger.json" with { type: "json" };
import { holds, read } from "../lib/ledger.ts";
import { forge, headline, paths, rest } from "../lib/logbook.ts";

test("every real entry can be told: a sentence, and no raw objects", () => {
  for (const line of book) {
    const e = read(line);
    assert.ok(headline(e).length > 3);
    for (const [name, text] of rest(e)) assert.ok(name && text && !text.includes("[object"), name);
  }
});

test("a forged sentence is shown and caught, the same sentence is not", async () => {
  for (let i = 0; i < book.length; i++) {
    const e = read(book[i]!);
    const as = (said: string) => book.map((l, j) => (j === i ? { ...l, text: forge(l.text, e, said) } : l));
    const forged = as(`${headline(e)}, honest`);
    assert.equal(headline(read(forged[i]!)), `${headline(e)}, honest`);
    assert.equal(await holds(forged, i), false);
    assert.equal(await holds(as(String(e.body[Object.keys(e.body).find((k) => String(e.body[k]) === headline(e))!])), i), true);
  }
});

test("files become links, words stay words", () => {
  assert.deepEqual(paths("see evals/bars/a-1.json; then stop"), [{ text: "see " }, { text: "evals/bars/a-1.json", path: "evals/bars/a-1.json" }, { text: "; then stop" }]);
  assert.deepEqual(paths("results are in"), [{ text: "results are in" }]);
});
