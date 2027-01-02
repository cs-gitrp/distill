import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { test } from "node:test";
import { policy, withPolicy } from "../tools/policy.mjs";

const hash = (text: string) => `'sha256-${createHash("sha256").update(text).digest("base64")}'`;
const PAGE = `<!DOCTYPE html><html><head><meta charSet="utf-8"/><script src="/_next/a.js" async=""></script><style data-x="">a{}</style></head><body><p style="--n:1">x</p><script>let a = 1 < 2;\nb()</script><script id="t">c()</script></body></html>`;

test("the scripts of the page are allowed one by one, and no others", () => {
  const scripts = policy(PAGE).split("; ").find((d) => d.startsWith("script-src"));
  assert.equal(scripts, `script-src 'self' ${hash("let a = 1 < 2;\nb()")} ${hash("c()")}`);
  assert.ok(policy(PAGE).includes(`style-src 'self' ${hash("a{}")};`));
});

test("nothing may be loaded from or sent to anywhere else, and a script may not be written in by hand", () => {
  const said = policy(PAGE);
  assert.ok(said.startsWith("default-src 'none'; "));
  for (const open of ["*", "http:", "https:", "unsafe-eval", "'self' 'unsafe-inline'"]) assert.ok(!said.includes(open), open);
});

test("it stands first in the head, behind the charset only, and once", () => {
  const made = withPolicy(PAGE);
  assert.ok(made.includes(`<head><meta charSet="utf-8"/><meta http-equiv="Content-Security-Policy" content="default-src 'none'`));
  assert.throws(() => withPolicy(made), /already/);
  assert.throws(() => withPolicy("<p>no head</p>"), /no head/);
});
