// Writes into every built page what it may load and run: node tools/policy.mjs [folder, "out" when none is given]
//
// The site is static files on a host that lets us send no headers, so the policy stands in the page. Everything comes from
// the site itself. The scripts Next writes into a page are allowed one by one, by their hash, so a script that got in some
// other way doesn't run, and no page can send anything anywhere else. What a policy in a page can't do is forbid that
// another site shows it in a frame: that takes a header, and the host of a deployment with sign-in has to send it.
import { createHash } from "node:crypto";
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const hash = (text) => `'sha256-${createHash("sha256").update(text).digest("base64")}'`;
const inside = (html, tag) => [...html.matchAll(new RegExp(`<${tag}(?![^>]*\\ssrc=)[^>]*>([\\s\\S]*?)</${tag}>`, "g"))].map((m) => m[1]);

export function policy(html) {
  const allowed = (tag) => ["'self'", ...new Set(inside(html, tag).map(hash))].join(" ");
  return [
    "default-src 'none'",
    `script-src ${allowed("script")}`,
    `style-src ${allowed("style")}`,
    "style-src-attr 'unsafe-inline'", // sizes and places that are worked out: style="--n:15"
    "img-src 'self' data:",
    "font-src 'self'",
    "media-src 'self'",
    "connect-src 'self'",
    "base-uri 'none'",
    "form-action 'none'",
  ].join("; ");
}

const MARK = '<meta http-equiv="Content-Security-Policy" content="';

/** First in the head, since what stands before it isn't held to it. Only the charset comes earlier: a browser looks for that in
 * the first 1,024 bytes. */
export function withPolicy(html) {
  if (html.includes(MARK)) throw new Error("this page has a policy already");
  const head = html.match(/<head[^>]*>(?:<meta charset="[^"]*"\/?>)?/i);
  if (!head) throw new Error("this page has no head");
  const at = head.index + head[0].length;
  return `${html.slice(0, at)}${MARK}${policy(html)}"/>${html.slice(at)}`;
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const folder = process.argv[2] ?? "out";
  const pages = readdirSync(folder, { recursive: true }).filter((f) => f.endsWith(".html"));
  if (!pages.length) throw new Error(`no pages in ${folder}`);
  for (const f of pages) writeFileSync(join(folder, f), withPolicy(readFileSync(join(folder, f), "utf-8")));
  console.log(`policy: ${pages.length} pages`);
}
