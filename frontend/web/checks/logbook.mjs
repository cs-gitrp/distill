// Checks the chain, forges an entry with the keyboard, sees it caught, and puts the real words back.
// node checks/logbook.mjs [--shots folder] [--size 1440] [--theme light]
import { createRequire } from "node:module";
import assert from "node:assert/strict";
const require = createRequire(process.env.SHOTS ?? "E:/chandan/.tools/shots/");
const puppeteer = require("puppeteer-core");
const arg = (n, d) => (process.argv.includes(n) ? process.argv[process.argv.indexOf(n) + 1] : d);
const [folder, width, theme] = [arg("--shots", ""), Number(arg("--size", "1440")), arg("--theme", "light")];
const browser = await puppeteer.launch({ executablePath: process.env.CHROME ?? "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", headless: true });
process.on("uncaughtException", async (e) => {
  console.log("BAD ", e.message);
  await browser.close();
  process.exit(1);
});
const errors = [];
const page = await browser.newPage();
page.on("pageerror", (e) => errors.push(String(e)));
page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
await page.setViewport({ width, height: 900 });
await page.evaluateOnNewDocument((t) => localStorage.setItem("theme", t), theme);
await page.goto(`${process.env.BASE ?? "http://localhost:3210"}/logbook/`, { waitUntil: "load", timeout: 90000 });
await new Promise((r) => setTimeout(r, 1200));
const press = (words) => page.evaluate((w) => [...document.querySelectorAll("button")].find((b) => b.innerText.startsWith(w)).focus(), words).then(() => page.keyboard.press("Enter"));
const says = (words) => page.waitForFunction((w) => document.querySelector("main [role=status]").innerText.includes(w), { timeout: 8000 }, words);
await press("Check the chain");
await says("entries hold");
await press("Forge this entry");
await page.waitForSelector("textarea");
await page.keyboard.type(" Really.");
await page.keyboard.press("Enter");
await says("Entry 1 doesn't fit");
if (folder) await page.screenshot({ path: `${folder}/logbook-forged-${width}-${theme}.png`, fullPage: true });
await press("Put the real words back");
await press("Check the chain");
await says("entries hold");
await browser.close();
assert.deepEqual(errors, []);
console.log("ok  ", width, theme, "checked, forged, caught, put back");
