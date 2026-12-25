// Uses the sabotage section the way a person would: by mouse or finger (dragging the lever), then by keyboard, then with less motion.
// node checks/sabotage.mjs [--shots folder] [--size 1440] [--theme light]
import { createRequire } from "node:module";
import { mkdirSync } from "node:fs";
import assert from "node:assert/strict";
const require = createRequire(process.env.SHOTS ?? "E:/chandan/.tools/shots/");
const puppeteer = require("puppeteer-core");
const arg = (n, d) => (process.argv.includes(n) ? process.argv[process.argv.indexOf(n) + 1] : d);
const folder = arg("--shots", "");
const width = Number(arg("--size", "1440"));
const theme = arg("--theme", "light");
if (folder) mkdirSync(folder, { recursive: true });
const browser = await puppeteer.launch({ executablePath: process.env.CHROME ?? "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", headless: true });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const errors = [];
const start = async (less) => {
  const page = await browser.newPage();
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  await page.setViewport({ width, height: 900, hasTouch: width < 900, isMobile: width < 600 });
  if (less) await page.emulateMediaFeatures([{ name: "prefers-reduced-motion", value: "reduce" }]);
  await page.evaluateOnNewDocument((t) => localStorage.setItem("theme", t), theme);
  await page.goto(process.env.BASE ?? "http://localhost:3210", { waitUntil: "load", timeout: 90000 });
  await sleep(1200);
  await page.evaluate(() => document.querySelector("#break").closest("section").scrollIntoView({ block: "center" }));
  await sleep(300);
  return page;
};
const text = (page) => page.$eval("#break", (e) => e.closest("section").querySelector("[role=status]").innerText);
const shot = async (page, name) => folder && page.screenshot({ path: `${folder}/sabotage-${width}-${theme}-${name}.png` });
const button = async (page, words) => {
  const found = await page.waitForFunction((w) => [...document.querySelectorAll("button")].find((b) => (b.ariaLabel ?? b.innerText).startsWith(w)), { timeout: 5000 }, words);
  return found.asElement();
};

process.on("uncaughtException", async (e) => {
  console.log("BAD ", e.message);
  await browser.close();
  process.exit(1);
});

let page = await start(false);
await shot(page, "1-ready");
await (await button(page, "Lift the cover")).click();
await sleep(700);
await shot(page, "2-open");
const lever = await button(page, "Pull the lever");
await lever.evaluate((e) => e.scrollIntoView({ block: "center" }));
await sleep(200);
const arm = await lever.boundingBox();
const [x, y] = [arm.x + arm.width / 2, arm.y + 15];
const finger = width < 900;
const drag = async (by) => {
  if (finger) {
    await page.touchscreen.touchStart(x, y);
    for (let i = 1; i <= 8; i++) await page.touchscreen.touchMove(x, y + (by * i) / 8);
    return page.touchscreen.touchEnd();
  }
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x, y + by, { steps: 8 });
  return page.mouse.up();
};
await drag(25);
await sleep(500);
assert.match(await text(page), /Lift the cover/, "a small tug must not pull it");
await drag(80);
await sleep(2600);
await shot(page, "3-breaking");
assert.match(await text(page), /since it broke/);
await page.waitForSelector("::-p-text(SHUT AFTER 76 REPLIES)", { timeout: 15000 });
await sleep(150);
await shot(page, "4-shutting");
await sleep(1500);
await shot(page, "5-stopped");
await (await button(page, "Mend it")).click();
await sleep(500);
assert.match(await text(page), /Lift the cover/);
await page.close();

page = await start(true); // keyboard only, less motion
await page.focus("input[name=broken]:checked");
await page.keyboard.press("ArrowRight");
await page.keyboard.press("Tab");
await page.keyboard.press("Enter"); // the cover comes before the lever only once it is open, so find where we are
const names = [];
for (let i = 0; i < 4; i++) {
  names.push(await page.evaluate(() => document.activeElement?.getAttribute("aria-label") ?? document.activeElement?.innerText));
  if (names.at(-1)?.startsWith("Pull")) break;
  await page.keyboard.down("Shift");
  await page.keyboard.press("Tab");
  await page.keyboard.up("Shift");
}
assert.ok(names.at(-1)?.startsWith("Pull"), `the lever can't be reached: ${names}`);
await page.keyboard.press("Enter");
await page.waitForSelector("::-p-text(SHUT AFTER 47 REPLIES)", { timeout: 3000 });
await browser.close();
assert.deepEqual(errors, []);
console.log("ok  ", width, theme, finger ? "finger, keyboard and less motion" : "mouse, keyboard and less motion");
