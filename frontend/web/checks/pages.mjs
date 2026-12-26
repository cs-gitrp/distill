// Uses Replay, Proof, Logbook and the page for a wrong address in a real browser, and checks what is on screen after every step:
//   node checks/pages.mjs [replay|proof|logbook|lost] [--sizes 390x844,1440x900] [--themes light,dark] [--shots folder] [--still]
// Nothing sideways or cut off, axe clean, no console errors, and the pages do what they say. Needs puppeteer-core and axe-core from SHOTS.
import { createRequire } from "node:module";
import { mkdirSync } from "node:fs";
const require = createRequire(process.env.SHOTS ?? "E:/chandan/.tools/shots/");
const puppeteer = require("puppeteer-core");
const axe = require.resolve("axe-core/axe.min.js");
const arg = (n, d) => (process.argv.includes(n) ? process.argv[process.argv.indexOf(n) + 1] : d);
const folder = arg("--shots", "");
const still = process.argv.includes("--still");
const base = process.env.BASE ?? "http://localhost:3210/";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
if (folder) mkdirSync(folder, { recursive: true });
let bad = 0;

const PAGES = {
  async replay({ page, look, press, text, must, scroll }) {
    await sleep(still ? 0 : 3000);
    await look("feeding");
    const over = await page.evaluate(() => document.querySelector("input[type=range]").getBoundingClientRect().bottom - innerHeight);
    must(over <= 0, `the player is on the screen (${Math.round(over)} below it)`);
    await press("Pause", "Play again");
    await page.keyboard.press("k");
    await page.keyboard.press("j");
    await sleep(400);
    await look("one call on");
    await page.evaluate(() => document.querySelectorAll("input[name=run]")[1].click());
    await sleep(600);
    must((await text("h1")).includes("Five"), "the headline counts the calls of the picked question");
    await scroll("receipt", 60);
    await sleep(1800);
    await look("receipt");
    must((await text("main dl")).includes("A thousand like it"), "the bill is there");
    await scroll("receipt", 1e6);
    await look("end");
  },
  async proof({ page, look, press, text, must, scroll }) {
    // with a result it jumps three times first, and takes the bar along each time
    await page.waitForFunction(() => document.querySelector("section[data-chapter=jump] h2").innerText !== "Watch.", { timeout: 20_000 });
    await sleep(1500);
    await look("bar");
    const { x, y } = await page.evaluate(() => {
      const r = document.querySelector("#tape").getBoundingClientRect();
      // in a low window the tape only spans the right half
      return { x: innerWidth * (innerHeight <= 560 && innerWidth >= 640 ? 0.56 : 0.3), y: r.top + r.height / 2 };
    });
    await page.mouse.move(x, y);
    await page.mouse.down();
    await page.mouse.move(x, y + 150, { steps: 8 });
    await sleep(100);
    if (folder && !still) await look("pulled");
    await page.mouse.up();
    await sleep(2500);
    must((await text("section[data-chapter=jump] h2")).startsWith("No."), "a pulled bar is refused");
    const back = await page.evaluate(() => { const r = document.querySelector("#tape").getBoundingClientRect(); return r.top + r.height / 2; });
    must(Math.abs(back - y) < 1, `the bar is back where it was (${back - y})`);
    await press("Make it jump", "Jump again");
    await sleep(500);
    await press("Pull the bar");
    await sleep(120);
    if (folder && !still) await look("pulled with a key");
    await sleep(2500);
    must((await text("section[data-chapter=jump] h2")).startsWith("No."), "the keyboard can pull it too");
    await scroll("sheet", 0);
    await look("conditions");
    await scroll("sheet", 1e6);
    await look("announced");
    await scroll("key", 1e6);
    await press("Let it in anyway");
    await sleep(700);
    await look("key");
  },
  async logbook({ page, look, press, text, must, scroll }) {
    const says = (words) => page.waitForFunction((w) => [...document.querySelectorAll("main [role=status]")].some((e) => e.innerText.includes(w)), { timeout: 9000 }, words).catch(() => must(false, `it says "${words}"`));
    await look("string");
    await press("Check every bead");
    await says("entries hold");
    await scroll("beads", 0);
    await look("entries");
    await press("Change this one");
    await page.waitForSelector("textarea");
    await page.keyboard.type("Really: ");
    await look("forging");
    await page.keyboard.press("Enter");
    await says("Entry 1 no longer fits");
    must(!(await text("main")).includes("entries hold"), "a forgery isn't called fine");
    await sleep(900);
    await look("snapped");
    await press("Put the real words back");
    await scroll("string", 0);
    await press("Check every bead");
    await says("entries hold");
    await scroll("tail", 1e6);
    await look("tail");
  },
};

PAGES.lost = async ({ look, press, text, must }) => {
  await sleep(still ? 300 : 2600);
  must((await text("h2")).startsWith("Never"), "the giant doesn't know the address");
  await look("lost");
  await press("Ask it again");
  await sleep(1500);
  must((await text("h2")).startsWith("Still"), "it still doesn't");
  await look("again");
};

async function visit(name, size, theme) {
  const [width, height] = size.split("x").map(Number);
  const browser = await puppeteer.launch({ executablePath: process.env.CHROME ?? "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", headless: true, args: ["--use-angle=d3d11", "--ignore-gpu-blocklist"] });
  const page = await browser.newPage();
  const faults = new Set();
  let n = 0;
  page.on("console", (m) => m.type() === "error" && !(name === "lost" && m.text().includes("404")) && faults.add(`console: ${m.text().slice(0, 200)}`));
  page.on("pageerror", (e) => faults.add(`error: ${String(e).slice(0, 200)}`));
  await page.setViewport({ width, height, isMobile: width < 600, hasTouch: width < 900 });
  if (still) await page.emulateMediaFeatures([{ name: "prefers-reduced-motion", value: "reduce" }]);
  await page.evaluateOnNewDocument((t) => localStorage.setItem("theme", t), theme);
  await page.goto(`${base}${name}/`, { waitUntil: "load", timeout: 90_000 });
  await page.addScriptTag({ path: axe });
  await sleep(1300);
  const look = async (step) => {
    if (folder) await page.screenshot({ path: `${folder}/${name}-${size}-${theme}-${String(n++).padStart(2, "0")}.jpg`, type: "jpeg", quality: 80 });
    const found = await page.evaluate(async () => {
      const out = [];
      if (document.documentElement.scrollWidth > innerWidth || visualViewport.scale < 1) out.push(`sideways by ${document.documentElement.scrollWidth - innerWidth}`);
      for (const e of document.querySelectorAll("h1 span, h2, h3, p, a, button, li, dd, legend, textarea")) {
        const r = e.getBoundingClientRect();
        if (!r.width || getComputedStyle(e).visibility === "hidden" || r.bottom < 0 || r.top > innerHeight || e.closest("[data-may-overflow], .skip")) continue;
        if (r.left < -1 || r.right > innerWidth + 1) out.push(`cut at the side: "${e.textContent.trim().slice(0, 30)}"`);
      }
      const { violations } = await globalThis.axe.run(document, { resultTypes: ["violations"] });
      for (const v of violations) out.push(`axe ${v.id} x${v.nodes.length}: ${v.nodes[0].target} ${v.nodes[0].failureSummary.split("\n")[1] ?? ""}`);
      return out;
    });
    for (const f of found) faults.add(`${step}: ${f}`);
  };
  const press = async (...names) => {
    const el = await page.evaluateHandle((all) => [...document.querySelectorAll("main button")].find((b) => !b.disabled && all.some((w) => (b.ariaLabel ?? b.innerText).startsWith(w))) ?? null, names);
    if (!el.asElement()) return faults.add(`nothing to press called "${names[0]}"`);
    await el.focus(); // the keyboard, so that it is known to work
    await page.keyboard.press("Enter");
  };
  const scroll = async (chapter, down) => {
    await page.evaluate((c, d) => {
      const e = document.querySelector(`[data-chapter=${c}]`);
      scrollTo({ top: Math.min(e.offsetTop + e.offsetHeight - innerHeight, e.offsetTop + d), behavior: "instant" });
    }, chapter, down);
    await sleep(900);
  };
  await PAGES[name]({ page, look, press, scroll, must: (ok, what) => ok || faults.add(`not so: ${what}`), text: (s) => page.$eval(s, (e) => e.innerText) });
  const fps = await page.evaluate(() => new Promise((done) => {
    let [frames, start] = [0, performance.now()];
    const tick = (t) => (frames++, t - start > 1500 ? done(Math.round((frames * 1000) / (t - start))) : requestAnimationFrame(tick));
    requestAnimationFrame(tick);
  }));
  await browser.close();
  bad += faults.size;
  console.log(faults.size ? "BAD " : "ok  ", name, size, theme, `${fps} fps`, ...[...faults].map((f) => `\n       ${f}`));
}
const names = Object.keys(PAGES).filter((p) => process.argv.includes(p));
const jobs = (names.length ? names : Object.keys(PAGES)).flatMap((p) => arg("--sizes", "360x640,390x844,820x1180,1366x625,1440x900,1536x730,1920x1080").split(",").flatMap((s) => arg("--themes", "light,dark").split(",").map((t) => [p, s, t])));
const lane = async () => { for (let j; (j = jobs.shift()); ) await visit(...j); };
await Promise.all([lane(), lane()]);
process.exit(bad ? 1 : 0);
