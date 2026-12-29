// What the checks share: a real browser on one page at one size in one theme, somebody who uses it, and what has to be true
// at every step. Nothing sideways, cut off or under the menu, every word on a ground it can be read on (see.mjs), axe clean,
// no console errors. At the end the same on the whole way down the page, and the frame rate. Needs puppeteer-core and axe-core
// from SHOTS. Options: --sizes 390x844,1440x900  --themes light,dark  --shots folder  --still (reduced motion)  --keys (no mouse)
import { createRequire } from "node:module";
import { mkdirSync } from "node:fs";
import { see, stoppable, sweep } from "./see.mjs";
const require = createRequire(process.env.SHOTS ?? "E:/chandan/.tools/shots/");
const puppeteer = require("puppeteer-core");
const axe = require.resolve("axe-core/axe.min.js");

const arg = (n, d) => (process.argv.includes(n) ? process.argv[process.argv.indexOf(n) + 1] : d);
export const has = (n) => process.argv.includes(n);
export const still = has("--still");
const folder = arg("--shots", "");
if (folder) mkdirSync(folder, { recursive: true });
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Lets `play` use the page at `path`, and answers what was wrong with it on the way. */
async function visit({ name, path, size, theme, play, quiet = () => false }) {
  const [width, height] = size.split("x").map(Number);
  const low = height <= 560; // there the page scrolls like paper
  const browser = await puppeteer.launch({ executablePath: process.env.CHROME ?? "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", headless: true, args: ["--use-angle=d3d11", "--ignore-gpu-blocklist"] });
  const page = await browser.newPage();
  const lab = await browser.newPage(); // where the pictures are taken apart
  await page.bringToFront();
  await stoppable(page);
  const faults = new Set();
  page.on("console", (m) => m.type() === "error" && !quiet(m.text()) && faults.add(`console: ${m.text().slice(0, 200)}`));
  page.on("pageerror", (e) => faults.add(`error: ${String(e).slice(0, 200)}`));
  await page.setViewport({ width, height, isMobile: width < 600, hasTouch: width < 900 });
  if (still) await page.emulateMediaFeatures([{ name: "prefers-reduced-motion", value: "reduce" }]);
  await page.evaluateOnNewDocument((t) => localStorage.setItem("theme", t), theme);
  await page.goto((process.env.BASE ?? "http://localhost:3210/") + path, { waitUntil: "load", timeout: 90_000 });
  await page.addScriptTag({ path: axe });
  let n = 0;
  const shot = async (step) => folder && page.screenshot({ path: `${folder}/${name}-${size}-${theme}-${String(n++).padStart(2, "0")}-${step.replace(/\W+/g, "-")}.jpg`, type: "jpeg", quality: 80 });
  const fault = (what) => faults.add(what);

  const look = async (step) => {
    await shot(step);
    const found = await page.evaluate(async (low) => {
      const out = [];
      if (document.documentElement.scrollWidth > innerWidth || visualViewport.scale < 1) out.push(`sideways by ${document.documentElement.scrollWidth - innerWidth}`);
      const menu = document.querySelector("header").getBoundingClientRect().bottom;
      const now = document.querySelector(`section[data-chapter="${document.documentElement.dataset.chapter}"]`);
      for (const e of document.querySelectorAll("main :is(h1 span, h2, h3, p, a, button, [role=button], li, dd, legend, label, textarea)")) {
        const r = e.getBoundingClientRect();
        if (r.width < 2 || r.bottom < 0 || r.top > innerHeight || getComputedStyle(e).visibility === "hidden" || !e.checkVisibility() || e.closest("[data-may-overflow]")) continue; // or only for somebody who listens, or still folded away
        const name = `"${e.textContent.trim().slice(0, 30)}"`;
        if (r.left < -1 || r.right > innerWidth + 1) out.push(`cut at the side: ${name}`);
        if (low || !now?.contains(e) || !e.closest("[data-held]")) continue; // the rest scrolls
        if (r.bottom > innerHeight + 1) out.push(`below the screen by ${Math.round(r.bottom - innerHeight)}: ${name}`);
        if (r.top < menu - 14) out.push(`under the menu by ${Math.round(menu - r.top)}: ${name}`);
      }
      const { violations } = await globalThis.axe.run({ exclude: ["[data-cut=giant]"] }, { resultTypes: ["violations"] }); // a word cut along the giant's outline: see.mjs measures that
      for (const v of violations) out.push(`axe ${v.id} x${v.nodes.length}: ${v.nodes[0].target} ${v.nodes[0].failureSummary.split("\n")[1] ?? ""}`);
      return out;
    }, low);
    for (const f of [...found, ...(await see(page, lab, { low }))]) fault(`${step}: ${f}`);
  };
  /** Looks again and again while something moves. */
  const during = async (step, times, wait) => {
    for (let i = 0; i < times; i++) {
      await sleep(wait);
      for (const f of await see(page, lab, { low })) fault(`${step}, ${i + 1} of ${times}: ${f}`);
    }
  };
  /** To a chapter: `at` 0 is its top, 1 its end. In a low window it scrolls like paper, and a link lands on its top. */
  const go = async (id, at = low ? 0 : 0.5) => {
    await page.evaluate((id, at) => {
      const e = document.querySelector(`section[data-chapter="${id}"]`);
      scrollTo({ top: e.offsetTop + (e.offsetHeight - innerHeight) * at, behavior: "instant" });
    }, id, at);
    await sleep(1300);
  };
  /** Presses the first thing with one of these names, in the chapter on screen if it is there. */
  const press = async (...names) => {
    const el = await page.evaluateHandle((names) => {
      const now = document.querySelector(`section[data-chapter="${document.documentElement.dataset.chapter}"]`);
      const all = [now, document].flatMap((p) => [...(p?.querySelectorAll("main :is(a, button, [role=button])") ?? [])]).filter((e) => !e.disabled && e.checkVisibility({ visibilityProperty: true }));
      return names.map((t) => all.find((e) => (e.ariaLabel ?? e.textContent).trim() === t)).find(Boolean) ?? null;
    }, names);
    if (!el.asElement()) return fault(`nothing to press called "${names[0]}"`);
    if (has("--keys")) {
      await el.focus();
      await page.keyboard.press("Enter");
    } else await el.click();
  };
  const text = (at) => page.$eval(at, (e) => e.innerText);

  await play({ page, look, during, shot, go, press, text, fault, must: (ok, what) => ok || fault(`not so: ${what}`) });
  const fps = await page.evaluate(() => new Promise((done) => {
    let [frames, start] = [0, performance.now()];
    const tick = (t) => (frames++, t - start > 2000 ? done(Math.round((frames * 1000) / (t - start))) : requestAnimationFrame(tick));
    requestAnimationFrame(tick);
  }));
  for (const f of await sweep(page, lab, { low })) fault(f);
  await browser.close();
  console.log(faults.size ? "BAD " : "ok  ", name, size, theme, `${fps} fps`, ...[...faults].map((f) => `\n       ${f}`));
  return faults.size;
}

/** Visits every page at every size in every theme, two at a time: with more the frame rate says nothing. */
export async function visits(pages, sizes = "1564x880,360x640,390x844,820x1180,844x390,1024x768,1366x625,1564x730,1920x1080") {
  const jobs = pages.flatMap((p) => arg("--sizes", sizes).split(",").flatMap((size) => arg("--themes", "light,dark").split(",").map((theme) => ({ ...p, size, theme }))));
  let bad = 0;
  const lane = async () => { for (let j; (j = jobs.shift()); ) bad += await visit(j); };
  await Promise.all([lane(), lane()]);
  process.exit(bad ? 1 : 0);
}
