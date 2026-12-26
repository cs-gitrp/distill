// Plays the home page through in a real browser, the way a visitor would, and checks every step of it:
//   node checks/home.mjs [--sizes 390x844,1440x900] [--themes light,dark] [--shots folder] [--still] [--keys]
// The first visit also waits: nothing may be answered for a visitor who does nothing. At each step: nothing sideways, no text cut off
// or under the menu, every word on a ground it can be read on (see.mjs), axe clean, no console errors. The same words are looked at
// in the middle of the film, of a jump and of the whole way down the page. Also the frame rate.
// --still asks for reduced motion, --keys answers with the keyboard only. Needs puppeteer-core and axe-core from SHOTS.
import { createRequire } from "node:module";
import { mkdirSync, readFileSync } from "node:fs";
import { see, stoppable, sweep } from "./see.mjs";
const require = createRequire(process.env.SHOTS ?? "E:/chandan/.tools/shots/");
const puppeteer = require("puppeteer-core");
const axe = require.resolve("axe-core/axe.min.js");
const arg = (n, d) => (process.argv.includes(n) ? process.argv[process.argv.indexOf(n) + 1] : d);
const has = (n) => process.argv.includes(n);
const folder = arg("--shots", "");
const base = process.env.BASE ?? "http://localhost:3210/";
const still = has("--still");
const lesson = JSON.parse(readFileSync(new URL("../data/lesson.json", import.meta.url)));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
if (folder) mkdirSync(folder, { recursive: true });
let bad = 0;

async function visit(size, theme, waits) {
  const [width, height] = size.split("x").map(Number);
  const low = height <= 560; // there the page scrolls like paper
  const browser = await puppeteer.launch({ executablePath: process.env.CHROME ?? "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", headless: true, args: ["--use-angle=d3d11", "--ignore-gpu-blocklist"] });
  const page = await browser.newPage();
  const lab = await browser.newPage(); // where the pictures are taken apart
  await page.bringToFront();
  await stoppable(page);
  const faults = new Set();
  page.on("console", (m) => m.type() === "error" && faults.add(`console: ${m.text().slice(0, 200)}`));
  page.on("pageerror", (e) => faults.add(`error: ${String(e).slice(0, 200)}`));
  await page.setViewport({ width, height, isMobile: width < 600, hasTouch: width < 900 });
  if (still) await page.emulateMediaFeatures([{ name: "prefers-reduced-motion", value: "reduce" }]);
  await page.evaluateOnNewDocument((t) => localStorage.setItem("theme", t), theme);
  await page.goto(base, { waitUntil: "load", timeout: 90_000 });
  await page.addScriptTag({ path: axe });
  let n = 0;
  const look = async (name) => {
    if (folder) await page.screenshot({ path: `${folder}/${size}-${theme}-${String(n++).padStart(2, "0")}-${name}.jpg`, type: "jpeg", quality: 80 });
    const found = await page.evaluate(async (low) => {
      const out = [];
      if (document.documentElement.scrollWidth > innerWidth || visualViewport.scale < 1) out.push(`sideways by ${document.documentElement.scrollWidth - innerWidth}`);
      const menu = document.querySelector("header").getBoundingClientRect().bottom;
      const now = document.querySelector(`section[data-chapter="${document.documentElement.dataset.chapter}"]`);
      for (const e of now.querySelectorAll("h1 span, h2, p, a, button, [role=button], legend, label")) {
        const r = e.getBoundingClientRect();
        if (r.width < 2 || getComputedStyle(e).visibility === "hidden") continue; // or only for somebody who listens
        const name = `"${e.textContent.trim().slice(0, 30)}"`;
        if (r.left < -1 || r.right > innerWidth + 1) out.push(`cut at the side: ${name}`);
        if (!low && r.bottom > innerHeight + 1) out.push(`below the screen by ${Math.round(r.bottom - innerHeight)}: ${name}`);
        if (!low && r.top < menu - 14) out.push(`under the menu by ${Math.round(menu - r.top)}: ${name}`);
      }
      const { violations } = await globalThis.axe.run(document, { resultTypes: ["violations"] });
      for (const v of violations) out.push(`axe ${v.id} x${v.nodes.length}: ${v.nodes[0].target} ${v.nodes[0].failureSummary.split("\n")[1] ?? ""}`);
      return out;
    }, low);
    for (const f of [...found, ...(await see(page, lab, { low }))]) faults.add(`${name}: ${f}`);
  };
  /** Looks again and again while something moves. */
  const during = async (name, times, wait) => {
    for (let i = 0; i < times; i++) {
      await sleep(wait);
      for (const f of await see(page, lab, { low })) faults.add(`${name}, ${i + 1} of ${times}: ${f}`);
    }
  };
  const go = async (id) => {
    await page.evaluate((i) => {
      const e = document.getElementById(i);
      // where words scroll like paper, a link lands on the top of a chapter
      scrollTo({ top: e.offsetTop + (innerHeight <= 560 ? 0 : (e.offsetHeight - innerHeight) / 2), behavior: "instant" });
    }, id);
    await sleep(1300);
  };
  const press = async (text) => {
    const el = await page.evaluateHandle((t) => {
      const now = document.querySelector(`section[data-chapter="${document.documentElement.dataset.chapter}"]`);
      return [...now.querySelectorAll("a, button, [role=button]")].find((x) => x.textContent.trim() === t) ?? null;
    }, text);
    if (!el.asElement()) return faults.add(`nothing to press called "${text}"`);
    if (has("--keys")) {
      await el.focus();
      await page.keyboard.press("Enter");
    } else await el.click();
  };

  if (!still) {
    await during("film", waits ? 16 : 6, 300);
    if (folder) await page.screenshot({ path: `${folder}/${size}-${theme}-${String(n++).padStart(2, "0")}-film.jpg`, type: "jpeg" });
    await page.keyboard.press("Shift"); // any key ends the film
  }
  await sleep(2600);
  await look("you");
  await go("watch");
  await sleep(still ? 0 : 6000);
  await look("watch");
  await go("copy");
  await look("copy");
  const line = (id) => page.$eval(`#${id} h2`, (e) => e.innerText);
  if (waits) {
    await sleep(12_000);
    await look("psst");
    if (!(await line("copy")).startsWith("Psst")) faults.add(`left alone, the giant says "${await line("copy")}" instead of looking at the right words`);
    if (await page.$("#copy [data-put]")) faults.add("the practice was answered for the visitor");
  }
  for (const c of lesson.copy) {
    await press(c.right);
    if (!still) await during("jump", 6, 90);
    await sleep(500);
    await look("copied");
    await sleep(1300);
  }
  await look("trick");
  await go("exam");
  await look("bar");
  await press("Start the exam");
  await sleep(waits ? 13_000 : 300);
  if (!(await line("exam")).startsWith("One try")) faults.add(`the exam went on by itself: "${await line("exam")}"`);
  const sit = async (missing, name, ends) => {
    for (const c of lesson.exam) {
      if (name) await look(name);
      const wrong = c.answer.find((p) => p.startsWith("{") && p !== `{${c.right}}`)?.slice(1, -1);
      await press(c.id === missing ? wrong : c.right);
      await sleep(c.id === missing ? 600 : 0);
      if (c.id === missing) await press(c.right); // too late: the first one counts
      await sleep(c.teacher_fails ? 3000 : 1800);
    }
    const says = await page.$eval("#exam h2", (e) => e.innerText);
    if (!says.includes(ends)) faults.add(`the exam ends with "${says}", not "${ends}"`);
    const score = await page.$eval("#exam", (e) => e.innerText);
    if (!/\b4\s*of 5/.test(score)) faults.add("one wrong answer out of five isn't 4 of 5");
  };
  await sit(lesson.exam.find((c) => !c.teacher_fails && c.answer.filter((p) => p.startsWith("{")).length > 1).id, "exam", "a no");
  await look("no");
  await press("Sit it again");
  await sleep(300);
  await sit(lesson.exam.find((c) => c.teacher_fails).id, "", "can’t tell");
  await look("cant-tell");
  await go("hundred");
  await sleep(still ? 0 : 3000);
  await look("hundred");
  const fps = await page.evaluate(() => new Promise((done) => {
    let [frames, start] = [0, performance.now()];
    const tick = (t) => (frames++, t - start > 2000 ? done(Math.round((frames * 1000) / (t - start))) : requestAnimationFrame(tick));
    requestAnimationFrame(tick);
  }));
  await go("broken");
  await look("broken");
  await press("Break me");
  await sleep(still ? 300 : 7000);
  await look("caught");
  await go("end");
  await look("end");
  for (const f of await sweep(page, lab, { low })) faults.add(f);
  await browser.close();
  bad += faults.size;
  console.log(faults.size ? "BAD " : "ok  ", size, theme, `${fps} fps`, ...[...faults].map((f) => `\n       ${f}`));
}
const jobs = arg("--sizes", "1564x880,360x640,390x844,820x1180,844x390,1024x768,1366x625,1564x730,1920x1080").split(",").flatMap((s) => arg("--themes", "light,dark").split(",").map((t) => [s, t]));
let first = true;
const lane = async () => { for (let j; (j = jobs.shift()); ) await visit(...j, first && !(first = false)); };
await Promise.all([lane(), lane()]); // two at once: more and the frame rate says nothing
process.exit(bad ? 1 : 0);
