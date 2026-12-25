// Opens a page in a real browser and checks it: node checks/look.mjs <page: home, proof, ...> [--shots folder] [--sizes 390,1440] [--wait ms]
// For every size and theme: nothing sideways, no console errors, axe clean. Needs puppeteer-core and axe-core from SHOTS.
import { createRequire } from "node:module";
import { mkdirSync } from "node:fs";
const require = createRequire(process.env.SHOTS ?? "E:/chandan/.tools/shots/");
const puppeteer = require("puppeteer-core");
const axe = require.resolve("axe-core/axe.min.js");
const arg = (n, d) => (process.argv.includes(n) ? process.argv[process.argv.indexOf(n) + 1] : d);
const name = process.argv[2] ?? "home";
const path = name === "home" ? "/" : `/${name}/`; // names, because Git Bash turns "/" into a Windows path
const folder = arg("--shots", "");
const sizes = arg("--sizes", "360,390,820,1440,1920").split(",").map(Number);
const wait = Number(arg("--wait", "2500"));
const base = process.env.BASE ?? "http://localhost:3210";
if (folder) mkdirSync(folder, { recursive: true });
const open = () => puppeteer.launch({ executablePath: process.env.CHROME ?? "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", headless: true });
// one browser for each theme: two pages of one browser share their storage, and the one behind stops drawing
const browsers = { light: await open(), dark: await open() };
let bad = 0;
const one = async (width, theme) => {
  const page = await browsers[theme].newPage();
  const errors = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.setViewport({ width, height: width < 600 ? 844 : 900, deviceScaleFactor: 1, hasTouch: width < 900, isMobile: width < 600 });
  if (process.argv.includes("--still")) await page.emulateMediaFeatures([{ name: "prefers-reduced-motion", value: "reduce" }]);
  await page.evaluateOnNewDocument((t) => localStorage.setItem("theme", t), theme);
  await page.goto(base + path, { waitUntil: "load", timeout: 90000 });
  await new Promise((r) => setTimeout(r, wait));
  await page.evaluate(async () => { // read down the page once, so everything that waits to be seen has been
    for (let y = 0; y < document.body.scrollHeight; y += 500) {
      scrollTo(0, y);
      await new Promise((r) => setTimeout(r, 90));
    }
    await new Promise((r) => setTimeout(r, 1500));
    scrollTo(0, 0);
  });
  const side = await page.evaluate(() => {
    const w = document.documentElement.clientWidth;
    const out = [...document.querySelectorAll("body *")].filter((e) => {
      const r = e.getBoundingClientRect();
      return r.width && r.right > w + 1 && !e.closest("svg") && getComputedStyle(e).position !== "fixed" && !e.closest("[data-may-overflow]");
    });
    return { sideways: document.documentElement.scrollWidth - w, out: out.slice(0, 4).map((e) => `${e.tagName}.${e.className}`) };
  });
  await page.addScriptTag({ path: axe });
  const faults = await page.evaluate(async () => (await globalThis.axe.run(document, { resultTypes: ["violations"] })).violations.map((v) => `${v.id} x${v.nodes.length}: ${v.nodes[0].target} ${v.nodes[0].failureSummary.split("\n")[1] ?? ""}`));
  if (folder) await page.screenshot({ path: `${folder}/${name}-${width}-${theme}.png`, fullPage: process.argv.includes("--full") });
  const ok = !errors.length && side.sideways <= 0 && !faults.length;
  bad += !ok;
  console.log(ok ? "ok  " : "BAD ", width, theme, ok ? "" : JSON.stringify({ errors: errors.slice(0, 3), side, faults }, null, 1));
  await page.close();
};
for (const w of sizes) await Promise.all(["light", "dark"].map((t) => one(w, t)));
await Promise.all(Object.values(browsers).map((b) => b.close()));
process.exit(bad ? 1 : 0);
