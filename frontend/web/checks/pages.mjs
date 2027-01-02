// Uses Replay, Proof, Logbook and the page for a wrong address in a real browser, and checks every step of them:
//   node checks/pages.mjs [replay|proof|logbook|lost] [options, see visit.mjs]
import { readFileSync } from "node:fs";
import { has, sleep, still, visits } from "./visit.mjs";
const runs = JSON.parse(readFileSync(new URL("../data/runs.json", import.meta.url))).runs;
const NUMBERS = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven"];

const PAGES = {
  async replay({ page, look, during, go, press, text, must }) {
    if (!still) await during("feeding", 5, 600);
    await look("feeding");
    await press("Pause", "Play again");
    await page.keyboard.press("k");
    await page.keyboard.press("j");
    await sleep(400);
    await look("one call on");
    for (const [i, run] of runs.entries()) {
      if (i) await press("Ask another");
      await sleep(500);
      must((await text("h1")).includes(NUMBERS[run.steps.length]), `the headline counts the calls of question ${i + 1}`);
      // to the end, the way somebody drags the bead there
      const { x, y, width } = await page.$eval("input[type=range]", (e) => ({ x: e.getBoundingClientRect().x, y: e.getBoundingClientRect().y + 20, width: e.getBoundingClientRect().width }));
      await page.mouse.click(x + width - 1, y);
      await sleep(900);
      await look(`question ${i + 1}, eaten`);
      must(!(await text("section[data-chapter=meals]")).includes("Chewing"), `question ${i + 1} is over at the end of the table`);
    }
    await go("receipt", 0);
    await sleep(1800);
    await look("bill");
    must((await text("main dl")).includes("A thousand like it"), "the bill is there");
    await go("receipt", 1);
    await look("end of the bill");
    await go("meals", 0);
    await press("Play again", "Play");
  },
  async proof({ page, look, during, go, press, text, must }) {
    const jump = "section[data-chapter=jump]";
    if (!still) await during("the bar comes down", 5, 300);
    // with a result it jumps three times first, and takes the bar along each time
    await page.waitForFunction((at) => document.querySelector(`${at} h2`).innerText !== "Watch.", { timeout: 20_000 }, jump);
    await sleep(1500);
    await look("bar");
    const grip = () => page.$eval("[data-grip]", (e) => ({ x: e.getBoundingClientRect().x + e.getBoundingClientRect().width * 0.4, y: e.getBoundingClientRect().y + e.getBoundingClientRect().height / 2 }));
    const { x, y } = await grip();
    await page.mouse.move(x, y);
    await page.mouse.down();
    await page.mouse.move(x, y + 90, { steps: 8 });
    await sleep(100);
    await look("pulled");
    await page.mouse.up();
    await sleep(2500);
    must((await text(`${jump} h2`)).startsWith("No."), "a pulled bar is refused");
    must(Math.abs((await grip()).y - y) < 1, "the bar is back where it was");
    await press("Make it jump", "Jump again");
    if (!still) await during("jump", 6, 90);
    await sleep(500);
    await press("Pull the bar");
    if (!still) await during("pulled with a button", 3, 90);
    await sleep(2500);
    must((await text(`${jump} h2`)).startsWith("No."), "the button pulls it too");
    await go("sheet", 0);
    await look("conditions");
    await go("sheet", 1);
    await look("announced");
    await go("key", 1);
    await press("Let it in anyway");
    if (!still) await during("knocking", 3, 120);
    await sleep(700);
    await look("key");
  },
  async logbook({ page, look, during, go, press, text, must }) {
    const says = (words) => page.waitForFunction((w) => [...document.querySelectorAll("main [role=status], main h2")].some((e) => e.innerText.includes(w)), { timeout: 9000 }, words).catch(() => must(false, `it says "${words}"`));
    await sleep(1200);
    await look("string");
    await press("Check every bead");
    await says("It holds.");
    await look("it holds");
    await go("beads", 0);
    await look("entries");
    await press("Change this one");
    await page.waitForSelector("textarea");
    await page.keyboard.type("Really: ");
    await look("forging");
    await page.keyboard.press("Enter");
    if (!still) await during("snapping", 8, 120);
    await says("Entry 1 was changed.");
    must(!(await text("main")).includes("It holds."), "a forgery isn't called fine");
    await sleep(900);
    await look("snapped");
    await go("beads", 1);
    await look("below the break");
    await page.evaluate(() => document.querySelectorAll("main details").forEach((d) => { d.open = true; }));
    await sleep(1500);
    await look("small print open");
    await go("beads", 1);
    await look("small print of the last");
    await page.evaluate(() => document.querySelectorAll("main details").forEach((d) => { d.open = false; }));
    await sleep(400);
    await press("Put the real words back");
    await sleep(1500);
    await go("string", 0);
    await press("Check every bead");
    await says("It holds.");
    await go("tail", 1);
    await look("tail");
  },
  async lost({ look, during, press, text, must }) {
    if (!still) await during("arriving", 5, 400);
    await sleep(1500);
    const first = await text("h2");
    await look("lost");
    await press("Ask it again");
    await sleep(1500);
    must((await text("h2")) !== first, "it says something else when it is asked again");
    await look("again");
  },
};
const names = Object.keys(PAGES).filter(has);
await visits((names.length ? names : Object.keys(PAGES)).map((name) => ({ name, path: `${name === "lost" ? "nowhere" : name}/`, play: PAGES[name], quiet: (m) => name === "lost" && m.includes("404") })));
