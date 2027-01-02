// Plays the home page through in a real browser, the way a visitor would, and checks every step of it, also in the middle of
// the film and of a jump: node checks/home.mjs [options, see visit.mjs]
// The first visit also waits: nothing may be answered for a visitor who does nothing.
import { readFileSync } from "node:fs";
import { sleep, still, visits } from "./visit.mjs";
const lesson = JSON.parse(readFileSync(new URL("../data/lesson.json", import.meta.url)));

let first = true;
async function play({ page, look, during, shot, go, press, text, fault }) {
  const waits = first;
  first = false;
  if (!still) {
    await during("film", waits ? 16 : 6, 300);
    await shot("film");
    await page.keyboard.press("Shift"); // any key ends the film
  }
  await sleep(2600);
  await look("you");
  await go("watch");
  await sleep(still ? 0 : 6000);
  await look("watch");
  await go("copy");
  await look("copy");
  if (waits) {
    await sleep(12_000);
    await look("psst");
    if (!(await text("#copy h2")).startsWith("Psst")) fault(`left alone, the giant says "${await text("#copy h2")}" instead of looking at the right words`);
    if (await page.$("#copy [data-put]")) fault("the practice was answered for the visitor");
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
  if (!(await text("#exam h2")).startsWith("One try")) fault(`the exam went on by itself: "${await text("#exam h2")}"`);
  const sit = async (missing, step, ends) => {
    for (const c of lesson.exam) {
      if (step) await look(step);
      const wrong = c.answer.find((p) => p.startsWith("{") && p !== `{${c.right}}`)?.slice(1, -1);
      await press(c.id === missing ? wrong : c.right);
      await sleep(c.teacher_fails ? 3000 : 1800);
    }
    const says = await text("#exam h2");
    if (!says.includes(ends)) fault(`the exam ends with "${says}", not "${ends}"`);
    if (!/\b4\s*of 5/.test(await text("#exam"))) fault("one wrong answer out of five isn't 4 of 5");
  };
  await sit(lesson.exam.find((c) => !c.teacher_fails && c.answer.filter((p) => p.startsWith("{")).length > 1).id, "exam", "a no");
  await look("no");
  await press("Sit it again");
  await sleep(300);
  await sit(lesson.exam.find((c) => c.teacher_fails).id, "", "can’t tell");
  await look("cannot tell");
  await go("hundred");
  await sleep(still ? 0 : 3000);
  await look("hundred");
  await go("broken");
  await look("broken");
  await press("Break me");
  await sleep(still ? 300 : 7000);
  await look("caught");
  await go("end");
  await look("end");
  await go("hundred"); // where the most is moving, for the frame rate
}
await visits([{ name: "home", path: "", play }]);
