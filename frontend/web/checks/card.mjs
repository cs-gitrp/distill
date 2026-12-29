// The picture people see when somebody shares the address: the home page itself, 1200 by 630, without its buttons.
//   node checks/card.mjs   (with the page running at BASE; writes app/opengraph-image.jpg)
import { createRequire } from "node:module";
const puppeteer = createRequire(process.env.SHOTS ?? "E:/chandan/.tools/shots/")("puppeteer-core");
const browser = await puppeteer.launch({ executablePath: process.env.CHROME ?? "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", headless: true });
const page = await browser.newPage();
await page.setViewport({ width: 1200, height: 630 });
await page.emulateMediaFeatures([{ name: "prefers-reduced-motion", value: "reduce" }]);
await page.evaluateOnNewDocument(() => localStorage.setItem("theme", "light"));
await page.goto(process.env.BASE ?? "http://localhost:3210/", { waitUntil: "load", timeout: 90_000 });
await page.addStyleTag({ content: "header nav, header button, .skip, [data-chapter=you] p, nextjs-portal { display: none !important } .mark { font-size: 2.3rem !important } h1 { font-size: 6.1rem !important; margin-top: 1.1rem !important }" });
await page.evaluate(() => dispatchEvent(new Event("resize")));
await new Promise((r) => setTimeout(r, 2500));
await page.screenshot({ path: process.argv[2] ?? "app/opengraph-image.jpg", type: "jpeg", quality: 88 });
await browser.close();
