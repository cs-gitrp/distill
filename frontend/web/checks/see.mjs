// What is really behind every word on the screen, at this very moment. It freezes the page, takes a picture without the
// letters, and looks at the pixels where the letters were. A word has to stand on one flat colour it can be read on: not
// on a creature, a bead, another word or the menu. Only display words that touch a body on purpose may: `data-through`
// passes between the two, `data-on-body` is written on one. They are still measured for contrast.

/** Lets a check stop time: animation frames wait and CSS animations pause while it looks. */
export const stoppable = (page) =>
  page.evaluateOnNewDocument(() => {
    const raf = globalThis.requestAnimationFrame.bind(globalThis);
    const waiting = [];
    let held = false;
    globalThis.requestAnimationFrame = (f) => raf((t) => (held ? waiting.push(f) : f(t)));
    const later = globalThis.setTimeout; // or the words change between measuring them and taking the picture
    globalThis.setTimeout = (f, ms, ...a) => later(() => (held ? waiting.push(() => f(...a)) : f(...a)), ms);
    let paused = []; // kept here: one that is stopped on its last frame is no longer among the page's animations
    globalThis.stopTime = async (stop) => {
      held = stop;
      if (stop) await new Promise((done) => later(done, 40)); // what had begun to change is on the page by then
      if (stop) for (const a of document.getAnimations()) a.playState === "running" && (a.pause(), paused.push(a));
      else for (const a of paused.splice(0)) a.play();
      const still = Promise.all(paused.map((a) => a.ready.catch(() => {}))); // a pause takes until the next frame
      if (!stop) for (const f of waiting.splice(0)) globalThis.requestAnimationFrame(f);
      return still.then(() => {});
    };
  });

const BARE = "*, *::before, *::after { -webkit-text-fill-color: transparent !important; text-decoration-color: transparent !important; -webkit-text-stroke-color: transparent !important; caret-color: transparent !important; }";

/** Answers the faults on screen now. `lab` is an empty page of the same browser: it takes the picture apart. */
export async function see(page, lab, { low = false } = {}) {
  await page.evaluate(() => stopTime(true));
  const { lines, out } = await page.evaluate((low) => {
    const [lines, out] = [[], []];
    const seen = new Map();
    /** How much of an element can be seen: its own and all its parents' opacity. */
    const shown = (e) => {
      if (!e || e === document.documentElement) return 1;
      if (seen.has(e)) return seen.get(e);
      const s = getComputedStyle(e);
      const v = s.visibility === "hidden" && e.nodeType === 1 ? 0 : +s.opacity * (e.parentElement ? shown(e.parentElement) : 1);
      seen.set(e, v);
      return v;
    };
    /** On its way in or out: such a fade takes a moment, and nobody reads it before it has arrived. */
    const fading = (e) => shown(e) < 0.97 && document.getAnimations().some((a) => a.effect?.target?.contains?.(e) && a.effect.getKeyframes().some((k) => "opacity" in k));
    /** The outlines a word is cut along: only what is inside all of them can be seen. */
    const cuts = (e) => {
      const all = [];
      for (let p = e; p; p = p.parentElement) {
        const { clipPath } = getComputedStyle(p);
        const side = clipPath.match(/^inset\((.*?)\)$/)?.[1].split(" ");
        if (side && p.clientWidth > 1) {
          const b = p.getBoundingClientRect();
          const [t, r, d, l] = [0, 1, 2, 3].map((i) => { const v = side[i] ?? side[i - 2] ?? side[0]; return v.endsWith("%") ? (parseFloat(v) / 100) * (i % 2 ? b.width : b.height) : parseFloat(v); });
          all.push({ rule: "nonzero", points: [[b.left + l, b.top + t], [b.right - r, b.top + t], [b.right - r, b.bottom - d], [b.left + l, b.bottom - d]] });
        }
        const m = clipPath.match(/^polygon\((?:(evenodd|nonzero),)?(.*)\)$/);
        const box = m && p.getBoundingClientRect();
        if (m) all.push({ rule: m[1] ?? "nonzero", points: m[2].split(",").map((q) => q.trim().split(" ").map(parseFloat)).map(([x, y]) => [x + box.left, y + box.top]) });
      }
      return all;
    };
    /** What its boxes leave of a line: a list that scrolls or a text of three lines at most shows only a part. */
    const boxed = (e, r) => {
      const b = { left: Math.max(0, r.left), right: Math.min(innerWidth, r.right), top: Math.max(0, r.top), bottom: Math.min(innerHeight, r.bottom) };
      for (let p = e; p && p !== document.body; p = p.parentElement) {
        if (getComputedStyle(p).overflow === "visible") continue;
        const q = p.getBoundingClientRect();
        Object.assign(b, { left: Math.max(b.left, q.left), right: Math.min(b.right, q.right), top: Math.max(b.top, q.top), bottom: Math.min(b.bottom, q.bottom) });
      }
      return b;
    };
    // what has a ground of its own (the menu, a table) lies over a page that scrolls under it
    const plates = [...document.querySelectorAll(".head, [data-plate]")].filter((e) => shown(e) > 0.97 && !/, 0\)$|transparent/.test(getComputedStyle(e).backgroundColor)).map((e) => ({ e, r: e.getBoundingClientRect() }));
    const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    const range = document.createRange();
    for (let n; (n = walk.nextNode()); ) {
      const e = n.parentElement;
      if (!/[\p{L}\p{N}]/u.test(n.data) || e.closest("script, style, noscript, svg, .skip, option, nextjs-portal, [data-may-overflow], [data-drawn], details:not([open]) > :not(summary)") || shown(e) < 0.35 || e.clientWidth === 1 || fading(e)) continue;
      const s = getComputedStyle(e);
      if (/, 0\)$/.test(s.webkitTextFillColor)) continue; // left empty on purpose, like the place a word was taken from
      const block = e.closest("p, h1, h2, h3, li, dt, dd, button, a, legend, label, summary, th, td") ?? e;
      // the letters without the spaces around them: a space may reach under the paper next to it
      range.setStart(n, n.data.search(/\S/));
      range.setEnd(n, n.data.trimEnd().length);
      for (const r of range.getClientRects()) {
        const { left, right, top, bottom } = boxed(e, r);
        if (right - left < 4 || bottom - top < r.height * 0.6) continue;
        if (plates.some((p) => !p.e.contains(e) && !e.closest(".head") && left < p.r.right && right > p.r.left && top < p.r.bottom && bottom > p.r.top)) continue;
        const size = parseFloat(s.fontSize);
        lines.push({
          text: n.data.trim().slice(0, 34), left, right, size,
          // the letters, not the air above and below them
          top: Math.max(0, r.top + (r.height - size) / 2 + size * 0.2), bottom: Math.min(innerHeight, r.bottom - (r.height - size) / 2 - size * 0.16),
          colour: s.webkitTextFillColor, alpha: shown(e), big: size >= 24 || (size >= 18.6 && +s.fontWeight >= 700), through: Boolean(e.closest("[data-through], [data-on-body]")), cuts: cuts(e),
          // letters with an edge of their own are read against that edge
          rim: parseFloat(s.webkitTextStrokeWidth) > 2.5 && s.paintOrder.startsWith("stroke") ? s.webkitTextStrokeColor : null,
          block: (block.id0 ??= `b${Math.random()}`), head: Boolean(e.closest(".head")), moving: Boolean(e.closest("[data-pill], [data-flies]")),
        });
      }
    }
    // what is under a word on its way from one place to the other is covered for a moment: that word is what one looks at
    const flying = [...document.querySelectorAll("[data-flies]")].map((e) => e.getBoundingClientRect());
    for (let i = lines.length; i--; ) if (flying.some((f) => !lines[i].moving && lines[i].left < f.right && lines[i].right > f.left && lines[i].top < f.bottom && lines[i].bottom > f.top)) lines.splice(i, 1);
    // a word on another word
    for (const [i, a] of lines.entries())
      for (const b of lines.slice(i + 1))
        if (a.block !== b.block && !(a.moving && b.moving) && Math.min(a.right, b.right) - Math.max(a.left, b.left) > 5 && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 4) out.push(`"${a.text}" lies on "${b.text}"`);
    // one word alone on the last line, and names that are broken in two
    for (const e of document.querySelectorAll("p, h1, h2, h3, h1 span, li, dd, dt, legend, label")) {
      if (e.querySelector("p, li, div, dl, h2, h3") || e.closest("[data-may-overflow], [data-verbatim], details:not([open]) > :not(summary)") || shown(e) < 0.35) continue;
      const box = e.getBoundingClientRect();
      if (!box.width || box.bottom < 0 || box.top > innerHeight) continue;
      const rows = [];
      const inner = document.createTreeWalker(e, NodeFilter.SHOW_TEXT);
      for (let n; (n = inner.nextNode()); )
        for (const m of n.data.matchAll(/\S+/g)) {
          range.setStart(n, m.index);
          range.setEnd(n, m.index + m[0].length);
          const rects = [...range.getClientRects()].filter((r) => r.width > 1);
          if (!rects.length) continue;
          if (rects.length > 1 && Math.abs(rects[0].top - rects.at(-1).top) > 6 && !/[/_\\]|\.json|:\/\//.test(m[0]) && m[0].length < 32 && !/[—–]|^\p{Ll}+(-\p{Ll}+)+\P{L}*$/u.test(m[0])) out.push(`broken in two: "${m[0]}"`);
          const r = rects.at(-1);
          const row = rows.find((x) => Math.abs(x.y - (r.top + r.bottom) / 2) < r.height * 0.6);
          if (row) Object.assign(row, { n: row.n + 1, left: Math.min(row.left, r.left), right: Math.max(row.right, r.right) });
          else rows.push({ y: (r.top + r.bottom) / 2, n: 1, left: r.left, right: r.right, word: m[0] });
        }
      const last = rows.at(-1);
      const widest = Math.max(...rows.map((r) => r.right - r.left));
      if (rows.length > 1 && last.n === 1 && last.right - last.left < widest * 0.34 && !low) out.push(`"${last.word}" alone on the last line of "${e.textContent.trim().slice(0, 26)}"`);
    }
    return { lines, out };
  }, low);
  const bare = await page.addStyleTag({ content: BARE });
  const png = await page.screenshot({ encoding: "base64" });
  await bare.evaluate((e) => e.remove());
  await page.evaluate(() => stopTime(false));
  const { width } = page.viewport();
  const more = await lab.evaluate(async (png, lines, width) => {
    const im = new Image();
    im.src = `data:image/png;base64,${png}`;
    await im.decode();
    const c = Object.assign(document.createElement("canvas"), { width: im.width, height: im.height });
    const g = c.getContext("2d", { willReadFrequently: true });
    g.drawImage(im, 0, 0);
    const k = im.width / width;
    const lum = (r, g, b) => [r, g, b].map((v) => ((v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)).reduce((s, v, i) => s + v * [0.2126, 0.7152, 0.0722][i], 0);
    const ratio = (a, b) => (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
    const out = [];
    for (const l of lines) {
      const [x, y, w, h] = [l.left * k, l.top * k, (l.right - l.left) * k, (l.bottom - l.top) * k].map(Math.round);
      if (w < 3 || h < 3) continue;
      const d = g.getImageData(x, y, w, h).data;
      const every = Math.max(1, Math.round(Math.sqrt((w * h) / 4000)));
      const [seen, all] = [new Map(), []];
      const paths = l.cuts.map(({ rule, points }) => [new Path2D(`M${points.map(([a, b]) => `${a * k} ${b * k}`).join("L")}Z`), rule]);
      for (let j = 0; j < h; j += every)
        for (let i = 0; i < w; i += every) {
          if (paths.some(([p, rule]) => !g.isPointInPath(p, x + i, y + j, rule))) continue;
          const at = (j * w + i) * 4;
          const key = (d[at] >> 4) * 256 + (d[at + 1] >> 4) * 16 + (d[at + 2] >> 4);
          all.push([d[at], d[at + 1], d[at + 2]]);
          const was = seen.get(key);
          seen.set(key, { n: (was?.n ?? 0) + 1, c: was?.c ?? all.at(-1) });
        }
      if (all.length < 12) continue; // cut away
      const main = [...seen.values()].sort((a, b) => b.n - a.n)[0].c;
      const flat = all.filter((p) => p.every((v, i) => Math.abs(v - main[i]) < 20)).length / all.length;
      const ink = l.colour.match(/[\d.]+/g).map(Number);
      const alpha = (ink[3] ?? 1) * l.alpha;
      const own = lum(...ink.slice(0, 3).map((v, i) => v * alpha + main[i] * (1 - alpha)));
      // a body is made of beads, each with a spot of light: there most of the ground counts, elsewhere nearly all of it
      const rim = l.rim ? ratio(own, lum(...l.rim.match(/[\d.]+/g).map(Number))) : 0;
      const worst = Math.max(rim, all.map((p) => ratio(own, lum(...p))).sort((a, b) => a - b)[Math.floor(all.length * (l.through ? 0.3 : 0.08))]);
      const need = l.big ? 3 : 4.5;
      if (worst < need - 0.05 && !l.moving) out.push(`hard to read (${worst.toFixed(1)}:1): "${l.text}"`);
      else if (flat < 0.88 && !l.through && !l.moving) out.push(`something behind it (${Math.round((1 - flat) * 100)}%): "${l.text}"`);
    }
    return out;
  }, png, lines, width);
  return [...new Set([...out, ...more])];
}

/** Scrolls through the whole page and looks everywhere on the way, so also between two chapters. */
export async function sweep(page, lab, { every = 0.16, low = false, shot } = {}) {
  const faults = new Map();
  const end = await page.evaluate(() => document.documentElement.scrollHeight - innerHeight);
  const { height } = page.viewport();
  for (let y = 0; ; y = Math.min(end, y + height * every)) {
    await page.evaluate((y) => scrollTo({ top: y, behavior: "instant" }), y);
    await new Promise((r) => setTimeout(r, 160));
    const found = await see(page, lab, { low });
    for (const f of found) if (!faults.has(f)) faults.set(f, (y / height).toFixed(2));
    if (found.length && shot) await shot(y);
    if (y >= end) break;
  }
  return [...faults].map(([f, at]) => `${at} screens down: ${f}`);
}
