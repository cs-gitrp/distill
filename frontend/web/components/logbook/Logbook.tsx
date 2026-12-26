"use client";
import { useEffect, useRef, useState, type PointerEvent } from "react";
import book from "@/data/ledger.json";
import { fingerprint, holds, read, START, type Line } from "@/lib/ledger";
import { forge, headline, paths, rest, STAMPS } from "@/lib/logbook";
import { day } from "@/lib/format";
import type { Entry } from "@/lib/types";
import { big, low, right, SCALE, small, upright, type Play } from "../stage";
import { calm, useStage, World } from "../useStage";
import css from "./logbook.module.css";
import { Beads } from "./string";

const REPO = "https://github.com/cs-gitrp/distill/blob/main/";
const BARS = "https://github.com/cs-gitrp/distill/tree/main/evals/bars";
const HISTORY = "https://github.com/cs-gitrp/distill/commits/main/results/ledger.jsonl";
const ANNOUNCED = book.some((l) => read(l).kind === "preregister");
const COLOUR: Record<Entry["kind"], string> = { preregister: "#ffd24a", result: "#ff5a1f", decision: "#2f45ff", lesson: "#ffffff", denied: "#39407a" };
type Mark = "holds" | "broken" | "after";
type Chapter = "string" | "beads" | "tail";
const play: Play<Chapter> = {
  ground: { light: { string: "#bfe0ff", beads: "#bfe0ff", tail: "#b9e4c9" }, dark: { string: "#0c2438", beads: "#0c2438", tail: "#0a2a20" } },
  pose(chapter, W, H) {
    const tall = upright(W, H);
    if (low(W, H)) {
      const s = right(W, H);
      if (chapter === "tail") return { big: big(s.x, H * 0.42 + s.r, s.r, { lid: 0.7 }), small: small(s.me, s.floor, s.you) };
      return { big: big(s.x, H * (chapter === "string" ? 0.42 : 1.2) + s.r, s.r, { lid: 0.2 }), small: small(W * -0.3, H * 1.3, s.you) };
    }
    const r = tall ? W * 0.6 : Math.max(W * 0.27, H * 0.46);
    const you = r / SCALE;
    if (chapter === "string") return { big: big(W * (tall ? 0.62 : 0.76), (tall ? Math.max(H * 0.76, Math.min(H * 0.86, 560)) : H * 0.55) + r, r, { lid: 0.2 }), small: small(W * -0.3, H, you) };
    if (chapter === "beads") return { big: big(W * (tall ? 0.62 : 0.76), H * 1.2 + r, r), small: small(W * -0.3, H * 1.3, you) };
    return { big: big(W * (tall ? 0.95 : 0.98), H * (tall ? 0.72 : 0.6) + r, r, { lid: 0.7 }), small: small(W * (tall ? 0.5 : 0.7), H - you * 0.86, you) };
  },
};

/** The ledger. The chain is checked here, in the browser, from the same texts Python hashed. */
export function Logbook() {
  const { root, world, chapter } = useStage<Chapter>(play, "string");
  const [lines, setLines] = useState<Line[]>(book);
  const [prints, setPrints] = useState<string[]>(() => book.map((l) => l.hash));
  const [marks, setMarks] = useState<Mark[]>([]);
  const [busy, setBusy] = useState(false);
  const [forging, setForging] = useState<number | null>(null);
  const pen = useRef<HTMLTextAreaElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const dot = useRef<HTMLSpanElement>(null);
  const list = useRef<HTMLOListElement>(null);
  const tail = useRef<HTMLElement>(null);
  const beads = useRef<Beads | null>(null);
  const forged = lines.findIndex((l, i) => l.text !== book[i]!.text);
  const broken = marks.indexOf("broken");
  const done = marks.length === lines.length && !busy;

  // where the string hangs: from the full stop of the headline, past every entry
  useEffect(() => {
    const b = (beads.current ??= new Beads(canvas.current!, calm()));
    const hang = () => {
      const middle = (e: Element) => {
        const r = e.getBoundingClientRect();
        return { x: r.left + r.width / 2, y: r.top + r.height / 2 + scrollY };
      };
      const pins = [...list.current!.querySelectorAll("[data-pin]")].map(middle);
      b.hang(middle(dot.current!), pins, book.map((l) => COLOUR[read(l).kind]), START, prints, tail.current!.getBoundingClientRect().top + scrollY + innerHeight * 0.4, document.documentElement.scrollHeight - 6);
      if (calm()) b.draw();
    };
    hang();
    void document.fonts.ready.then(hang);
    const size = new ResizeObserver(hang);
    size.observe(list.current!);
    addEventListener("resize", hang);
    return () => {
      size.disconnect();
      removeEventListener("resize", hang);
    };
  }, [prints, forging]);

  useEffect(() => {
    const b = beads.current!;
    const off = new AbortController();
    if (calm()) {
      addEventListener("scroll", () => b.draw(), { signal: off.signal, passive: true });
      return () => off.abort();
    }
    let [frame, before, scrolled] = [0, performance.now(), scrollY];
    const tick = (now: number) => {
      frame = requestAnimationFrame(tick);
      const dt = Math.min(0.02, (now - before) / 1000);
      before = now;
      if (scrollY !== scrolled) b.sway(scrollY - scrolled);
      scrolled = scrollY;
      b.step(dt);
      b.draw();
    };
    frame = requestAnimationFrame(tick);
    addEventListener("pointermove", (e) => b.move(e.pageX, e.pageY, e.movementX, e.movementY), { signal: off.signal, passive: true });
    for (const e of ["pointerup", "pointercancel"]) addEventListener(e, () => b.drop(), { signal: off.signal });
    return () => {
      cancelAnimationFrame(frame);
      off.abort();
    };
  }, []);

  const check = async (all = lines) => {
    setBusy(true);
    setMarks([]);
    const each = calm() ? 0 : Math.max(60, Math.min(420, 2600 / all.length));
    let bad = false;
    for (let i = 0; i < all.length; i++) {
      if (each) await new Promise((r) => setTimeout(r, each));
      const good: boolean = !bad && (await holds(all, i));
      if (good) beads.current?.pulse(i + 1);
      else if (!bad) beads.current?.snap(i + 1);
      const mark: Mark = good ? "holds" : bad ? "after" : "broken";
      if (calm()) beads.current?.draw();
      setMarks((m) => [...m, mark]);
      bad ||= !good;
    }
    setBusy(false);
  };
  const restore = () => {
    setLines(book);
    setPrints(book.map((l) => l.hash));
    setMarks([]);
    setForging(null);
    beads.current?.tie();
    if (calm()) beads.current?.draw();
  };
  const write = async (i: number) => {
    const to = pen.current?.value.trim();
    setForging(null);
    if (!to) return;
    beads.current?.tie();
    const next = book.map((l, j) => (j === i ? { ...l, text: forge(l.text, read(l), to) } : l));
    setLines(next);
    setPrints(await Promise.all(next.map((l) => fingerprint(l.text))));
    void check(next);
  };
  const grab = (e: PointerEvent) => {
    if ((e.target as Element).closest("a, button, textarea, summary")) return;
    if (beads.current?.grab(e.pageX, e.pageY)) e.preventDefault();
  };

  const act = (
    <div className={css.act}>
      <button className="button" onClick={() => void check()} disabled={busy}>{busy ? "Checking" : "Check every bead"}</button>
      {forged >= 0 && <button className="button quiet" onClick={restore} disabled={busy}>Put the real words back</button>}
      <p role="status">
        {!done ? "Your browser works out every fingerprint again." : broken < 0 ? `All ${lines.length} entries hold on to each other: each one carries the fingerprint of the one before.` : `Entry ${broken + 1} no longer fits its fingerprint. Nothing after it can be trusted.`}
      </p>
    </div>
  );

  return (
    <div ref={root} onPointerDown={grab}>
      <World {...world} />
      <canvas ref={canvas} className={css.beads} aria-hidden="true" />
      <section data-chapter="string" className={css.intro}>
        <h1><span>Change a word<i ref={dot}>.</i></span> <span>The string snaps.</span></h1>
        <p className={css.lead}>
          Every small model’s exam is written here before it runs, with the score it has to reach. {ANNOUNCED ? "The result comes after, good or bad." : "None has been announced yet."} Tests of our own tools are <a href={BARS}>registered as files</a>. The small beads under an entry are its fingerprint, and the next entry holds on to them. So nobody can change one old page and leave the rest as it was.
        </p>
        {act}
      </section>

      <section data-chapter="beads" className={css.entries} aria-label="The entries">
        <ol ref={list}>
          {lines.map((line, i) => {
            const e = read(line);
            return (
              <li key={e.seq} id={`entry-${e.seq}`} data-mark={marks[i]} data-forged={i === forged || undefined}>
                <i data-pin aria-hidden="true" className={css.pin} />
                <article>
                  <p className={css.kind}><b>{STAMPS[e.kind]}</b> Entry {e.seq}, <time dateTime={e.at}>{day(e.at.slice(0, 10))}, {e.at.slice(11, 16)} UTC</time></p>
                  {forging === i ? (
                    <form
                      onSubmit={(ev) => {
                        ev.preventDefault();
                        void write(i);
                      }}
                    >
                      <label htmlFor="forge">Change what entry {e.seq} says</label>
                      <textarea
                        id="forge" ref={pen} defaultValue={headline(e)} rows={3} maxLength={600} autoFocus
                        onKeyDown={(k) => {
                          if (k.key === "Escape") setForging(null);
                          if (k.key === "Enter" && !k.shiftKey) {
                            k.preventDefault();
                            void write(i);
                          }
                        }}
                      />
                      <p className={css.act}>
                        <button className="button">Write it in</button>
                        <button type="button" className="button quiet" onClick={() => setForging(null)}>Leave it</button>
                      </p>
                    </form>
                  ) : (
                    <h2>{headline(e)}</h2>
                  )}
                  <dl>
                    {rest(e).map(([name, text]) => (
                      <div key={name}><dt>{name}</dt><dd>{paths(text).map((p, k) => (p.path ? <a key={k} href={REPO + p.path}>{p.text}</a> : p.text))}</dd></div>
                    ))}
                  </dl>
                  {forging !== i && (
                    <p className={css.foot}>
                      {i === forged ? <button className="button" onClick={restore} disabled={busy}>Put the real words back</button> : <button className="button quiet" disabled={busy} onClick={() => setForging(i)}>Change this one</button>}
                      <code title={line.hash}>{(prints[i] ?? "").slice(0, 4)} {(prints[i] ?? "").slice(4, 8)} {(prints[i] ?? "").slice(8, 12)}</code>
                    </p>
                  )}
                </article>
              </li>
            );
          })}
        </ol>
      </section>

      <section ref={tail} data-chapter="tail" className={css.tail}>
        <h2>The next one goes here.</h2>
        <p className={css.lead}>
          The last beads hang loose: no entry holds them yet. Somebody could still leave out the newest pages, or write the string anew from one entry on. Only <a href={HISTORY}>the public history on GitHub</a> shows that. What you change here stays in your browser.
        </p>
      </section>
      {(done || busy) && chapter === "beads" && <div className={css.float}>{act}</div>}
    </div>
  );
}
