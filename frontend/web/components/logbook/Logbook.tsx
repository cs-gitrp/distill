"use client";
import { Fragment, useEffect, useRef, useState, type PointerEvent } from "react";
import book from "@/data/ledger.json";
import { fingerprint, holds, read, START, type Line } from "@/lib/ledger";
import { forge, headline, paths, rest, STAMPS } from "@/lib/logbook";
import { day } from "@/lib/format";
import type { Entry } from "@/lib/types";
import type { Room } from "@/lib/room";
import { keep } from "../Keep";
import { big, faces, SCALE, small, type Play } from "../stage";
import { calm, useStage, World } from "../useStage";
import css from "./logbook.module.css";
import { Beads } from "./string";

/** What an entry says, with its files as links. A link breaks as a whole, and keeps the comma after it. */
function Said({ text }: { text: string }) {
  const all = paths(text);
  return all.map((p, k) => {
    const mark = /^[;,.)]+/;
    if (!p.path) return <Fragment key={k}>{keep(all[k - 1]?.path ? p.text.replace(mark, "") : p.text)}</Fragment>;
    return <span key={k} className={css.path}><a href={REPO + p.path}>{p.text}</a>{all[k + 1]?.text.match(mark)?.[0]}</span>;
  });
}

const REPO = "https://github.com/cs-gitrp/distill/blob/main/";
const BARS = "https://github.com/cs-gitrp/distill/tree/main/evals/bars";
const HISTORY = "https://github.com/cs-gitrp/distill/commits/main/results/ledger.jsonl";
const ANNOUNCED = book.some((l) => read(l).kind === "preregister");
const COLOUR: Record<Entry["kind"], string> = { preregister: "#ffd24a", result: "#ff5a1f", decision: "#2f45ff", lesson: "#ffffff", denied: "#39407a" };
type Mark = "holds" | "broken" | "after";
type Chapter = "string" | "beads" | "tail";
/** Where the string hangs, in px from the left. The full stop of the headline decides it; everything else follows. */
let plumb = 0;
const string = (m: Room) => plumb || m.W * (m.tall ? 0.87 : 0.62);
/** A body is wider than its radius near the ground. */
const WIDE = 1.07;
/** How far down the window the string ends at the foot of the page. */
const END = { tall: 0.68, wide: 0.4 };

/* The words are left of the string, the giant is right of it and reads along. Nothing ever crosses the string. */
const play: Play<Chapter> = {
  ground: { light: { string: "#bfe0ff", beads: "#bfe0ff", tail: "#b9e4c9" }, dark: { string: "#0c2438", beads: "#0c2438", tail: "#0a2a20" } },
  pose(chapter, m) {
    const { W, H, tall } = m;
    const x = string(m);
    if (tall) {
      const r = W * 0.55;
      const you = Math.min(r / SCALE, W - x + W * 0.05);
      const reads = { lid: 0.2, turn: 0.3 };
      if (chapter === "string") return { big: big(x - W * 0.045 - r * WIDE, Math.max(H * 0.72, m.under() + H * 0.05) + r, r, reads), small: small(x, H * 1.3, you) };
      if (chapter === "beads") return { big: big(x - W * 0.045 - r * WIDE, H * 1.2 + r, r, reads), small: small(x, H * 1.3, you) };
      const under = m.under();
      const me = Math.max(W * 0.1, Math.min(you, (H * 0.965 - under - H * 0.09) / 1.96)); // the bead on its head needs room as well
      return { big: big(W * 0.36, Math.max(H * 0.72, m.under(0, W * 0.7) + H * 0.05) + r, r, { lid: 0.7, turn: -0.2 }), small: small(Math.min(x, W * 0.97 - me * 1.06), H * 0.965 - me * 0.96, me, { pitch: 0.1 }) };
    }
    const r = Math.min(W * 0.34, H * 0.62);
    const you = r / SCALE;
    const reads = { lid: 0.16, turn: -0.42, tilt: -0.08 };
    const him = (top: number, more = {}) => big(x + W * 0.022 + r * WIDE, top + r, r, { ...reads, ...more });
    if (chapter === "tail") return faces(m, { big: him(H * 0.52, { lid: 0.66 }), small: small(x, H * 0.965 - you * 0.96, you, { up: 0.42, pitch: 0.12 }) }, 1);
    return { big: him(Math.max(H * (chapter === "string" ? 0.4 : 0.46), m.under(x + W * 0.02) + H * 0.05)), small: small(x, H * 1.4, you) };
  },
};

/** The ledger. The chain is checked here, in the browser, from the same texts Python hashed. */
export function Logbook() {
  const { root, stage, world, chapter } = useStage<Chapter>(play, "string");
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
  /** The bead that isn't on the string yet: the small one has it on its head. */
  const next = useRef<{ x: number; y: number; label: string } | null>(null);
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
      const from = middle(dot.current!);
      plumb = from.x;
      root.current!.style.setProperty("--string", `${from.x}px`);
      const tall = innerWidth < 820 && innerHeight > 560 || innerHeight > innerWidth;
      b.hang(from, pins.map((p) => ({ ...p, x: from.x })), book.map((l) => COLOUR[read(l).kind]), START, prints, tail.current!.getBoundingClientRect().top + scrollY + innerHeight * (tall ? END.tall : END.wide), document.documentElement.scrollHeight - 6);
      if (calm()) (stage.current?.redraw(), b.draw());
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
      b.next = next.current;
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

  // the giant reads along, narrows its eyes when somebody takes up a pen, and starts when the string gives
  useEffect(() => {
    const s = stage.current;
    if (!s) return;
    s.big.mood.lid = forging !== null ? 0.28 : broken >= 0 ? -0.2 : 0;
    if (broken >= 0 && !calm()) {
      s.big.squash.speed -= 2.4;
      s.big.jump(0.1);
      s.small.jump(0.4);
    }
    s.always = () => {
      const { x, top } = s.small.body;
      next.current = chapter === "tail" ? { x, y: top + scrollY, label: String(book.length + 1) } : null;
      if (chapter === "tail") return s.lookAt(x, innerHeight * 0.3, 0.2);
      const at = document.getElementById(`entry-${forging !== null ? forging + 1 : Math.max(1, marks.length)}`)?.getBoundingClientRect();
      const y = at && (busy || forging !== null) ? at.top + 60 : innerHeight * 0.55;
      s.lookAt(plumb * (forging !== null ? 0.5 : 0.8), y, 0.2);
    };
    s.redraw();
  }, [stage, chapter, forging, broken, busy, marks.length]);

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

  const [say, more] = busy
    ? ["Checking.", `Entry ${Math.min(lines.length, marks.length + 1)} of ${lines.length}. Your browser works out every fingerprint again.`]
    : !done
      ? ["Go on, change one.", "Your browser works out every fingerprint again, and shows where the string gives."]
      : broken < 0
        ? ["It holds.", `All ${lines.length} entries carry the fingerprint of the one before.`]
        : [`Entry ${broken + 1} was changed.`, "It no longer fits its fingerprint. Nothing after it can be trusted."];
  const act = forged >= 0 && !busy ? <button className="button" onClick={restore}>Put the real words back</button> : <button className="button" onClick={() => void check()} disabled={busy}>Check every bead</button>;

  return (
    <div ref={root} className={css.book} onPointerDown={grab}>
      <World {...world} />
      <canvas ref={canvas} className={css.beads} aria-hidden="true" />
      <section data-chapter="string" className={css.intro}>
        <h1><span data-words>Change a word.</span> <span data-words>The string snaps<i ref={dot} data-drawn>.</i></span></h1>
        <div className={css.words} data-words>
          <p className={css.lead}>
            Every small model’s exam is written here before it runs, with the score it has to reach. The result comes after, good or bad. The beads under an entry are its fingerprint, and the next entry holds on to them. So nobody can change one old page and leave the rest as it was.
          </p>
          <p className={css.note}>{!ANNOUNCED && "No exam has been announced yet. "}The tests of our own tools are <a href={BARS}>registered as files</a>.</p>
          <div className={css.act}>
            {act}
            {(busy || done) && chapter === "string" && <p role="status">{busy ? more : `${say} ${more}`}</p>}
          </div>
        </div>
      </section>

      <section data-chapter="beads" className={css.entries} aria-label="The entries">
        <ol ref={list}>
          {lines.map((line, i) => {
            const e = read(line);
            const print = prints[i] ?? "";
            return (
              <li key={e.seq} id={`entry-${e.seq}`} data-mark={marks[i]} data-forged={i === forged || undefined}>
                <i data-pin aria-hidden="true" className={css.pin} />
                <i aria-hidden="true" className={css.thread} />
                <article className="sheet">
                  <i aria-hidden="true" className={css.eye} />
                  <p className={css.kind}><b>{STAMPS[e.kind]}</b> <time dateTime={e.at}>{day(e.at.slice(0, 10))}, {e.at.slice(11, 16)} UTC</time></p>
                  {forging === i ? (
                    <form
                      onSubmit={(ev) => {
                        ev.preventDefault();
                        void write(i);
                      }}
                    >
                      <label htmlFor="forge">Paste your own words over entry {e.seq}</label>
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
                        <button className="button">Paste it in</button>
                        <button type="button" className="button quiet" onClick={() => setForging(null)}>Leave it</button>
                      </p>
                    </form>
                  ) : (
                    <h2 data-verbatim><span>{keep(headline(e))}</span></h2>
                  )}
                  <dl>
                    {rest(e).map(([name, text]) => (
                      <div key={name}><dt>{name}</dt><dd><Said text={text} /></dd></div>
                    ))}
                  </dl>
                  {forging !== i && (
                    <div className={css.foot}>
                      {i === forged ? <button className="button" onClick={restore} disabled={busy}>Put the real words back</button> : <button className="button quiet" disabled={busy} onClick={() => setForging(i)}>Change this one</button>}
                      <p title={line.hash}>Fingerprint <code>{print.slice(0, 4)} {print.slice(4, 8)} {print.slice(8, 12)}</code></p>
                    </div>
                  )}
                </article>
              </li>
            );
          })}
        </ol>
        <div data-held className={css.held} inert={chapter !== "beads"}>
          <div className={css.panel} data-words data-plate data-on={busy || done || undefined}>
            <h2>{say}</h2>
            <p role={chapter === "beads" ? "status" : undefined}>{more}</p>
            <p>{act}</p>
          </div>
        </div>
      </section>

      <section ref={tail} data-chapter="tail" className={css.tail}>
        <div className={css.words} data-words data-arrives>
          <h2><span>The next one</span> <span>goes here.</span></h2>
          <p className={css.lead}>
            The last beads hang loose: no entry holds them yet. Somebody could still leave out the newest pages, or write the string anew from one entry on. Only <a href={HISTORY}>the public history on GitHub</a> shows that.
          </p>
          <p className={css.note}>What you change here stays in your browser.</p>
        </div>
      </section>
    </div>
  );
}
