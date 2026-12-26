"use client";
import Link from "next/link";
import { useEffect, useRef, useState, type CSSProperties } from "react";
import { flushSync } from "react-dom";
import data from "@/data/runs.json";
import { clock, counted, given, length, lines, number, said, spent, stage as look, type Recording, type Run, type Step } from "@/lib/replay";
import { count, day, tongue } from "@/lib/format";
import { Money, useMoney } from "../Currency";
import { reach, upright, type Room } from "@/lib/room";
import { keep } from "../Keep";
import { big, faces, SCALE, small, type Play } from "../stage";
import { calm, useStage, World } from "../useStage";
import { Rain } from "./rain";
import css from "./replay.module.css";

const REC = data as Recording;
const RUNS = REC.runs;
/** How many places the bead can stand in: whole numbers, so that the last one is exactly the end. */
const PLACES = 200;
const WATCH = 15; // seconds it takes to watch a run, whatever it took

type Chapter = "meals" | "receipt";
/** How high the table is, as in replay.module.css. */
const table = (m: Room) => (m.tall ? (m.H < 740 ? 62 : 122) : m.low ? 64 : Math.max(84, m.H * 0.115));
const play: Play<Chapter> = {
  ground: { light: { meals: "#ffc6d6", receipt: "#b9e4c9" }, dark: { meals: "#3a1424", receipt: "#0a2a20" } },
  pose(chapter, m, act) {
    const { W, H, tall } = m;
    const sleepy = { lid: 0.62 };
    if (chapter === "meals") {
      // it sits at the table, and what falls has to fall some way. The small one isn't asked
      const looks = { lid: 0.12, up: 0.66, tilt: -0.05 };
      if (tall) {
        const top = m.under() + H * 0.035;
        const r = Math.max(W * 0.42, Math.min(W * 0.62, (H - table(m) - top) * 1.1));
        return { big: big(W * 0.56, top + r, r, looks), small: small(W * 1.4, H, r / SCALE) };
      }
      const r = Math.min(H * 0.62, W * 0.35);
      const him = m.beside(big(W * 0.8, H * (m.low ? 0.2 : 0.21) + r, r, { ...looks, turn: -0.12 }), 1, W * 0.02);
      return { big: him, small: small(W * 1.4, H, r / SCALE) };
    }
    // the bill hangs left; the two wait for the next one, under the words
    if (tall) {
      // under the paper there is no room for them: they come up when the bill has gone by
      const r = Math.min(W * 0.56, H * 0.3);
      const down = (1 - act) * H * 0.6;
      return { big: big(W * 0.82, H * 0.66 + r + down, r, sleepy), small: small(W * 0.26, H * 0.965 - (r / SCALE) * 0.96 + down, r / SCALE) };
    }
    const right = Math.min(...m.words.map((w) => w.right), W * 0.6);
    const under = m.under(right + 10);
    const you = Math.min((W - right) * 0.17, (H * 0.965 - under) / 2.5);
    return faces(m, { big: big(W * 0.92, Math.max(H * 0.5, under + H * 0.05) + you * SCALE, you * SCALE, { ...sleepy, turn: -0.25 }), small: small(right + W * 0.04 + you * 1.2, H * 0.965 - you * 0.96, you, { turn: -0.12 }) }, 1);
  },
};

export function Replay() {
  const { root, stage, chapter, world } = useStage<Chapter>(play, "meals");
  const [pick, setPick] = useState(0);
  const [now, setNow] = useState(0);
  const [playing, setPlaying] = useState(false);
  const run = RUNS[pick]!;
  const end = length(run);
  const speed = Math.max(1, Math.round(end / WATCH));
  const at = useRef(0);
  const air = useRef<HTMLCanvasElement>(null);
  const bill = useRef<HTMLParagraphElement>(null);
  const words = useRef<HTMLDivElement>(null);
  const deck = useRef<HTMLDivElement>(null);
  const rain = useRef<Rain | null>(null);

  useEffect(() => {
    rain.current = new Rain(air.current!, run.steps.flatMap((s) => [run.question, given(s)]).join(" "));
    if (calm()) go(end);
    else setTimeout(() => setPlaying(true), 900);
    // only when the page opens
  }, []);

  // the clock of the run, and what each call lets fall
  useEffect(() => {
    if (!playing) return;
    let frame = 0;
    let before = performance.now();
    let told = 0;
    const tick = (t: number) => {
      const was = at.current;
      at.current = Math.min(end, was + (Math.min(100, t - before) / 1000) * speed);
      before = t;
      for (const s of run.steps) {
        const done = s.at + s.took;
        if ((was < s.at || (was === 0 && s.at === 0)) && at.current >= s.at) rain.current?.feed(s.in, Math.min(2.6, (s.took * 0.65) / speed));
        if (was < done && at.current >= done && s.said) rain.current?.spit(s.out, 0.7);
      }
      if (t - told > 60 || at.current >= end) {
        told = t;
        setNow(at.current);
      }
      if (at.current >= end) setPlaying(false);
      else frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing, end, speed, run]);

  const current = run.steps.findLast((s) => now >= s.at) ?? run.steps[0]!;
  const { is, share } = look(current, now);
  useEffect(() => {
    const s = stage.current;
    if (!s) return;
    s.big.mood.lid = chapter === "meals" && is === "working" ? 0.3 : 0;
    s.always = (dt) => {
      const b = s.big.body;
      const [, eye, white] = b.eye(1);
      // halfway between its eyes and the player on the floor
      if (bill.current) {
        const { offsetWidth: w, offsetHeight: h } = bill.current;
        const [from, to] = [eye + white, innerHeight - deck.current!.offsetHeight];
        const y = (from + to) / 2;
        const size = Math.min(1, (reach(b, y, y) * 1.84) / w, ((to - from) * 0.8) / h); // as large as its belly allows
        bill.current.style.transform = `translate(${Math.min(b.x, innerWidth * 0.974 - (w / 2) * size)}px, ${y}px) translate(-50%, -50%) scale(${size})`;
      }
      if (dt && chapter === "meals" && is === "working") s.big.squash.speed += Math.sin(performance.now() / 85) * dt * 2.6; // it chews
      if (!rain.current || !dt) return;
      const box = words.current!.getBoundingClientRect();
      const over = box.bottom < b.top; // on a phone its words stand over its head
      if (chapter !== "meals" || (!over && upright(innerWidth, innerHeight))) rain.current.clear(); // or it is already on its way up behind them
      const landed = rain.current.step(dt, b, over ? { x: b.x, y: box.bottom + 10 } : { x: box.right + 30, y: box.bottom - box.height * 0.3 }, over ? box.bottom + 8 : undefined);
      if (landed) {
        s.big.squash.speed += Math.min(0.5, landed * 0.009);
        if (Math.random() < landed * 0.03) b.poke(b.x + (Math.random() - 0.5) * b.r * 0.8, b.top + b.r * 0.12, 0.35);
      }
    };
    s.redraw();
  }, [stage, is, chapter]);

  const mine = useRef<HTMLElement>(null);
  useEffect(() => {
    const s = stage.current;
    if (!s || chapter !== "receipt") return;
    const see = new IntersectionObserver(([e]) => {
      s.act = e!.boundingClientRect.bottom < innerHeight * 0.625 ? 1 : 0; // only when the last of its words is out of their way
      s.redraw();
    }, { rootMargin: "0px 0px -38% 0px", threshold: [0, 0.5, 1] });
    see.observe(mine.current!);
    return () => (see.disconnect(), void (s.act = 0));
  }, [chapter, stage]);

  const go = (t: number) => {
    rain.current?.clear();
    at.current = Math.max(0, Math.min(end, t));
    setNow(at.current);
  };
  const choose = (i: number) => {
    // at once, and the clock last: the run before must not tick once more and feed the giant its own tokens
    const from = calm() ? length(RUNS[i]!) : 0;
    flushSync(() => (setPick(i), setNow(from), setPlaying(!calm())));
    rain.current?.clear();
    at.current = from;
    stage.current?.drop(RUNS[i]!.question, stage.current.big, "");
  };
  const ends = run.steps.map((s) => s.at + s.took).sort((a, b) => a - b);
  const next = () => (setPlaying(false), go(ends.find((t) => t > now + 0.01) ?? end));
  const back = () => (setPlaying(false), go(ends.findLast((t) => t < now - 0.01) ?? 0));
  const over = now >= end;
  const eaten = run.steps.reduce((sum, s) => sum + s.in, 0);
  const paid = spent(run, now) / spent(run, end);

  return (
    <div
      ref={root}
      onKeyDown={(e) => {
        if ((e.target as HTMLElement).tagName === "INPUT") return;
        if (e.key === "j") next();
        if (e.key === "k") back();
      }}
    >
      <World {...world} />
      <canvas ref={air} className={css.rain} aria-hidden="true" />

      <section data-chapter="meals" className={css.meals} aria-label={`Replay of “${run.question}”`}>
        <div data-held>
          <p ref={bill} className={css.bill} data-on-body style={{ fontStretch: `${55 + 50 * paid}%` }}>
            <Money usd={spent(run, now)} />
          </p>
          <div className={css.side}>
          <div className={css.ask} data-words>
            <h1>
              <span>One question.</span> <span>{number(run.steps.length)} meals.</span>
            </h1>
            <p className={css.lead}>
              You ask once. The agent feeds the giant {number(run.steps.length).toLowerCase()} times, and pays each time. One scrap falls for every token it reads: {count(eaten)} of them.
              {!REC.giant && <small>{keep(`A rehearsal: ${REC.model}, a far smaller model, plays the giant.`)}</small>}
            </p>
            <p className={css.asked} lang={tongue(run.question)} aria-live="polite">{run.question}</p>
          </div>
          <div ref={words} className={css.now} aria-live="off" data-words>
            <h2>{current.name}</h2>
            <p className={css.given}>Meal {run.steps.indexOf(current) + 1} of {run.steps.length}, given {given(current, false)}</p>
            <div className={css.said} data-is={is}>{is === "working" ? <p className={css.chews}>Chewing<i /><i /><i /></p> : is === "waiting" ? null : <Words brief step={current} share={is === "done" ? 1 : share} />}</div>
          </div>
          </div>
          <div ref={deck} className={css.deck} data-plate>
          <button
            className={css.play}
            aria-label={playing ? "Pause" : over ? "Play again" : "Play"}
            onClick={() => {
              if (over) go(0);
              setPlaying(!playing);
            }}
          >
            <svg viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">{playing ? <path d="M5 3h3.500v14H5zM11.500 3H15v14h-3.500z" /> : <path d="M5 2.500 17 10 5 17.500Z" />}</svg>
          </button>
          <button className={css.skip} onClick={back} aria-label="Back one call" title="Back one call (k)"><svg viewBox="0 0 20 20" fill="currentColor" aria-hidden="true"><path d="M15 3v14L6.500 10zM4 3h2.200v14H4z" /></svg></button>
          <button className={css.skip} onClick={next} aria-label="On one call" title="On one call (j)"><svg viewBox="0 0 20 20" fill="currentColor" aria-hidden="true"><path d="M5 3v14l8.500-7zM13.800 3H16v14h-2.200z" /></svg></button>
          <div className={css.track} style={{ "--p": now / end } as CSSProperties}>
            {run.steps.map((s, i) => (
              <i key={i} aria-hidden="true" data-is={look(s, now).is} style={{ left: `${(s.at / end) * 100}%`, width: `${(s.took / end) * 100}%` }} />
            ))}
            <input
              type="range" min={0} max={PLACES} value={Math.round((now / end) * PLACES)} aria-label="Place in the run" aria-valuetext={`${clock(now)} of ${clock(end)}`}
              onChange={(e) => {
                setPlaying(false);
                go((Number(e.target.value) / PLACES) * end);
              }}
            />
            <b aria-hidden="true" />
          </div>
          <p>
            {clock(now)}
            <small>{speed > 1 ? `${speed} times as fast` : "as it was"}</small>
          </p>
          <button className={`button quiet ${css.other}`} onClick={() => choose((pick + 1) % RUNS.length)}>Ask another</button>
          </div>
        </div>
      </section>

      <section data-chapter="receipt" className={css.after}>
        <div data-words><Receipt key={run.id} run={run} print={chapter === "receipt"} /></div>
        <aside ref={mine} data-words data-arrives>
          <h2>Mine comes next.</h2>
          <p>The small one gets a bill of its own here, next to this one, as soon as it has answered the same questions.</p>
          <p>
            <Link className="button" href="/proof/">See where its exam stands</Link>
          </p>
        </aside>
      </section>
    </div>
  );
}

/** Everything the run did, word for word, as a till would print it. */
function Receipt({ run, print }: { run: Run; print: boolean }) {
  const [out, set] = useState(false);
  const money = useMoney();
  useEffect(() => {
    if (print) set(true);
  }, [print]);
  const total = spent(run, length(run));
  return (
    <article className={css.strip} data-out={out || undefined} aria-label="The bill for this question">
      <div className="sheet">
        <header>
          <h2>The bill</h2>
          <p lang={tongue(run.question)}>{run.question}</p>
        </header>
        <ol>
          {run.steps.map((s, i) => (
            <li key={i}>
              <h3>{s.name}</h3>
              <b><Money usd={s.usd} /></b>
              <p className={css.line}>{count(s.in)} tokens in, {count(s.out)} out, {clock(s.took)}</p>
              <p className={css.line}>Given {given(s)}</p>
              <div className={css.quote}><Words step={s} share={1} /></div>
            </li>
          ))}
        </ol>
        <dl>
          <dt>This question</dt>
          <dd><Money usd={total} /></dd>
          <dt>A thousand like it</dt>
          <dd><Money usd={total * 1000} /></dd>
        </dl>
        <footer>
          {keep(`Not hand-picked: the first ${RUNS.length} questions of the recording that needed ${REC.least} calls or more and were answered. ${REC.model} answered them on a free Kaggle machine, ${day(REC.recorded)}. Priced at what ${REC.price.provider} asks for ${REC.price.model}, seen ${day(REC.price.seen)}`)}
          {money.currency === "INR" ? `, at ₹${REC.inr.rate} a dollar` : ""}.
        </footer>
      </div>
    </article>
  );
}

/** What the giant said, as far as it has got. In brief, a list of checked claims is only counted: its words are on the bill. */
function Words({ step, share, brief }: { step: Step; share: number; brief?: boolean }) {
  const it = said(step);
  if (it.kind === "nothing") return <p className={css.nothing}>Nothing came back. It still cost money.</p>;
  if (it.kind === "searches") return <ul className={css.searches}>{it.list.map((q, i) => <li key={i} lang={tongue(q)}>{q}</li>)}</ul>;
  if (it.kind === "checks" && brief) return <p>{counted(it.list.slice(0, Math.ceil(it.list.length * share)))}</p>;
  if (it.kind === "checks")
    return (
      <ul className={css.checks}>
        {it.list.map((c, i) => (
          <li key={i} data-is={c.supported}>
            <b>{c.supported === "yes" ? "Backed" : c.supported === "partial" ? "Partly backed" : c.supported === "no" ? "Not backed" : c.supported}</b> {c.evidence || "It gave no quote."}
          </li>
        ))}
      </ul>
    );
  const text = share < 1 ? it.text.slice(0, Math.ceil(it.text.length * share)) : it.text;
  const all = lines(text).map((l, i) => {
    const words = l.parts.map((p, j) => (p.bold ? <b key={j}>{p.text}</b> : p.text));
    return brief ? <span key={i}>{words} </span> : <p key={i} data-item={l.item || undefined}>{words}</p>;
  });
  return <div lang={tongue(it.text)}>{all}{share === 1 && step.cut_short && !brief && <p>… (the rest is left out here)</p>}</div>;
}
