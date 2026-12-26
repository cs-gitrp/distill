"use client";
import Link from "next/link";
import { useEffect, useRef, useState, type CSSProperties } from "react";
import data from "@/data/runs.json";
import { clock, given, length, number, said, spent, stage as look, type Recording, type Run, type Step } from "@/lib/replay";
import { count, day } from "@/lib/format";
import { Money, useMoney } from "../Currency";
import { big, low, right, SCALE, small, upright, type Play } from "../stage";
import { calm, useStage, World } from "../useStage";
import { Rain } from "./rain";
import css from "./replay.module.css";

const REC = data as Recording;
const RUNS = REC.runs;
const WATCH = 15; // seconds it takes to watch a run, whatever it took

type Chapter = "meals" | "receipt";
const play: Play<Chapter> = {
  ground: { light: { meals: "#ffc6d6", receipt: "#b9e4c9" }, dark: { meals: "#3a1424", receipt: "#0a2a20" } },
  pose(chapter, W, H) {
    const tall = upright(W, H);
    const side = low(W, H) ? right(W, H) : null;
    if (chapter === "meals") {
      if (side) return { big: big(side.x, H * 0.17 + side.r, side.r, { lid: 0.12, up: 0.66, tilt: -0.05 }), small: small(W * 1.4, H, side.you) };
      const r = tall ? Math.max(W * 0.72, H * 0.42) : Math.max(W * 0.3, H * 0.6);
      return {
        big: big(W * (tall ? 0.5 : 0.735), (tall ? Math.max(H * 0.61, Math.min(H * 0.7, 425)) : H * 0.3) + r, r, { lid: 0.12, up: tall ? 0.72 : 0.66, tilt: -0.05 }),
        small: small(W * 1.4, H, r / SCALE),
      };
    }
    const r = tall ? W * 0.56 : side ? side.r * 0.75 : Math.max(W * 0.3, H * 0.5);
    return {
      big: big(W * (tall ? 0.86 : 0.98), H * (tall ? 0.78 : side ? 0.74 : 0.6) + r, r, { lid: 0.62 }),
      small: small(W * (tall ? 0.26 : side ? 0.7 : 0.6), H - (r / SCALE) * 0.86, r / SCALE),
    };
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
    rain.current = new Rain(air.current!);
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
    s.big.mood.lid = chapter === "meals" && is === "working" ? 0.62 : 0;
    s.always = (dt) => {
      const b = s.big.body;
      const [, eye, white] = b.eye(1);
      // halfway between its eyes and the player on the floor
      if (bill.current) bill.current.style.transform = `translate(${b.x}px, ${(eye + white + innerHeight - deck.current!.offsetHeight - 14) / 2}px) translate(-50%, -50%)`;
      if (dt && chapter === "meals" && is === "working") s.big.squash.speed += Math.sin(performance.now() / 85) * dt * 2.6; // it chews
      if (!rain.current || !dt) return;
      const box = words.current!.getBoundingClientRect();
      const landed = rain.current.step(dt, b, { x: box.left + Math.min(box.width / 2, 200), y: box.top + 40 });
      if (landed) {
        s.big.squash.speed += Math.min(0.5, landed * 0.009);
        if (Math.random() < landed * 0.03) b.poke(b.x + (Math.random() - 0.5) * b.r * 0.8, b.top + b.r * 0.12, 0.35);
      }
    };
    s.redraw();
  }, [stage, is, chapter]);

  const go = (t: number) => {
    rain.current?.clear();
    at.current = Math.max(0, Math.min(end, t));
    setNow(at.current);
  };
  const choose = (i: number) => {
    setPick(i);
    rain.current?.clear();
    at.current = calm() ? length(RUNS[i]!) : 0;
    setNow(at.current);
    setPlaying(!calm());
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
      <p ref={bill} className={css.bill} data-on={chapter === "meals" || undefined} style={{ fontStretch: `${55 + 60 * paid}%` }}>
        <Money usd={spent(run, now)} />
      </p>

      <section data-chapter="meals" className={css.meals} aria-label={`Replay of “${run.question}”`}>
        <h1>
          <span>One question.</span> <span>{number(run.steps.length)} meals.</span>
        </h1>
        <p className={css.lead}>
          You ask once. The agent feeds the giant {number(run.steps.length).toLowerCase()} times, and pays each time. Every scrap that falls is one real token: {count(eaten)} of them.{REC.giant ? "" : ` This is a rehearsal: ${REC.model}, a far smaller model, plays the giant.`}
        </p>
        <fieldset className={css.ask}>
          <legend>{run.question}</legend>
          {RUNS.map((r, i) => (
            <label key={r.id} title={r.question}>
              <input type="radio" name="run" checked={pick === i} onChange={() => choose(i)} aria-label={`${r.question} ${r.steps.length} calls, ${clock(length(r))}`} />
              <span aria-hidden="true">{i + 1}</span>
            </label>
          ))}
        </fieldset>
        <div ref={words} className={css.now} aria-live="off">
          <h2>{current.name}</h2>
          <p className={css.given}>Given {given(current)}</p>
          <div className={css.said}>{is === "working" ? <p className={css.chews}>Chewing<i /><i /><i /></p> : is === "waiting" ? null : <Words step={current} share={is === "done" ? 1 : share} />}</div>
        </div>
        <div ref={deck} className={css.deck}>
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
          <button onClick={back} aria-label="Back one call" title="Back one call (k)"><svg viewBox="0 0 20 20" fill="currentColor" aria-hidden="true"><path d="M15 3v14L6.500 10zM4 3h2.200v14H4z" /></svg></button>
          <button onClick={next} aria-label="On one call" title="On one call (j)"><svg viewBox="0 0 20 20" fill="currentColor" aria-hidden="true"><path d="M5 3v14l8.500-7zM13.800 3H16v14h-2.200z" /></svg></button>
          <div className={css.track} style={{ "--p": now / end } as CSSProperties}>
            {run.steps.map((s, i) => (
              <i key={i} aria-hidden="true" data-is={look(s, now).is} style={{ left: `${(s.at / end) * 100}%`, width: `${(s.took / end) * 100}%` }} />
            ))}
            <input
              type="range" min={0} max={end} step={end / 200} value={now} aria-label="Place in the run" aria-valuetext={`${clock(now)} of ${clock(end)}`}
              onChange={(e) => {
                setPlaying(false);
                go(Number(e.target.value));
              }}
            />
            <b aria-hidden="true" />
          </div>
          <p>
            {clock(now)}
            <small>{speed > 1 ? `${speed} times faster than it was` : "as fast as it was"}</small>
          </p>
        </div>
      </section>

      <section data-chapter="receipt" className={css.after}>
        <Receipt key={run.id} run={run} print={chapter === "receipt"} />
        <aside>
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
      <div>
        <header>
          <h2>The bill</h2>
          <p>{run.question}</p>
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
          Not hand-picked: the first {RUNS.length} questions of the recording that needed {REC.least} calls or more and were answered. {REC.label}, {day(REC.recorded)}: {REC.model} answered on a free Kaggle machine. Priced as {REC.price.model} on {REC.price.provider}, seen {day(REC.price.seen)}
          {money.currency === "INR" ? `, at ₹${REC.inr.rate} a dollar` : ""}.
        </footer>
      </div>
    </article>
  );
}

function Words({ step, share }: { step: Step; share: number }) {
  const it = said(step);
  if (it.kind === "nothing") return <p className={css.nothing}>Nothing came back. It still cost money.</p>;
  if (it.kind === "searches") return <ul className={css.searches}>{it.list.map((q, i) => <li key={i}>{q}</li>)}</ul>;
  if (it.kind === "checks")
    return (
      <ul className={css.checks}>
        {it.list.map((c, i) => (
          <li key={i} data-is={c.supported}>
            <b>{c.supported === "yes" ? "Backed" : c.supported === "partial" ? "Partly backed" : c.supported === "no" ? "Not backed" : c.supported}</b> {c.evidence || "no quote given"}
          </li>
        ))}
      </ul>
    );
  const text = share < 1 ? it.text.slice(0, Math.ceil(it.text.length * share)) : it.text;
  return <p>{text}{share === 1 && step.cut_short ? " … (the rest is left out here)" : ""}</p>;
}
