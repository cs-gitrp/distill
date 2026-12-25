"use client";
import Link from "next/link";
import { useEffect, useRef, useState, type CSSProperties } from "react";
import data from "@/data/runs.json";
import still from "@/data/still.json";
import { clock, given, length, said, spent, stage, type Run, type Step } from "@/lib/replay";
import { count, day } from "@/lib/still";
import { Money } from "./Currency";
import css from "./replay.module.css";

const RUNS = data.runs as Run[];
const WATCH = 16; // seconds it takes to watch a run, whatever it took

export function Replay() {
  const [pick, setPick] = useState(0);
  const [now, setNow] = useState(0);
  const [playing, setPlaying] = useState(false);
  const run = RUNS[pick]!;
  const end = length(run);
  const speed = Math.max(1, Math.round(end / WATCH));
  const at = useRef(0);

  useEffect(() => {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) go(end);
    else setPlaying(true);
    // only when the page opens
  }, []);

  useEffect(() => {
    if (!playing) return;
    let frame = 0;
    let before = performance.now();
    let told = 0;
    const tick = (t: number) => {
      at.current = Math.min(end, at.current + (Math.min(100, t - before) / 1000) * speed);
      before = t;
      if (t - told > 60 || at.current >= end) {
        told = t;
        setNow(at.current);
      }
      if (at.current >= end) setPlaying(false);
      else frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing, end, speed]);

  const go = (t: number) => {
    at.current = Math.max(0, Math.min(end, t));
    setNow(at.current);
  };
  const choose = (i: number) => {
    setPick(i);
    go(0);
    setPlaying(!matchMedia("(prefers-reduced-motion: reduce)").matches);
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
      at.current = length(RUNS[i]!);
      setNow(at.current);
    }
  };
  const ends = run.steps.map((s) => s.at + s.took).sort((a, b) => a - b);
  const next = () => (setPlaying(false), go(ends.find((t) => t > now + 0.01) ?? end));
  const back = () => (setPlaying(false), go(ends.findLast((t) => t < now - 0.01) ?? 0));
  const over = now >= end;

  return (
    <div className={`wrap ${css.room}`}>
      <header className={css.intro}>
        <h1>
          One question, <em>slowly</em>
        </h1>
        <p className="lead">
          You ask once. The agent asks a model several times. Here is each of those calls, at the moment it was made, with <strong>what it was given, what it said and what it cost</strong>.
        </p>
      </header>

      <div className={css.desk}>
        <fieldset className={css.slips}>
          <legend>Pick a question</legend>
          <div data-may-overflow>
            {RUNS.map((r, i) => (
              <label key={r.id}>
                <input type="radio" name="run" checked={pick === i} onChange={() => choose(i)} />
                <span>
                  {r.question}
                  <small>
                    {r.steps.length} calls, {clock(length(r))}
                  </small>
                </span>
              </label>
            ))}
          </div>
          <p className="small">
            Not hand-picked: the first {RUNS.length} questions of the recording that needed {data.least} calls or more. <b>{data.label}</b>, {day(still.recorded)}.
          </p>
        </fieldset>

        <article
          className={css.run}
          aria-label={`Replay of “${run.question}”`}
          onKeyDown={(e) => {
            if ((e.target as HTMLElement).tagName === "INPUT") return;
            if (e.key === "j") next();
            if (e.key === "k") back();
          }}
        >
          <h2>{run.question}</h2>
          <ol className={css.steps} key={run.id}>
            {run.steps.map((s, i) => (
              <Line key={i} step={s} now={now} />
            ))}
          </ol>

          <div className={css.deck}>
            <div className={css.track}>
              <div className={css.marks} aria-hidden="true">
                {run.steps.map((s, i) => (
                  <i key={i} data-is={stage(s, now).is} style={{ left: `${(s.at / end) * 100}%`, width: `${(s.took / end) * 100}%` }} />
                ))}
              </div>
              <label style={{ "--p": now / end } as CSSProperties}>
                <span className="sr">Place in the run</span>
                <input
                  type="range"
                  min={0}
                  max={end}
                  step={end / 200}
                  value={now}
                  aria-valuetext={`${clock(now)} of ${clock(end)}`}
                  onChange={(e) => {
                    setPlaying(false);
                    go(Number(e.target.value));
                  }}
                />
              </label>
            </div>
            <div className={css.buttons}>
              <button onClick={back} aria-label="Back one call" title="Back one call (k)">
                <svg viewBox="0 0 20 20" fill="currentColor" aria-hidden="true"><path d="M15 3v14L6.500 10zM4 3h2.200v14H4z" /></svg>
              </button>
              <button
                className={css.play}
                aria-label={playing ? "Pause" : over ? "Play again" : "Play"}
                onClick={() => {
                  if (over) go(0);
                  setPlaying(!playing);
                }}
              >
                <svg viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
                  {playing ? <path d="M5 3h3.500v14H5zM11.500 3H15v14h-3.500z" /> : <path d="M5 2.500 17 10 5 17.500Z" />}
                </svg>
              </button>
              <button onClick={next} aria-label="On one call" title="On one call (j)">
                <svg viewBox="0 0 20 20" fill="currentColor" aria-hidden="true"><path d="M5 3v14l8.500-7zM13.800 3H16v14h-2.200z" /></svg>
              </button>
            </div>
            <p className={css.meter}>
              <b className="mono">{clock(now)}</b>
              <b>
                <Money usd={spent(run, now)} />
              </b>
              <span className="small">{speed > 1 ? `played ${speed} times faster than it was` : "as fast as it was"}</span>
            </p>
          </div>
        </article>
      </div>

      <p className={css.other}>
        <span aria-hidden="true" />
        The small model gets a lane of its own here, next to this one, as soon as it has answered the same questions. <Link href="/proof/">See where its proof stands</Link>
      </p>
    </div>
  );
}

function Line({ step: s, now }: { step: Step; now: number }) {
  const { is, share } = stage(s, now);
  return (
    <li data-is={is}>
      <div className={css.valve} aria-hidden="true">
        <i />
      </div>
      <div className={css.what}>
        <h3>{s.name}</h3>
        <p className="small">Given {given(s)}</p>
        {is !== "waiting" && (
          <div className={css.said}>
            {is === "working" ? <p className={css.dots}>The model is working<i /><i /><i /></p> : <Words step={s} share={is === "done" ? 1 : share} />}
          </div>
        )}
      </div>
      <div className={css.cost}>
        {is === "done" ? (
          <>
            <b>
              <Money usd={s.usd} />
            </b>
            <span className="small">
              <span className="mono">{count(s.in)}</span> in, <span className="mono">{count(s.out)}</span> out
            </span>
            <span className="small">{clock(s.took)}</span>
          </>
        ) : null}
      </div>
    </li>
  );
}

function Words({ step, share }: { step: Step; share: number }) {
  const it = said(step);
  if (it.kind === "nothing") return <p className={css.nothing}>Nothing came back.</p>;
  if (it.kind === "searches")
    return (
      <ul className={css.searches}>
        {it.list.map((q, i) => (
          <li key={i}>
            <svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="8.500" cy="8.500" r="5.500" /><path d="m12.800 12.800 4.200 4.200" /></svg>
            {q}
          </li>
        ))}
      </ul>
    );
  if (it.kind === "checks")
    return (
      <ul className={css.checks}>
        {it.list.map((c, i) => (
          <li key={i} data-is={c.supported}>
            <b>{c.supported === "yes" ? "Backed" : c.supported === "partial" ? "Partly" : c.supported === "no" ? "Not backed" : c.supported}</b>
            <span>{c.evidence || "no quote given"}</span>
          </li>
        ))}
      </ul>
    );
  const text = share < 1 ? it.text.slice(0, Math.ceil(it.text.length * share)) : it.text;
  return (
    <p className={css.text}>
      {text}
      {share === 1 && step.cut_short ? " … (the rest is left out here)" : ""}
    </p>
  );
}
