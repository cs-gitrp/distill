"use client";
import Link from "next/link";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import ledger from "@/data/ledger.json";
import raw from "@/data/still.json";
import { advance, count, day, empty, sum, type Level } from "@/lib/still";
import { read } from "@/lib/ledger";
import { statusOf } from "@/lib/status";
import type { Still } from "@/lib/types";
import { Money } from "./Currency";
import { Gauge } from "./Gauge";
import { Glass } from "./Glass";
import css from "./still.module.css";

const still = raw as unknown as Still;
const LENGTH = still.minutes * 60 + 1; // of the recording, in seconds
const PLAY = Math.min(80, Math.max(24, still.calls / 8)); // seconds it takes to watch
const FLOW = 2.3; // seconds a drop is on its way
const MOST_DROPS = 170;

type Pipe = { d: string; width: number; valve: [number, number] };
type Plan = { w: number; h: number; tall: boolean; inlet: string; column: number; pipes: Pipe[]; routes: [number, number][][] };
type Drop = { call: number; cut: number; born: number; size: number };

const useSafeLayout = typeof window === "undefined" ? useEffect : useLayoutEffect;

/** Where the pipes run, worked out from where the tags ended up on the page. */
function layOut(house: HTMLElement, tags: HTMLElement[]): Plan {
  const box = house.getBoundingClientRect();
  const tall = box.width < 860;
  const column = tall ? 24 : Math.round(box.width * 0.33);
  const total = Math.max(1, sum(still.cuts.map((c) => c.calls)));
  const pipes = tags.map((tag, i): Pipe => {
    const t = tag.getBoundingClientRect();
    const width = Math.max(5, Math.min(tall ? 18 : 46, ((still.cuts[i]?.calls ?? 0) / total) * (tall ? 34 : 78)));
    const y = t.top - box.top + (tall ? 20 : 24);
    const spout = t.left - box.left + 24;
    if (tall) {
      return { d: `M${column} ${y + 16} C${column + 14} ${y + 16} ${column + 10} ${y} ${column + 26} ${y} H${spout - 9} Q${spout} ${y} ${spout} ${y + 10}`, width, valve: [0, 0] };
    }
    const neck = column + 150;
    return {
      d: `M${column} ${y + 34} C${column + 74} ${y + 34} ${column + 64} ${y} ${neck} ${y} H${spout - 18} Q${spout} ${y} ${spout} ${y + 18}`,
      width,
      valve: [neck + (spout - neck) * 0.46, y],
    };
  });
  const middle = box.height / 2;
  const inlet = tall ? `M${column} -30 V${box.height - 70}` : `M-20 ${middle} H${column}`;
  const probe = document.createElementNS("http://www.w3.org/2000/svg", "path");
  const routes = pipes.map((p) => {
    const [, x0 = "0", y0 = "0"] = /^M([\d.-]+) ([\d.-]+)/.exec(p.d) ?? [];
    probe.setAttribute("d", `${tall ? `M${column} -30` : `M-20 ${middle} H${column}`} L${x0} ${y0} ${p.d.slice(p.d.indexOf("C"))}`);
    const length = probe.getTotalLength();
    return Array.from({ length: 97 }, (_, k): [number, number] => {
      const at = probe.getPointAtLength((k / 96) * length);
      return [at.x, at.y];
    });
  });
  return { w: box.width, h: box.height, tall, inlet, column, pipes, routes };
}

function Metal({ d, width, tone = "copper", faded = false }: { d: string; width: number; tone?: "copper" | "verdigris"; faded?: boolean }) {
  return (
    <g fill="none" strokeLinecap="butt" className={css.metal} style={{ opacity: faded ? 0.32 : 1 }}>
      <path d={d} stroke={`var(--${tone}-deep)`} strokeWidth={width + 2.5} />
      <path d={d} stroke={`var(--${tone})`} strokeWidth={width} />
      <path d={d} stroke={`var(--${tone}-lit)`} strokeWidth={Math.max(1.2, width * 0.2)} strokeOpacity="0.75" transform={`translate(${-width * 0.1} ${-width * 0.24})`} />
    </g>
  );
}

function Wheel() {
  return (
    <svg viewBox="-24 -24 48 48" aria-hidden="true">
      {[0, 60, 120].map((a) => (
        <line key={a} x1="-17" x2="17" stroke="var(--brass-deep)" strokeWidth="5.500" transform={`rotate(${a})`} />
      ))}
      {[0, 60, 120].map((a) => (
        <line key={a} x1="-17" x2="17" stroke="var(--brass)" strokeWidth="3.500" transform={`rotate(${a})`} />
      ))}
      <circle r="18" fill="none" stroke="var(--brass-deep)" strokeWidth="7" />
      <circle r="18" fill="none" stroke="var(--brass)" strokeWidth="5" />
      <path d="M-15.500 -9 A18 18 0 0 1 4 -17.500" fill="none" stroke="var(--brass-lit)" strokeWidth="2" strokeLinecap="round" />
      <circle r="5" fill="var(--brass-lit)" stroke="var(--brass-deep)" />
    </svg>
  );
}

export function StillRoom() {
  const house = useRef<HTMLDivElement>(null);
  const tags = useRef<(HTMLLIElement | null)[]>([]);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [plan, setPlan] = useState<Plan | null>(null);
  const [level, setLevel] = useState<Level>(() => empty(still.cuts.length));
  const [at, setAt] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [near, setNear] = useState<number | null>(null);
  const [stuck, setStuck] = useState<number | null>(null);
  const status = useMemo(() => still.cuts.map((c) => statusOf(c.id, ledger.map(read))), []);

  // everything the animation touches between two paints
  const live = useRef({ at: 0, sent: empty(still.cuts.length), landed: empty(still.cuts.length), drops: [] as Drop[], seen: true });

  const goTo = useCallback((seconds: number) => {
    const l = live.current;
    l.at = seconds;
    l.drops = [];
    l.sent = empty(still.cuts.length);
    advance(l.sent, still, seconds);
    l.landed = { calls: [...l.sent.calls], usd: [...l.sent.usd], next: l.sent.next };
    setAt(seconds);
    setLevel({ ...l.landed });
  }, []);

  useEffect(() => {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) goTo(LENGTH);
    else setPlaying(true);
  }, [goTo]);

  useSafeLayout(() => {
    const el = house.current;
    if (!el) return;
    const measure = () => setPlan(layOut(el, tags.current.filter((t) => t !== null)));
    measure();
    const watch = new ResizeObserver(measure);
    watch.observe(el);
    document.fonts?.ready.then(measure);
    return () => watch.disconnect();
  }, []);

  useEffect(() => {
    const el = house.current;
    if (!el) return;
    const watch = new IntersectionObserver(([e]) => (live.current.seen = Boolean(e?.isIntersecting)), { rootMargin: "80px" });
    watch.observe(el);
    return () => watch.disconnect();
  }, []);

  useEffect(() => {
    const el = canvas.current;
    const pen = el?.getContext("2d");
    if (!el || !pen || !plan) return;
    const dots = Math.min(devicePixelRatio || 1, 1.5);
    el.width = Math.round(plan.w * dots);
    el.height = Math.round(plan.h * dots);
    if (!playing) {
      pen.clearRect(0, 0, el.width, el.height);
      return;
    }
    const drop = getComputedStyle(document.documentElement).getPropertyValue("--drop");
    let frame = 0;
    let before = performance.now();
    let told = 0;
    let clock = 0;
    const l = live.current;
    l.drops = [];
    l.landed = { calls: [...l.sent.calls], usd: [...l.sent.usd], next: l.sent.next };
    const land = (call: number) => {
      const [, cut, tokensIn, tokensOut] = still.stream[call]!;
      l.landed.calls[cut]! += 1;
      l.landed.usd[cut]! += (tokensIn * still.price.in + tokensOut * still.price.out) / 1e6;
    };
    const step = (now: number) => {
      frame = requestAnimationFrame(step);
      const passed = Math.min(0.1, (now - before) / 1000);
      before = now;
      if (!l.seen || document.hidden) return;
      clock += passed;
      l.at = Math.min(LENGTH, l.at + passed * (LENGTH / PLAY));
      for (const call of advance(l.sent, still, l.at)) {
        const [, cut, tokensIn, tokensOut] = still.stream[call]!;
        if (l.drops.length >= MOST_DROPS) land(call);
        else l.drops.push({ call, cut, born: clock, size: 1.7 + Math.min(2.6, Math.sqrt(tokensIn + tokensOut) / 26) });
      }
      pen.setTransform(dots, 0, 0, dots, 0, 0);
      pen.clearRect(0, 0, plan.w, plan.h);
      pen.fillStyle = drop;
      l.drops = l.drops.filter((d) => {
        const p = (clock - d.born) / FLOW;
        if (p >= 1) {
          land(d.call);
          return false;
        }
        const route = plan.routes[d.cut];
        if (!route) return false;
        const spot = p * 96;
        const a = route[Math.floor(spot)]!;
        const b = route[Math.min(96, Math.floor(spot) + 1)]!;
        const k = spot % 1;
        // each drop keeps to its own line inside the pipe
        const lane = (((d.call * 37) % 11) / 10 - 0.5) * (plan.pipes[d.cut]?.width ?? 5) * 0.55;
        const dx = b[0] - a[0];
        const dy = b[1] - a[1];
        const long = Math.hypot(dx, dy) || 1;
        pen.globalAlpha = Math.min(1, p * 9, (1 - p) * 14);
        pen.beginPath();
        pen.ellipse(a[0] + dx * k - (dy / long) * lane, a[1] + dy * k + (dx / long) * lane, d.size * 1.7, d.size, Math.atan2(dy, dx), 0, 7);
        pen.fill();
        return true;
      });
      pen.globalAlpha = 1;
      if (now - told > 120) {
        told = now;
        setLevel({ calls: [...l.landed.calls], usd: [...l.landed.usd], next: l.landed.next });
        setAt(l.at);
      }
      if (l.at >= LENGTH && !l.drops.length) {
        setLevel({ calls: [...l.landed.calls], usd: [...l.landed.usd], next: l.landed.next });
        setAt(LENGTH);
        setPlaying(false);
      }
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [plan, playing]);

  const spent = sum(level.usd);
  const calls = sum(level.calls);
  const most = sum(still.cuts.map((c) => c.usd));
  const newest = still.stream.slice(Math.max(0, level.next - 5), level.next).map((c, i, all) => ({ c, n: level.next - all.length + i }));
  const over = at >= LENGTH;
  const saved = 0; // changes when a cut is switched, never before

  return (
    <section className={css.room} aria-labelledby="top">
      <div className={`wrap ${css.top}`}>
        <div>
          <h1 id="top">
            Make your agent <em>lighter</em>
          </h1>
          <p className="lead">
            An AI agent asks a large model for everything, even the small things. Distill finds the small things, teaches them to a small model, and{" "}
            <strong>switches nothing until it is proved</strong>.
          </p>
        </div>
        <div className={css.dials}>
          <Gauge label="would have cost" usd={spent} most={most} tone="copper" />
          <figure className={css.kept}>
            <Glass big level={spent ? saved / spent : 0} tone="verdigris" />
            <figcaption>
              <b>
                <Money usd={saved} />
              </b>
              <span>saved</span>
            </figcaption>
          </figure>
          <Gauge label="did cost" usd={spent - saved} most={most} tone="verdigris" />
        </div>
      </div>

      <div className={css.house} ref={house}>
        {plan && (
          <svg className={css.pipes} viewBox={`0 0 ${plan.w} ${plan.h}`} aria-hidden="true">
            {plan.pipes.map((p, i) => (
              <Metal key={i} d={p.d} width={p.width} tone="copper" faded={near !== null && near !== i} />
            ))}
            <Metal d={plan.inlet} width={plan.tall ? 24 : 44} />
            {!plan.tall && (
              <g>
                <defs>
                  <linearGradient id="vessel" x1="0" x2="1">
                    <stop offset="0" stopColor="var(--copper-deep)" />
                    <stop offset="0.2" stopColor="var(--copper)" />
                    <stop offset="0.36" stopColor="var(--copper-lit)" />
                    <stop offset="0.55" stopColor="var(--copper)" />
                    <stop offset="1" stopColor="var(--copper-deep)" />
                  </linearGradient>
                  <linearGradient id="ring" x1="0" x2="1">
                    <stop offset="0" stopColor="var(--brass-deep)" />
                    <stop offset="0.36" stopColor="var(--brass-lit)" />
                    <stop offset="1" stopColor="var(--brass-deep)" />
                  </linearGradient>
                </defs>
                <path
                  d={`M${plan.column - 38} 58 Q${plan.column - 38} 14 ${plan.column} 10 Q${plan.column + 38} 14 ${plan.column + 38} 58 V${plan.h - 30} Q${plan.column + 38} ${plan.h - 8} ${plan.column} ${plan.h - 8} Q${plan.column - 38} ${plan.h - 8} ${plan.column - 38} ${plan.h - 30}Z`}
                  fill="url(#vessel)"
                />
                {[58, plan.h / 2 - 40, plan.h / 2 + 32, plan.h - 40].map((y) => (
                  <rect key={y} x={plan.column - 42} y={y} width="84" height="9" rx="2" fill="url(#ring)" />
                ))}
                <rect x={plan.column - 13} y="84" width="26" height={Math.max(20, plan.h / 2 - 146)} rx="13" fill="var(--copper-deep)" />
                <rect x={plan.column - 9} y="88" width="18" height={Math.max(12, plan.h / 2 - 154)} rx="9" fill="var(--spirit)" opacity="0.85" />
              </g>
            )}
            {!plan.tall && plan.pipes.map((p, i) => <rect key={i} x={plan.column + 142} y={p.valve[1] - p.width / 2 - 4} width="9" height={p.width + 8} rx="2" fill="url(#ring)" />)}
          </svg>
        )}
        <canvas ref={canvas} className={css.drops} aria-hidden="true" />
        {plan && !plan.tall && (
          <ol className={css.paper} style={{ height: plan.h / 2 - 34, width: `calc(${plan.column - 56}px - var(--gutter))` }} aria-hidden="true">
            {newest.map(({ c, n }) => (
              <li key={n}>
                <span>{still.cuts[c[1]]!.name}</span>
                <span className="mono">
                  {count(c[2])} in, {count(c[3])} out
                </span>
                <Money usd={(c[2] * still.price.in + c[3] * still.price.out) / 1e6} />
              </li>
            ))}
          </ol>
        )}
        {plan && !plan.tall && (
          <p className={css.plaque} style={{ left: 0, top: plan.h / 2 + 34, width: plan.column - 60 }}>
            <b>DocuMind</b>
            <span>answers questions about people's documents, and asks a model {(still.calls / Math.max(1, still.runs)).toFixed(1)} times for each one</span>
          </p>
        )}
        {plan &&
          !plan.tall &&
          plan.pipes.map((p, i) => (
            <div key={i} className={css.valve} style={{ left: p.valve[0], top: p.valve[1] }}>
              <button
                aria-label={`Turn the valve of “${still.cuts[i]!.name}”`}
                aria-describedby={stuck === i ? "stuck" : undefined}
                data-stuck={stuck === i || undefined}
                onClick={() => setStuck(stuck === i ? null : i)}
                onBlur={() => setStuck(null)}
                onKeyDown={(e) => e.key === "Escape" && setStuck(null)}
              >
                <Wheel />
              </button>
              {stuck === i && (
                <p id="stuck" role="status" className={css.note} data-up={i > still.cuts.length - 2 || undefined}>
                  {status[i]!.why}
                </p>
              )}
            </div>
          ))}
        <ul className={css.tags}>
          {still.cuts.map((c, i) => (
            <li
              key={c.id}
              ref={(el) => {
                tags.current[i] = el;
              }}
              onPointerEnter={() => setNear(i)}
              onPointerLeave={() => setNear(null)}
            >
              <Glass level={spent ? level.usd[i]! / spent : 0} tone="copper" />
              <div>
                <h2>{c.name}</h2>
                <p className="small">{c.does}</p>
                <p className={css.facts}>
                  <span className="mono">{count(level.calls[i]!)}</span> {level.calls[i] === 1 ? "call" : "calls"},{" "}
                  <span className="mono">{spent ? Math.round((level.usd[i]! / spent) * 100) : 0}%</span> of the money
                </p>
                <p className={css.route} data-stage={status[i]!.stage}>
                  {status[i]!.stage === "original" ? status[i]!.words : <Link href="/proof/">{status[i]!.words}</Link>}
                </p>
              </div>
            </li>
          ))}
        </ul>
      </div>

      <div className={`wrap ${css.tape}`}>
        <button
          className={css.play}
          aria-label={playing ? "Pause the recording" : over ? "Play the recording again" : "Play the recording"}
          onClick={() => {
            if (!playing && over) goTo(0);
            setPlaying(!playing);
          }}
        >
          <svg viewBox="0 0 20 20" aria-hidden="true" fill="currentColor">
            {playing ? <path d="M5 3h3.500v14H5zM11.500 3H15v14h-3.500z" /> : over ? <path d="M10 3a7 7 0 1 1-6.600 4.700l2 .700A4.900 4.900 0 1 0 10 5.100V8L5.500 4 10 0Z" /> : <path d="M5 2.500 17 10 5 17.500Z" />}
          </svg>
        </button>
        <label className={css.reel} style={{ "--p": at / LENGTH } as CSSProperties}>
          <span className="sr">Place in the recording</span>
          <input
            type="range"
            min={0}
            max={Math.ceil(LENGTH)}
            step={1}
            value={Math.round(at)}
            aria-valuetext={`${Math.floor(at / 60)} of ${Math.round(still.minutes)} minutes, ${calls} calls`}
            onChange={(e) => goTo(Number(e.target.value))}
          />
        </label>
        <p className="small">
          <b>{still.label}</b>, {day(still.recorded)}: <span className="mono">{count(still.runs)}</span> made-up questions, <span className="mono">{count(still.calls)}</span> real calls in{" "}
          <span className="mono">{Math.round(still.minutes)}</span> minutes. Priced at{" "}
          <a href={still.price.source}>
            {still.price.provider}'s list price
          </a>{" "}
          for {still.price.model.split("/").pop()} on {day(still.price.seen)}. DocuMind itself runs on the free tier.
        </p>
      </div>
    </section>
  );
}
