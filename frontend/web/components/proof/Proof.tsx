"use client";
import Link from "next/link";
import { useEffect, useMemo, useRef, useState, type PointerEvent } from "react";
import { headline, paths, rest } from "@/lib/logbook";
import { amount, CONDITIONS, limit, PLAIN, points, reading, RULE, verdict, type Card, type standing } from "@/lib/proof";
import { number } from "@/lib/replay";
import { count, day } from "@/lib/format";
import type { Entry } from "@/lib/types";
import { Room } from "@/lib/room";
import { big, right, SCALE, small, Spring, type Play } from "../stage";
import { calm, useStage, World } from "../useStage";
import css from "./proof.module.css";

const REPO = "https://github.com/cs-gitrp/distill/blob/main/";
/** Said better in words elsewhere on the page, or only meant for the program. */
const MACHINE = ["slice", "rule", "extra_margin", "places"];
const WORD = { PROVED: "Cleared.", "NOT GOOD ENOUGH": "Not good enough.", "CAN'T TELL": "Too close to call." } as Record<string, string>;
type Yes = ReturnType<typeof standing>;
const when = (at: string) => `${day(at.slice(0, 10))}, ${at.slice(11, 16)} UTC`;

/** The field: height is quality. The giant's head is zero, "as good as the giant"; a point is `k` px. */
function field(m: Room, worst: number) {
  const { W, H, tall } = m;
  if (m.low) {
    // the words have the left half: the bar rests on a post where they end
    const { r, you: me, x: giant, me: x } = right(m);
    const [zero, stand] = [H * 0.27, H - me * 1.86];
    return { tall, zero, k: Math.min(H * 0.05, (stand - zero) / Math.max(4, worst)), stand, r, me, x: x + W * 0.025, giant, from: W * 0.505 };
  }
  const zero = tall ? Math.max(H * 0.5, 400) : H * 0.4; // on a phone the words need the first 400 px
  const r = tall ? Math.min(W * 0.72, (H - zero) / 1.7) : Math.max(H * 0.66, W * 0.3);
  const me = Math.min(r / SCALE, tall ? W * 0.19 : H * 0.2); // one bead is one million parameters here too
  const stand = H - me * 1.86; // the top of the small one's head when it stands
  const k = Math.min(H * (tall ? 0.034 : 0.046), (stand - zero) / Math.max(4, worst));
  return { tall, zero, k, stand, r: me * SCALE, me, x: W * (tall ? 0.22 : 0.49), giant: W * (tall ? 0.98 : 0.86), from: 0 };
}

type Chapter = "jump" | "sheet" | "key";
const GROUND = {
  light: { jump: "#ffe08a", sheet: "#b9e4c9", key: "#0d1440" },
  dark: { jump: "#33280a", sheet: "#0a2a20", key: "#04061a" },
};

/** The evidence for one switch, in the order it came to be. Without a result it shows what was announced, and blanks. */
export function Proof({ name, plan, card, earlier, yes }: { name: string; plan: Entry | null; card: Card | null; earlier: Card[]; yes: Yes }) {
  const margin = +((card?.rule ?? RULE).margin * 100).toFixed(1);
  const approved = Boolean(yes && !yes.ended);
  const worst = card ? -Math.min(0, card.quality.low) * 100 : 0;
  const play = useMemo<Play<Chapter>>(
    () => ({
      ground: GROUND,
      pose(chapter, m) {
        const { W, H } = m;
        const f = field(m, worst); // its eyes stay below the bar, or nobody sees it say no
        if (chapter === "jump") return { big: big(f.giant, f.zero + f.r, f.r, { lid: 0.18, up: Math.min(0.68, 0.84 - (margin * f.k + 26) / f.r), gap: f.tall ? 0.17 : 0.2 }), small: small(f.x, H - f.me * 0.86, f.me) };
        if (chapter === "sheet") return f.tall ? { big: big(W * 1.9, H * 0.6, f.r), small: small(W * 1.5, H, f.me) } : { big: big(W * 1.06, H * 0.5 + f.r, f.r, { lid: 0.3, gap: 0.17 }), small: small(W * 0.82, H - f.me * 0.7, f.me) };
        if (f.from) return { big: big(f.giant, H * 0.4 + f.r, f.r, { lid: approved ? 1 : 0.1, tilt: approved ? 0 : -0.2 }), small: small(f.x, H - f.me * 0.86, f.me) };
        const r = f.tall ? W * 0.6 : Math.max(W * 0.3, H * 0.55);
        return { big: big(W * (f.tall ? 0.72 : 0.72), H * (f.tall ? 0.66 : 0.46) + r, r, { lid: approved ? 1 : 0.1, tilt: approved ? 0 : -0.2 }), small: small(W * (f.tall ? 0.18 : 0.44), H - (r / SCALE) * 0.86, r / SCALE) };
      },
    }),
    [margin, worst, approved],
  );
  const { root, stage, world, chapter, scene } = useStage<Chapter>(play, "jump");
  const v = card && verdict(card);
  const gates = card?.gates ?? CONDITIONS.map((n) => ({ name: n, value: null, limit: "", ok: null }));
  const extra = (card?.announced.plan ?? plan?.body)?.extra_margin as number | undefined;
  const measured = Object.entries(card?.numbers ?? {});
  const missed = card ? [...Object.entries(card.must_pass.failed), ...Object.entries(card.must_pass.failed_only_reported)] : [];
  return (
    <div ref={root}>
      <World {...world} />
      <Jump {...{ stage, card, plan, margin, worst, tries: earlier.length, active: scene === "ready" && chapter === "jump" }} />

      <section data-chapter="sheet" className={css.sheet}>
        <h2>{number(gates.length)} things must hold.</h2>
        <p className={css.lead}>
          {card ? `${card.student}, instead of ${card.original}, for one job: ` : "A small model instead of gpt-oss-20b, for one job: "}
          {name.toLowerCase()}.
        </p>
        <ul className={css.gates}>
          {gates.map((g) => (
            <li key={g.name} data-ok={String(card ? g.ok : "wait")}>
              <i aria-hidden="true" />
              <b>{PLAIN[g.name] ?? g.name}</b>
              <span>{limit(g.name, card?.rule, extra, card?.must_pass.must) || g.limit}</span>
              <em>{card ? reading(g) : "not in yet"}</em>
            </li>
          ))}
        </ul>

        <h3>What was announced</h3>
        {plan ? (
          <>
            <p className={css.claim}>{headline(plan)}</p>
            <dl className={css.plan}>
              <div><dt>Written</dt><dd>{when(plan.at)}, as <Link href={`/logbook/#entry-${plan.seq}`}>entry {plan.seq} in the logbook</Link></dd></div>
              {rest(plan, MACHINE).map(([k, text]) => <div key={k}><dt>{k}</dt><dd><Linked text={text} /></dd></div>)}
            </dl>
          </>
        ) : (
          <p className={css.lead}>Nothing yet. When this test is announced it appears here, before it runs.</p>
        )}

        {card && (
          <>
            <h3>Both, side by side</h3>
            <div className={css.scroll} data-may-overflow tabIndex={0} role="region" aria-label="Measurements of both models">
              <table>
                <thead><tr><th scope="col">Measured</th><th scope="col">Giant</th><th scope="col">Small one</th><th scope="col">Where from</th></tr></thead>
                <tbody>
                  {measured.filter(([, n]) => n.original !== null).map(([k, n]) => (
                    <tr key={k}><th scope="row">{k} <small>{n.unit}</small></th><td>{amount(n.original, n.unit)}</td><td>{amount(n.student, n.unit)}</td><td><small><Linked text={n.source} /></small></td></tr>
                  ))}
                </tbody>
              </table>
            </div>
            <h3>The same exam, sat by others</h3>
            <dl className={css.plan}>
              {measured.filter(([, n]) => n.original === null).map(([k, n]) => <div key={k}><dt>{k}</dt><dd>{amount(n.student, n.unit)}</dd></div>)}
            </dl>
            <h3>Where it did worse</h3>
            {missed.length > 0 && (
              <>
                <p className={css.lead}>
                  {Object.keys(card.must_pass.failed).length > 0 ? "It missed questions nobody may miss:" : "It got every question nobody may miss. These it missed too, but the giant misses them itself, so they don’t count against it:"}
                </p>
                <dl className={css.plan}>
                  {missed.map(([id, why]) => <div key={id}><dt>{id}{id in card.must_pass.failed ? "" : " (doesn’t count: the giant misses it too)"}</dt><dd>{why}</dd></div>)}
                </dl>
              </>
            )}
            {card.failures.count === 0 ? (
              <p className={css.lead}>{missed.length ? "On the other questions: nowhere." : "Nowhere, on these questions."}</p>
            ) : (
              <details className={css.failures}>
                <summary>Read {card.failures.shown.length === card.failures.count ? `all ${card.failures.count}` : `the first ${card.failures.shown.length} of ${card.failures.count}`}</summary>
                <ol>
                  {card.failures.shown.map((f, i) => (
                    <li key={i}><dl className={css.plan}>{Object.entries(f).filter(([k]) => k !== "id").map(([k, text]) => <div key={k}><dt>{k}</dt><dd>{String(text)}</dd></div>)}</dl></li>
                  ))}
                </ol>
              </details>
            )}
            {card.caveats.length > 0 && (
              <>
                <h3>What this doesn’t show</h3>
                <ul className={css.caveats}>{card.caveats.map((c) => <li key={c}>{c}</li>)}</ul>
              </>
            )}
          </>
        )}
        {earlier.length > 0 && (
          <>
            <h3>{earlier.length === 1 ? "The one before" : "The ones before"}</h3>
            <dl className={css.plan}>
              {earlier.toReversed().map((c) => (
                <div key={c.hash}>
                  <dt>{WORD[verdict(c).word]}</dt>
                  <dd>{c.student}, {day(c.measured_at.slice(0, 10))}, announced as <Link href={`/logbook/#entry-${c.announced.entry}`}>entry {c.announced.entry}</Link>. {verdict(c).says}</dd>
                </div>
              ))}
            </dl>
          </>
        )}
      </section>

      <Key {...{ stage, card, yes, v }} />
    </div>
  );
}

function Linked({ text }: { text: string }) {
  return paths(text).map((p, k) => (p.path ? <a key={k} href={REPO + p.path}>{p.text}</a> : p.text));
}

/** The tape begins this far to the left of the page, further than any bend reaches, so a pull never moves its print. */
const START = 400;

type Here = Pick<ReturnType<typeof useStage<Chapter>>, "stage"> & { card: Card | null };

/** The bar is a tape across the page. It gives when it is pulled, and goes back to exactly where it was. */
function Jump({ stage, card, plan, margin, worst, tries, active }: Here & { plan: Entry | null; margin: number; worst: number; tries: number; active: boolean }) {
  const quality = card?.quality;
  const v = card && verdict(card);
  const [said, say] = useState<string | null>(null);
  const [marks, setMarks] = useState<{ low?: boolean; high?: boolean; mean?: boolean }>(() => ({}));
  const tape = useRef<SVGPathElement>(null);
  const box = useRef<HTMLDivElement>(null);
  const bend = useRef({ x: 0, spring: new Spring(520, 8.5), held: null as number | null, pull: 0 });
  const jumped = useRef(false);
  const print = `at most ${margin} points behind the giant   ·   ${plan ? `sealed ${day(plan.at.slice(0, 10))}` : "fixed before the exam"}   ·   `;

  useEffect(() => {
    const s = stage.current;
    if (!s) return;
    const draw = (dt: number) => {
      const [W, H] = [innerWidth, innerHeight];
      const f = field(new Room(W, H), worst);
      const y = f.zero + margin * f.k;
      box.current?.style.setProperty("--from", `${f.from}px`);
      box.current?.style.setProperty("--bar", `${y}px`);
      box.current?.style.setProperty("--zero", `${f.zero}px`);
      box.current?.style.setProperty("--k", `${f.k}px`);
      box.current?.style.setProperty("--x", `${f.x}px`);
      box.current?.style.setProperty("--wide", `${f.me}px`);
      if (card) {
        // the lines stay where they were measured; words that would cover each other move apart
        const { low, mean, high } = card.quality;
        const room = f.tall ? 25 : 36;
        box.current?.style.setProperty("--up", `${Math.min(0, (high - mean) * 100 * f.k - room)}px`);
        box.current?.style.setProperty("--down", `${Math.max(0, room - (mean - low) * 100 * f.k)}px`);
      }
      const b = bend.current;
      if (b.held === null) b.spring.step(dt);
      else b.spring.at = b.pull;
      // a head that goes through the tape takes it along for a moment
      const head = s.small.body.top;
      if (s.small.hop > 5 && Math.abs(head - y) < 26 && b.held === null) {
        b.x = s.small.body.x;
        b.spring.speed = Math.sign(-s.small.rise) * 420;
      }
      const d = b.spring.at;
      const x = Math.min(W - 40, Math.max(40, b.x || W * 0.4));
      const reach = Math.min(260, W * 0.3);
      tape.current?.setAttribute("d", `M${-START} ${y} L${Math.min(-20, x - reach * 1.6)} ${y} C${x - reach * 0.7} ${y} ${x - reach * 0.45} ${y + d} ${x} ${y + d} S${x + reach * 0.7} ${y} ${Math.max(W + 20, x + reach * 1.6)} ${y} L${W + 60} ${y}`);
    };
    s.small.learnt = card ? 0.9 : 0; // orange once it has been trained
    s.always = draw;
    draw(0);
    const again = () => draw(0);
    addEventListener("resize", again);
    return () => {
      removeEventListener("resize", again);
      delete s.always;
    };
  }, [stage, margin, worst, active, card]);

  // three jumps: the lowest it may really be, the highest, and the measured middle
  const jump = async () => {
    const s = stage.current;
    if (!s) return;
    if (!quality) {
      s.small.jump(0.35);
      return say("That was a warm-up. It hasn’t sat the exam.");
    }
    if (calm()) return setMarks({ low: true, high: true, mean: true });
    setMarks({});
    const f = field(new Room(innerWidth, innerHeight), worst);
    for (const [k, share] of [["low", quality.low], ["high", quality.high], ["mean", quality.mean]] as const) {
      const up = Math.max(12, f.stand - (f.zero - share * 100 * f.k));
      const speed = Math.sqrt(2 * 3400 * up);
      s.small.leap(up);
      await new Promise((r) => setTimeout(r, (speed / 3400) * 1000));
      setMarks((m) => ({ ...m, [k]: true }));
      await new Promise((r) => setTimeout(r, (speed / 3400) * 1000 + 420));
    }
  };
  const latest = useRef(jump);
  latest.current = jump;
  useEffect(() => {
    if (!active || !quality || jumped.current) return;
    jumped.current = true;
    if (calm()) return void latest.current();
    const id = setTimeout(() => void latest.current(), 1200);
    return () => clearTimeout(id);
  }, [active, quality]);

  const pull = (e: PointerEvent) => {
    const b = bend.current;
    if (b.held === null) return;
    const d = e.clientY - b.held;
    b.pull = Math.sign(d) * 130 * (1 - Math.exp(-Math.abs(d) / 150)); // it gives a little, then less and less
    b.x = e.clientX;
  };
  const let_go = () => {
    const b = bend.current;
    if (b.held === null) return;
    const far = Math.abs(b.pull) > 14;
    b.held = null;
    if (!far) return;
    refuse();
  };
  const refuse = () => {
    bend.current.spring.speed = 0;
    const s = stage.current;
    if (s) s.big.no = 0.8;
    say(plan ? `No. It was sealed on ${day(plan.at.slice(0, 10))}, before the exam.` : "No. It’s written in the rules. It stays.");
  };
  const all = marks.low && marks.high && marks.mean;
  return (
    <section data-chapter="jump" className={css.jump}>
      <h1><span>The bar</span> <span>goes up first.</span></h1>
      <div ref={box} className={css.field}>
        <p className={css.zero}>as good as the giant</p>
        <svg className={css.tape} aria-hidden="true">
          <path ref={tape} id="tape" onPointerDown={(e) => {
            bend.current.held = e.clientY;
            bend.current.pull = 0;
            bend.current.x = e.clientX;
            e.currentTarget.setPointerCapture(e.pointerId);
          }} onPointerMove={pull} onPointerUp={let_go} onPointerCancel={let_go} />
          <text dy="0.34em"><textPath href="#tape" startOffset={START - 40}>{print.repeat(12)}</textPath></text>
        </svg>
        {quality && (
          <div className={css.marks} role="img" aria-label={`The small one is ${points(quality.mean)} points against the giant, somewhere between ${points(quality.low)} and ${points(quality.high)}. The bar is at ${points(-margin / 100)}.`}>
            <i data-on={all || undefined} data-tone={v!.tone} style={{ top: `calc(var(--zero) - ${quality.high * 100} * var(--k))`, height: `calc(${(quality.high - quality.low) * 100} * var(--k))` }} />
            {(["low", "high", "mean"] as const).map((k) => (
              <span key={k} data-on={marks[k] || undefined} data-is={k} style={{ top: `calc(var(--zero) - ${quality[k] * 100} * var(--k))` }}>
                <b>{points(quality[k])} <small>{k === "low" ? "at worst" : k === "high" ? "at best" : "measured"}</small></b>
              </span>
            ))}
          </div>
        )}
      </div>
      <div className={css.says}>
        <h2 aria-live="polite">{said ?? (v ? (all ? WORD[v.word] : "Watch.") : tries ? "The next one hasn’t jumped yet." : "Nobody has jumped yet.")}</h2>
        <p>
          {v && card
            ? all && `${v.says} Measured on ${count(card.quality.n)} questions it had never seen, ${when(card.measured_at)}.`
            : `To take over a job, the small one may be at most ${margin} points worse than the giant, and it has to be 95% sure. A point is one right answer in a hundred. Go on, pull the bar.`}
        </p>
        <p className={css.act}>
          <button className="button" onClick={() => void jump()}>{card ? "Jump again" : "Make it jump"}</button>
          <button
            className="button quiet"
            onClick={() => {
              Object.assign(bend.current, { x: innerWidth * 0.4, held: null });
              if (!calm()) bend.current.spring.at = 110;
              refuse();
            }}
          >
            Pull the bar
          </button>
        </p>
      </div>
    </section>
  );
}

/** Anyone may look, one person can say yes. */
function Key({ stage, card, yes, v }: Here & { yes: Yes; v: ReturnType<typeof verdict> | null }) {
  const [tried, setTried] = useState(0);
  const on = (at: string) => day(at.slice(0, 10));
  const why = yes
    ? `${yes.by} said yes on ${on(yes.at)}.${yes.ended ? ` It ended on ${on(yes.ended.at)}, and the giant has the job again: ${yes.ended.why}` : ""}`
    : !card
      ? "There’s nothing to say yes to: the exam hasn’t been held."
      : v?.tone !== "good"
        ? "The giant doesn’t move. Without a clear pass, nobody can say yes. Not even the person with the key."
        : "It passed. Now it waits for one person, who holds the key. Visitors can look, not turn.";
  return (
    <section data-chapter="key" className={css.key}>
      <h2><span>Then a person</span> <span>says yes.</span></h2>
      <p className={css.lead} role="status" key={tried} data-again={tried > 0 || undefined}>{why}</p>
      {!yes && (
        <p>
          <button
            className="button"
            onClick={() => {
              setTried((n) => n + 1);
              const s = stage.current;
              if (!s) return;
              s.big.no = 0.9;
              s.small.jump(0.25);
              s.big.body.poke(s.big.body.x - s.big.body.r * 0.8, s.big.body.y - s.big.body.r * 0.3, 1);
            }}
          >
            Let it in anyway
          </button>
        </p>
      )}
      {card && <p className={css.print}>The key fits this sheet only: {card.hash.replace("sha256:", "").slice(0, 16)}. Change one number on it and the yes is void.</p>}
    </section>
  );
}
