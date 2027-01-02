"use client";
import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import { headline } from "@/lib/logbook";
import { amount, CONDITIONS, limit, PLAIN, points, reading, RULE, verdict, type Card, type standing, type Step } from "@/lib/proof";
import { number } from "@/lib/replay";
import { count, day } from "@/lib/format";
import type { Entry } from "@/lib/types";
import type { Bar, Mark, Socket } from "../passmark/bar";
import { Fields, Said } from "../Fields";
import { keep } from "../Keep";
import { PassMark } from "../passmark/PassMark";
import { inPit, pit, type View } from "../passmark/pit";
import { big, faces, halves, SCALE, small, type Play } from "../stage";
import { calm, useStage, World } from "../useStage";
import css from "./proof.module.css";

const WORD = { PROVED: "Cleared.", "NOT GOOD ENOUGH": "Not good enough.", "CAN'T TELL": "Too close to call." } as Record<string, string>;
type Yes = ReturnType<typeof standing>;
const when = (at: string) => `${day(at.slice(0, 10))}, ${at.slice(11, 16)} UTC`;

type Chapter = "jump" | "sheet" | "key";
const GROUND = {
  light: { jump: "#ffe08a", sheet: "#b9e4c9", key: "#0d1440" },
  dark: { jump: "#33280a", sheet: "#0a2a20", key: "#04061a" },
};

/** The evidence for one switch, in the order it came to be. Without a result it shows what was announced, and blanks. */
export function Proof({ name, steps, plan, card, earlier, yes }: { name: string; steps: Step[]; plan: Entry | null; card: Card | null; earlier: Card[]; yes: Yes }) {
  const margin = +((card?.rule ?? RULE).margin * 100).toFixed(1);
  const approved = Boolean(yes && !yes.ended);
  const view = useMemo<View>(() => (card ? { worst: -card.quality.low * 100, best: card.quality.high * 100, tags: true } : { near: 1.06 }), [card]);
  const play = useMemo<Play<Chapter>>(
    () => ({
      ground: GROUND,
      pose(chapter, m) {
        const { W, H, tall } = m;
        if (chapter === "jump") return faces(m, inPit(pit(m, margin, view)), 1, false);
        const asks = { lid: approved ? 1 : 0.1, tilt: approved ? 0 : -0.2 };
        if (chapter === "sheet") {
          // the giant looks over the edge of the paper, the small one from behind it
          if (tall) return { big: big(W * 0.6, H * 0.52 + W * 0.7, W * 0.7), small: small(W * 0.24, H * 0.965 - W * 0.19, W * 0.2) };
          const side = m.right(W * 0.6);
          const you = Math.min((W - side) * 0.22, H * 0.15);
          const r = you * SCALE;
          return { big: big(side + r * 0.74, H * 0.24 + r, r, { lid: 0.3, turn: -0.34, up: 0.6 }), small: small(side + you * 0.82, H * 0.965 - you * 0.96, you, { turn: -0.2 }) };
        }
        if (m.low) {
          const p = halves(m);
          return { ...p, big: { ...p.big, ...asks } };
        }
        // it stands in the way, and nothing but a person moves it
        const r = tall ? Math.min(W * 0.62, (H * 0.965 - m.under()) * 0.75) : Math.min(H * 0.72, W * 0.42);
        const you = r / SCALE;
        const top = tall ? m.under() + H * 0.05 : H * 0.36;
        return faces(m, { big: m.below(big(W * (tall ? 0.72 : 0.78), top + r, r, { ...asks, turn: -0.12 }), 24), small: m.beside(small(W * (tall ? 0.24 : 0.5), H * 0.965 - you * 0.96, you, { turn: 0.2 }), 1, tall ? -W : W * 0.03) }, 1);
      },
    }),
    [margin, view, approved],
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
      <Jump {...{ stage, name, card, plan, margin, view, tries: earlier.length, active: scene === "ready" && chapter === "jump" }} sockets={gates.map((g) => (card && g.ok !== null ? (g.ok ? "yes" : "no") : null))} />

      <section data-chapter="sheet" className={css.pages}>
        <div className={`sheet ${css.sheet}`} data-words>
        <h2>{number(gates.length)} things must hold.</h2>
        <p className={css.lead}>
          {keep(card ? `${card.student}, instead of ${card.original}, for one job: ` : "A small model instead of gpt-oss-20b, for one job: ")}
          {keep(name.toLowerCase())}.{card && ` Measured on ${count(card.quality.n)} questions it had never seen, ${when(card.measured_at)}. A point is one of them in a hundred.`}
        </p>
        <ul className={css.gates}>
          {gates.map((g) => (
            <li key={g.name} data-ok={String(card ? g.ok : "wait")}>
              <i aria-hidden="true" />
              <b>{PLAIN[g.name] ?? g.name}</b>
              <span>{limit(g.name, card?.rule, extra, card?.must_pass.must) || g.limit}</span>
              <em>{card ? reading(g, card.must_pass.must) : "not in yet"}</em>
            </li>
          ))}
        </ul>

        {steps.length > 0 && (
          <>
            <h3>First, without training</h3>
            <p className={css.lead}>If something simpler is good enough, nobody trains anything.</p>
            <ul className={css.gates}>
              {steps.map((s) => (
                <li key={s.rung} data-ok={s.ok}>
                  <i aria-hidden="true" />
                  <b>{s.name}</b>
                  <span>{s.asks} <Link href={`/logbook/#entry-${s.seq}`}>Entry {s.seq}</Link></span>
                  <em>{s.says}</em>
                </li>
              ))}
            </ul>
          </>
        )}

        <h3>What was announced</h3>
        {plan ? (
          <>
            <p className={css.claim}>{keep(headline(plan))}</p>
            <dl className={css.plan}>
              <div><dt>Written</dt><dd>{when(plan.at)}, as <Link href={`/logbook/#entry-${plan.seq}`}>entry {plan.seq} in the logbook</Link></dd></div>
            </dl>
            <Fields entry={plan} without={["slice"]} />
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
                    <tr key={k}><th scope="row">{k} <small>{n.unit}</small></th><td>{amount(n.original, n.unit)}</td><td>{amount(n.student, n.unit)}</td><td><small><Said text={n.source} /></small></td></tr>
                  ))}
                </tbody>
              </table>
            </div>
            <h3>The same exam, sat by others</h3>
            <dl className={css.plan}>
              {measured.filter(([, n]) => n.original === null).map(([k, n]) => <div key={k}><dt>{keep(k)}</dt><dd>{amount(n.student, n.unit)}</dd></div>)}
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
                <ul className={css.caveats}>{card.caveats.map((c) => <li key={c}>{keep(c)}</li>)}</ul>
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
                  <dd>{keep(c.student)}, {day(c.measured_at.slice(0, 10))}, announced as <Link href={`/logbook/#entry-${c.announced.entry}`}>entry {c.announced.entry}</Link>. {verdict(c).says}</dd>
                </div>
              ))}
            </dl>
          </>
        )}
        </div>
      </section>

      <Key {...{ stage, card, yes, v }} />
    </div>
  );
}

type Here = Pick<ReturnType<typeof useStage<Chapter>>, "stage"> & { card: Card | null };
type JumpProps = Here & { name: string; plan: Entry | null; margin: number; view: View; tries: number; active: boolean; sockets: Socket[] };
const NAMES = { low: "at worst", high: "at best", mean: "measured" } as const;

/** The pass mark, and whoever wants the job below it. With a result it jumps three times: as low as it may really be, as
 *  high, and as high as was measured. */
function Jump({ stage, name, card, plan, margin, view, tries, active, sockets }: JumpProps) {
  const quality = card?.quality;
  const v = card && verdict(card);
  const [said, say] = useState<string | null>(null);
  const [done, setDone] = useState<(keyof typeof NAMES)[]>([]);
  const bar = useRef<Bar | null>(null);
  const jumped = useRef(false);
  const marks = useMemo<Mark[]>(() => (quality ? done.map((k) => ({ at: quality[k] * 100, says: `${points(quality[k])} ${NAMES[k]}`, mine: k === "mean" })) : []), [done, quality]);

  useEffect(() => {
    const s = stage.current;
    if (!s) return;
    s.small.learnt = card ? 0.9 : 0; // orange once it has been trained
    s.redraw();
  }, [stage, active, card]);

  const jump = async () => {
    const s = stage.current;
    if (!s) return;
    if (!quality) {
      s.small.jump(0.35);
      return say("That was a warm-up. It hasn’t sat the exam.");
    }
    if (calm()) return setDone(["low", "high", "mean"]);
    setDone([]);
    for (const k of ["low", "high", "mean"] as const) {
      const p = pit(s.room(), margin, view);
      const time = s.small.leap(Math.max(12, p.stand - (p.zero - quality[k] * 100 * p.k))) * 1000;
      await new Promise((r) => setTimeout(r, time / 2));
      setDone((all) => [...all, k]);
      await new Promise((r) => setTimeout(r, time / 2 + 420));
    }
  };
  const latest = useRef(jump);
  latest.current = jump;
  useEffect(() => {
    if (!active || !quality || jumped.current) return;
    jumped.current = true;
    if (calm()) return void latest.current();
    const id = setTimeout(() => void latest.current(), 2000); // first the bar
    return () => clearTimeout(id);
  }, [active, quality]);

  const refuse = () => {
    const s = stage.current;
    if (s) s.big.no = 0.8;
    say(plan ? "No. It was sealed before the exam." : "No. It’s written in the rules. It stays.");
  };
  const all = done.length === 3;
  return (
    <section data-chapter="jump" className={css.jump}>
      <div data-held>
        <div className={css.words} data-words data-card={Boolean(card) || undefined}>
          <h1><span>The bar</span> <span>goes up first.</span></h1>
          <h2 aria-live="polite">{said ?? (v ? (all ? WORD[v.word] : "Watch.") : tries ? "The next one hasn’t jumped yet." : "Nobody has jumped yet.")}</h2>
          {quality && v && card ? (
            <div className={css.told}>
              <p data-gone={all || undefined}>Here comes {keep(card.student.split(",")[0]!)}. It wants one job: to {keep(name.toLowerCase())} so that the search finds the right place. A point is one question in a hundred.</p>
              <div data-later={!all || undefined}>
                <p className={css.measured}><b>{points(quality.mean)}</b> points against the giant, somewhere between {points(quality.low)} and {points(quality.high)}.</p>
                <p>{v.says}</p>
              </div>
            </div>
          ) : (
            <p>To take over a job, the small one may be at most {margin} points worse than the giant, and it has to be 95% sure. A point is one right answer in a hundred. Go on, pull the bar.</p>
          )}
          <p className={css.act}>
            <button className="button" onClick={() => void jump()}>{card ? "Jump again" : "Make it jump"}</button>
            <button
              className="button quiet"
              onClick={() => {
                if (!calm()) bar.current?.hit(innerWidth * 0.7, 900);
                refuse();
              }}
            >
              Pull the bar
            </button>
          </p>
        </div>
        <PassMark stage={stage} active={active} margin={margin} view={view} sockets={sockets} marks={marks} arrives bar={bar} onPull={refuse} />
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
      <div data-held>
      <h2 data-words><span>Then a person</span> <span>says yes.</span></h2>
      <div className={css.asks} data-words>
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
      </div>
      </div>
    </section>
  );
}
