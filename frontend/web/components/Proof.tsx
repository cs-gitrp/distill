"use client";
import { animate, motion, useMotionValue, useTransform } from "motion/react";
import Link from "next/link";
import { useRef, useState, type PointerEvent } from "react";
import { headline, paths, rest } from "@/lib/logbook";
import { PLAIN, reading, verdict, type Card } from "@/lib/proof";
import { day } from "@/lib/still";
import type { Entry } from "@/lib/types";
import { Interval } from "./Interval";
import css from "./proof.module.css";

const REPO = "https://github.com/cs-gitrp/distill/blob/main/";
const CONDITIONS = ["quality", "must-pass cases", "cost against the current model", "p95 latency against the current model"];
const LIMITS: Record<string, string> = {
  quality: "95% sure it is above the line",
  "must-pass cases": "all of them",
  "cost against the current model": "at most a third",
  "p95 latency against the current model": "at most 1.1 times as slow",
  "judge checked against people": "only when a model does the scoring",
};
const when = (at: string) => `${day(at.slice(0, 10))}, ${at.slice(11, 16)} UTC`;

function Linked({ text }: { text: string }) {
  return paths(text).map((p, k) => (p.path ? <a key={k} href={REPO + p.path}>{p.text}</a> : p.text));
}

/** The evidence for one switch, in the order it came to be. Without a result it shows what was announced, and blanks. */
export function Proof({ name, plan, card, approved }: { name: string; plan: Entry | null; card: Card | null; approved: string | null }) {
  const v = card && verdict(card);
  const margin = card?.rule.margin ?? 0.03;
  const gates = card?.gates ?? CONDITIONS.map((n) => ({ name: n, value: null, limit: LIMITS[n]!, ok: null }));
  return (
    <div className={`wrap ${css.room}`}>
      <header className={css.intro}>
        <h1>
          Proof <em>first</em>
        </h1>
        <p className="lead">
          One sheet for each switch. The conditions are written on it <strong>before</strong> the test runs. The result is filled in once. Then a person decides, with a key.
        </p>
      </header>

      <div className={css.bench}>
        <article className={css.sheet} aria-labelledby="cut">
          <header>
            <div>
              <p className="small">Proof sheet for the cut</p>
              <h2 id="cut">{name}</h2>
              <p>{card ? `${card.student}, instead of ${card.original}` : "A small model, instead of gpt-oss-20b"}</p>
            </div>
            {v && (
              <motion.span className={`stamp ${css.verdict}`} data-tone={v.tone} initial={{ opacity: 0, scale: 1.7, rotate: -9 }} whileInView={{ opacity: 1, scale: 1, rotate: -3 }} viewport={{ once: true }} transition={{ type: "spring", stiffness: 300, damping: 17, delay: 1.5 }}>
                {v.word}
              </motion.span>
            )}
          </header>

          <section>
            <h3>What was announced</h3>
            {plan ? (
              <>
                <p>
                  <span className={`stamp ${css.dated}`}>Written {when(plan.at)}</span>
                </p>
                <p className={css.claim}>{headline(plan)}</p>
                <dl className={css.plan}>
                  {rest(plan)
                    .filter(([k]) => k !== "Cut")
                    .map(([k, text]) => (
                      <div key={k}>
                        <dt>{k}</dt>
                        <dd>
                          <Linked text={text} />
                        </dd>
                      </div>
                    ))}
                </dl>
                <p className="small">
                  <Link href={`/logbook/#entry-${plan.seq}`}>Entry {plan.seq} in the logbook</Link>
                </p>
              </>
            ) : (
              <p className={css.none}>Nothing yet. When this test is announced, it appears here before it runs.</p>
            )}
          </section>

          <section>
            <h3>Is it as good?</h3>
            <Interval margin={margin} quality={card?.quality} />
            {!card && <p className={css.says}>The red line is drawn. The result comes after it, never the other way round.</p>}
            {card && v && (
              <p className={css.says}>
                {v.says} <span className="small">Measured on {card.quality.n} questions the model had never seen, {when(card.measured_at)}.</span>
              </p>
            )}
          </section>

          <section>
            <h3>Every condition</h3>
            <ul className={css.gates}>
              {gates.map((g, i) => (
                <motion.li key={g.name} data-ok={String(card ? g.ok : "wait")} initial={{ x: -14 }} whileInView={{ x: 0 }} viewport={{ once: true }} transition={{ delay: 0.12 * i, duration: 0.45, ease: [0.16, 1, 0.3, 1] }}>
                  <svg viewBox="0 0 24 24" aria-hidden="true">
                    <rect x="2" y="2" width="20" height="20" rx="4" />
                    {card && g.ok === true && <path d="M7 12.500 10.500 16 17 8" />}
                    {card && g.ok === false && <path d="M7.500 7.500 16.500 16.500 M16.500 7.500 7.500 16.500" />}
                    {card && g.ok === null && <path d="M7.500 12H16.500" />}
                  </svg>
                  <span>{PLAIN[g.name] ?? g.name}</span>
                  <span className="small">{LIMITS[g.name] ?? g.limit}</span>
                  <b>{card ? reading(g) : "not in yet"}</b>
                </motion.li>
              ))}
            </ul>
          </section>

          {card && (
            <section>
              <h3>Both, side by side</h3>
              <div className={css.scroll} data-may-overflow tabIndex={0} role="region" aria-label="Measurements of both models">
                <table>
                  <thead>
                    <tr>
                      <th scope="col">Measured</th>
                      <th scope="col">Original</th>
                      <th scope="col">Small model</th>
                      <th scope="col">Where from</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(card.numbers).map(([k, n]) => (
                      <tr key={k}>
                        <th scope="row">
                          {k} <span className="small">{n.unit}</span>
                        </th>
                        <td className="mono">{n.original ?? "–"}</td>
                        <td className="mono">{n.student ?? "–"}</td>
                        <td className="small">
                          <Linked text={n.source} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {card && (
            <section>
              <h3>Where it did worse</h3>
              {card.failures.count === 0 ? (
                <p>Nowhere, on these questions.</p>
              ) : (
                <details className={css.failures}>
                  <summary>
                    Read {card.failures.shown.length === card.failures.count ? `all ${card.failures.count}` : `the first ${card.failures.shown.length} of ${card.failures.count}`}
                  </summary>
                  <ol>
                    {card.failures.shown.map((f, i) => (
                      <li key={i}>
                        <dl>
                          {Object.entries(f)
                            .filter(([k]) => k !== "id")
                            .map(([k, text]) => (
                              <div key={k}>
                                <dt>{k}</dt>
                                <dd>{String(text)}</dd>
                              </div>
                            ))}
                        </dl>
                      </li>
                    ))}
                  </ol>
                </details>
              )}
              {card.caveats.length > 0 && (
                <>
                  <h3 className={css.but}>What this doesn't show</h3>
                  <ul className={css.caveats}>
                    {card.caveats.map((c) => (
                      <li key={c}>{c}</li>
                    ))}
                  </ul>
                </>
              )}
            </section>
          )}
          {card && (
            <footer className="small">
              Fingerprint of this sheet <span className="mono">{card.hash.replace("sha256:", "").slice(0, 16)}</span>. Change one number and the approval is void.
            </footer>
          )}
        </article>
        <Safe card={card} approved={approved} />
      </div>
    </div>
  );
}

/** The spirit safe: anyone may look, one person holds the key. */
function Safe({ card, approved }: { card: Card | null; approved: string | null }) {
  const turn = useMotionValue(approved ? 90 : 0);
  const spin = useTransform(turn, (d) => `rotate(${d}deg)`);
  const [tried, setTried] = useState(false);
  const from = useRef<number | null>(null);
  const why = approved
    ? approved
    : !card
      ? "There is nothing to approve: the test hasn't been run."
      : card.answer !== "promote"
        ? "The key doesn't turn. A sheet that isn't proved can't be approved, by anyone."
        : "It is proved, and waits for the person who holds the key. Visitors can look, not turn.";
  const resist = () => {
    setTried(true);
    if (!approved) void animate(turn, [turn.get(), 13, -5, 3, 0], { duration: 0.65, ease: "easeOut" });
  };
  const down = (e: PointerEvent) => {
    from.current = e.clientX;
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const move = (e: PointerEvent) => {
    if (from.current === null || approved) return;
    const pull = e.clientX - from.current; // it gives a little, then less and less
    turn.set(Math.sign(pull) * 16 * (1 - Math.exp(-Math.abs(pull) / 60)));
  };
  const up = () => {
    if (from.current === null) return;
    from.current = null;
    resist();
  };
  return (
    <aside className={css.safe} aria-label="Approval">
      <div className={css.lock}>
        <button aria-label="Turn the key" aria-describedby="key" onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={() => { from.current = null; turn.set(approved ? 90 : 0); }} onClick={(e) => e.detail === 0 && resist()}>
          <svg viewBox="0 0 160 160" aria-hidden="true">
            <defs>
              <radialGradient id="plate" cx="0.36" cy="0.3" r="0.9">
                <stop offset="0" stopColor="var(--brass-lit)" />
                <stop offset="0.5" stopColor="var(--brass)" />
                <stop offset="1" stopColor="var(--brass-deep)" />
              </radialGradient>
            </defs>
            <circle cx="80" cy="80" r="72" fill="url(#plate)" stroke="var(--brass-deep)" strokeWidth="2" />
            <circle cx="80" cy="80" r="60" fill="none" stroke="var(--brass-deep)" strokeOpacity="0.5" />
            {[45, 135, 225, 315].map((a) => (
              <circle key={a} cx={80 + 66 * Math.cos((a * Math.PI) / 180)} cy={80 + 66 * Math.sin((a * Math.PI) / 180)} r="3" fill="var(--brass-deep)" />
            ))}
            <circle cx="80" cy="80" r="17" fill="var(--brass-deep)" />
            <motion.g style={{ transform: spin, transformOrigin: "80px 80px", transformBox: "view-box" }}>
              <path d="M80 92 V72" stroke="#2a2005" strokeWidth="9" strokeLinecap="round" />
              <path d="M73 76 H87 V52 H73Z" fill="var(--copper)" stroke="var(--copper-deep)" strokeWidth="1.500" />
              <path fillRule="evenodd" d="M80 12a21 21 0 1 1 0 42 21 21 0 0 1 0-42Zm0 11a10 10 0 1 0 0 20 10 10 0 0 0 0-20Z" fill="var(--copper)" stroke="var(--copper-deep)" strokeWidth="1.500" />
              <path d="M66 24a19 19 0 0 1 14-8" stroke="var(--copper-lit)" strokeWidth="3" fill="none" strokeLinecap="round" />
            </motion.g>
          </svg>
        </button>
      </div>
      <h2>{approved ? "Approved" : "Locked"}</h2>
      <p id="key" role="status" className="small" data-tried={tried || undefined}>
        {why}
      </p>
    </aside>
  );
}
