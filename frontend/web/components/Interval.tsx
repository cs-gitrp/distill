"use client";
import { motion } from "motion/react";
import { points, range } from "@/lib/proof";
import css from "./proof.module.css";

type Props = { margin: number; quality?: { mean: number; low: number; high: number; n: number } };

/** Small model minus original, in points. The line it may not cross is drawn first; the result comes after. */
export function Interval({ margin, quality }: Props) {
  const [from, to] = range(margin, quality?.low, quality?.high);
  const at = (v: number) => `${((v - from) / (to - from)) * 100}%`;
  const wide = (to - from) * 100;
  const step = wide > 40 ? 10 : wide > 16 ? 5 : wide > 8 ? 2 : 1;
  const ticks: number[] = [];
  for (let t = Math.ceil((from * 100) / step) * step; t < to * 100 - step / 4; t += step) if (t > from * 100 + step / 4) ticks.push(t);
  const good = quality && quality.low > -margin;
  const bad = quality && quality.high <= -margin;
  return (
    <figure className={css.chart}>
     <div
      role="img"
      aria-label={
        quality
          ? `The small model is ${points(quality.mean)} points against the original, between ${points(quality.low)} and ${points(quality.high)}. The line is at ${points(-margin)}.`
          : `The line is at ${points(-margin)} points. No result yet.`
      }
     >
      <div className={css.plot}>
        <div className={css.zone} style={{ width: at(-margin) }} />
        <motion.div className={css.line} style={{ left: at(-margin) }} initial={{ scaleY: 0 }} whileInView={{ scaleY: 1 }} viewport={{ once: true }} transition={{ duration: 0.6, ease: [0.16, 1, 0.3, 1] }} />
        <p className={css.may} style={{ left: at(-margin) }}>
          may not cross <b className="mono">{points(-margin)}</b>
        </p>
        <div className={css.zero} style={{ left: at(0) }} />
        {quality ? (
          <>
            <motion.div
              className={css.bar}
              data-tone={good ? "good" : bad ? "bad" : "open"}
              style={{ left: at(quality.low), right: `calc(100% - ${at(quality.high)})`, transformOrigin: "50% 50%" }}
              initial={{ scaleX: 0 }}
              whileInView={{ scaleX: 1 }}
              viewport={{ once: true }}
              transition={{ type: "spring", stiffness: 70, damping: 11, delay: 0.7 }}
            />
            <motion.i className={css.mean} style={{ left: at(quality.mean) }} initial={{ opacity: 0 }} whileInView={{ opacity: 1 }} viewport={{ once: true }} transition={{ delay: 0.75, duration: 0.2 }} />
          </>
        ) : null}
      </div>
      <div className={css.axis}>
        {ticks.map((t) => (
          <span key={t} className="mono" style={{ left: at(t / 100) }}>
            {t < 0 ? `−${-t}` : t > 0 ? `+${t}` : "0"}
          </span>
        ))}
      </div>
     </div>
      <figcaption className="small">
        <span>worse than the original</span>
        <span>better</span>
      </figcaption>
    </figure>
  );
}
