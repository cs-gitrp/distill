"use client";
import { motion, useSpring, useTransform } from "motion/react";
import { useEffect } from "react";
import { scale } from "@/lib/still";
import { Money, useMoney } from "./Currency";
import css from "./gauge.module.css";

const SWEEP = 220; // degrees the needle can turn
const ticks = Array.from({ length: 41 }, (_, i) => i);

/** A brass dial. The needle moves on a spring; the exact figure is always written below it. `most` is the largest
 * amount it has to show: the scale ends on a round number of whatever currency is on. */
export function Gauge({ label, usd, most, tone }: { label: string; usd: number; most: number; tone: "copper" | "verdigris" }) {
  const { show, rate } = useMoney();
  const max = scale(most * rate) / rate;
  const target = (Math.min(1, usd / max) - 0.5) * SWEEP;
  const spring = useSpring(-SWEEP / 2, { stiffness: 90, damping: 13 });
  const rotate = useTransform(spring, (d) => `rotate(${d}deg)`);
  useEffect(() => spring.set(target), [spring, target]);
  return (
    <div className={css.gauge} role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={max} aria-valuenow={usd} aria-valuetext={show(usd)}>
      <svg viewBox="0 0 200 182" aria-hidden="true">
        <defs>
          <linearGradient id={`rim-${tone}`} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="var(--brass-lit)" />
            <stop offset="0.45" stopColor="var(--brass)" />
            <stop offset="0.7" stopColor="var(--brass-deep)" />
            <stop offset="1" stopColor="var(--brass-lit)" />
          </linearGradient>
        </defs>
        <circle cx="100" cy="98" r="72" fill="var(--paper)" stroke={`url(#rim-${tone})`} strokeWidth="9" />
        <circle cx="100" cy="98" r="66.500" fill="none" stroke="var(--brass-deep)" strokeOpacity="0.45" />
        {ticks.map((i) => (
          <line
            key={i}
            x1="100" x2="100" y1="40" y2={i % 10 === 0 ? 51 : 45}
            stroke="var(--ink)" strokeWidth={i % 10 === 0 ? 2 : 1} strokeOpacity={i % 10 === 0 ? 0.85 : 0.4}
            transform={`rotate(${(i / 40 - 0.5) * SWEEP} 100 98)`}
          />
        ))}
        <text x="66" y="142" textAnchor="middle" className={css.scale}>
          0
        </text>
        <text x="134" y="142" textAnchor="middle" className={css.scale}>
          {show(max)}
        </text>
        <motion.g style={{ transform: rotate, transformOrigin: "100px 98px", transformBox: "view-box" }}>
          <path d="M98.200 110 L99.300 46 L100.700 46 L101.800 110Z" fill={`var(--${tone})`} />
        </motion.g>
        <circle cx="100" cy="98" r="6.500" fill={`url(#rim-${tone})`} stroke="var(--brass-deep)" strokeWidth="0.800" />
      </svg>
      <div className={css.reading}>
        <b>
          <Money usd={usd} />
        </b>
        <span>{label}</span>
      </div>
    </div>
  );
}
