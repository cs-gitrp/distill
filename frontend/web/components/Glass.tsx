import css from "./glass.module.css";

/** A glass that fills from the bottom. `level` is 0 to 1. */
export function Glass({ level, tone, big = false }: { level: number; tone: "copper" | "verdigris"; big?: boolean }) {
  const id = big ? "big" : "small";
  return (
    <svg className={big ? css.big : css.small} viewBox="0 0 48 66" aria-hidden="true">
      <clipPath id={`glass-${id}`}>
        <path d="M6 3 L10.500 58 Q11 62 15 62 H33 Q37 62 37.500 58 L42 3Z" />
      </clipPath>
      <path d="M5 2 L9.700 58.500 Q10.300 63 15 63 H33 Q37.700 63 38.300 58.500 L43 2" fill="var(--glass)" />
      <g clipPath={`url(#glass-${id})`}>
        <g className={css.liquid} style={{ transform: `translateY(${(1 - Math.min(1, level)) * 58 + (level ? 0 : 6)}px)` }}>
          <rect x="0" y="7" width="48" height="60" fill={tone === "copper" ? "var(--spirit)" : "var(--verdigris-lit)"} />
          <ellipse cx="24" cy="7" rx="19" ry="2.600" fill={tone === "copper" ? "var(--copper-lit)" : "var(--verdigris-lit)"} />
        </g>
      </g>
      <path d="M5 2 L9.700 58.500 Q10.300 63 15 63 H33 Q37.700 63 38.300 58.500 L43 2" fill="none" stroke="var(--glass-edge)" strokeWidth="1.600" strokeLinecap="round" />
      <path d="M11.500 9 L14.600 52" stroke="#fff" strokeOpacity="0.55" strokeWidth="2.200" strokeLinecap="round" />
    </svg>
  );
}
