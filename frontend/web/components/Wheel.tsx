/** A brass valve wheel. */
export function Wheel() {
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
