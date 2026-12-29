import type { ReactNode } from "react";

/** Text in which names like Qwen3-0.6B and words like follow-up stay in one piece. */
export const keep = (text: string): ReactNode[] =>
  text.split(/([^\s“”"(]*[\p{L}\p{N}]-[\p{L}\p{N}][^\s“”")]*)/u).map((t, i) => (i % 2 && t.length < 28 ? <span key={i} className="name">{t}</span> : t));
