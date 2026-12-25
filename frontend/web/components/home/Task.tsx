"use client";
import { useEffect, useRef, useState } from "react";
import { pick, type Case } from "@/lib/lesson";
import css from "./home.module.css";

/**
 * One question of the job. A person said something that leans on what came before ("explain the last one"), and the
 * words it leans on have to be found and put in. `auto` plays it when nobody touches it for a while.
 */
export function Task({ c, auto, onPick }: { c: Case; auto: boolean; onPick: (right: boolean, words: string) => void }) {
  const [put, setPut] = useState<string | null>(null);
  const [wrong, setWrong] = useState<string | null>(null);
  const hole = useRef<HTMLSpanElement>(null);
  const words = useRef(new Map<string, HTMLElement>());
  const busy = useRef(false);

  const choose = async (w: string) => {
    if (busy.current || put) return;
    busy.current = true;
    const from = words.current.get(w)!;
    const to = hole.current!.getBoundingClientRect();
    const start = from.getBoundingClientRect();
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
      const ghost = from.cloneNode(true) as HTMLElement;
      ghost.className = css.ghost!;
      ghost.style.cssText = `left:${start.left}px;top:${start.top}px;max-width:${start.width}px`;
      ghost.ariaHidden = "true";
      document.body.append(ghost);
      const [dx, dy] = [to.left + to.width / 2 - start.left - start.width / 2, to.top - start.top];
      await ghost.animate(
        [{ translate: "0 0" }, { translate: `${dx * 0.5}px ${Math.min(0, dy) - 70}px`, rotate: "-7deg", offset: 0.45 }, { translate: `${dx}px ${dy}px` }],
        { duration: 460, easing: "cubic-bezier(.5,0,.3,1)" },
      ).finished.catch(() => {});
      ghost.remove();
    }
    busy.current = false;
    const right = w === c.right;
    if (right) setPut(w);
    else setWrong(w);
    onPick(right, w);
  };

  const latest = useRef(choose);
  latest.current = choose;
  useEffect(() => {
    if (!auto || put) return;
    const id = setTimeout(() => void latest.current(c.right), 11_000);
    return () => clearTimeout(id);
  }, [auto, put, wrong, c]);

  const [before, vague, after] = c.message;
  return (
    <div className={css.task}>
      <p className={css.asked}>{c.asked}</p>
      <p className={css.answer}>
        {c.answer.map((piece, i) => {
          const w = pick(piece);
          if (!w) return <span key={i}>{piece}</span>;
          // not a real <button>: those can't break over two lines like the words around them
          return (
            <span
              key={i} role="button" tabIndex={put ? -1 : 0} aria-disabled={Boolean(put)} ref={(el) => void (el && words.current.set(w, el))}
              data-gone={put === w || undefined} data-wrong={wrong === w || undefined} onClick={() => void choose(w)}
              onKeyDown={(e) => {
                if (e.key !== "Enter" && e.key !== " ") return;
                e.preventDefault();
                void choose(w);
              }}
            >
              {w}
            </span>
          );
        })}
      </p>
      <p className={css.message} aria-live="polite">
        {before}
        <span ref={hole} className={css.hole} data-put={put ? "" : undefined}>{put ?? vague}</span>
        {after}
      </p>
    </div>
  );
}
