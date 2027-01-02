"use client";
import { useEffect, useRef, useState } from "react";
import { pick, type Case } from "@/lib/lesson";
import css from "./home.module.css";

type Props = {
  c: Case;
  /** Only the first pick counts, as in an exam. */
  once?: boolean;
  /** Called with the right words when nobody has done anything for a while. Never picks them for the visitor. */
  onStuck?: (words: HTMLElement) => void;
  onPick: (right: boolean, words: string) => void;
};

/** What comes right after a word stays with it at the end of a line. */
const MARK = /^[.,;:!?)]+/;

/**
 * One question of the job. A person said something that leans on what came before ("explain the last one"), and the
 * words it leans on have to be found and put in.
 */
export function Task({ c, once, onStuck, onPick }: Props) {
  const [put, setPut] = useState<string | null>(null);
  const [wrong, setWrong] = useState<string | null>(null);
  const [hint, setHint] = useState(false);
  const hole = useRef<HTMLSpanElement>(null);
  const words = useRef(new Map<string, HTMLElement>());
  const busy = useRef(false);
  const shut = Boolean(put) || Boolean(once && wrong);

  const choose = async (w: string) => {
    if (busy.current || shut) return;
    busy.current = true;
    const from = words.current.get(w)!;
    const to = hole.current!.getBoundingClientRect();
    const start = from.getBoundingClientRect();
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
      const ghost = from.cloneNode(true) as HTMLElement;
      ghost.className = css.ghost!;
      ghost.style.cssText = `left:${start.left}px;top:${start.top}px;max-width:${start.width}px`;
      ghost.ariaHidden = "true";
      ghost.dataset.flies = "";
      document.body.append(ghost);
      const [dx, dy] = [to.left + to.width / 2 - start.left - start.width / 2, to.top - start.top];
      await ghost.animate(
        [{ translate: "0 0" }, { translate: `${dx * 0.5}px ${Math.min(0, dy) - 70}px`, rotate: "-7deg", offset: 0.45 }, { translate: `${dx}px ${dy}px` }],
        { duration: 460, easing: "cubic-bezier(.5,0,.3,1)" },
      ).finished.catch(() => {});
      ghost.remove();
    }
    busy.current = Boolean(once);
    setHint(false);
    const right = w === c.right;
    if (right) setPut(w);
    else setWrong(w);
    onPick(right, w);
  };

  const stuck = useRef(onStuck);
  stuck.current = onStuck;
  const helps = Boolean(onStuck) && !put;
  useEffect(() => {
    if (!helps) return;
    let id = 0;
    const wait = () => {
      clearTimeout(id);
      id = window.setTimeout(() => {
        setHint(true);
        stuck.current?.(words.current.get(c.right)!);
      }, 11_000);
    };
    const off = new AbortController();
    for (const e of ["pointermove", "pointerdown", "keydown", "scroll"]) addEventListener(e, wait, { signal: off.signal, passive: true });
    wait();
    return () => {
      clearTimeout(id);
      off.abort();
    };
  }, [helps, wrong, c]);

  const [before, vague, after] = c.message;
  return (
    <div className={css.task}>
      <p className={css.asked}>{c.asked}</p>
      <p className={css.answer}>
        {c.answer.map((piece, i) => {
          const w = pick(piece);
          if (!w) return <span key={i}>{pick(c.answer[i - 1] ?? "") ? piece.replace(MARK, "") : piece}</span>;
          const mark = c.answer[i + 1]?.match(MARK)?.[0];
          // not a real <button>: those can't break over two lines like the words around them
          const loose = (
            <span
              role="button" tabIndex={shut ? -1 : 0} aria-disabled={shut} ref={(el) => void (el && words.current.set(w, el))}
              data-gone={put === w || undefined} data-wrong={wrong === w || undefined} data-hint={(hint && w === c.right) || undefined} data-long={w.length > 24 || undefined}
              aria-description={hint && w === c.right ? "The giant is looking at this one" : undefined} onClick={() => void choose(w)}
              onKeyDown={(e) => {
                if (e.key !== "Enter" && e.key !== " ") return;
                e.preventDefault();
                void choose(w);
              }}
            >
              {w}
            </span>
          );
          return <span key={i} className={w.length > 24 ? undefined : css.held}>{loose}{mark && <span>{mark}</span>}</span>;
        })}
      </p>
      <p className={css.message} aria-live="polite">
        {before}
        <span ref={hole} className={css.hole} data-put={put ? "" : undefined} data-long={(put?.length ?? 0) > 24 || undefined}>{put ?? vague}</span>
        {after}
      </p>
    </div>
  );
}
