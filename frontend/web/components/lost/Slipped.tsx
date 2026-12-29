"use client";
import Link from "next/link";
import { useEffect, useRef } from "react";
import { rgb } from "@/lib/beads";
import { paint } from "@/lib/flat";
import { smallOne } from "../stage";
import css from "./lost.module.css";

/** Something in the page broke while it was used. The small one lies on its side, drawn once and by hand: the moving one
 *  may be what broke. */
export function Slipped({ again }: { again: () => void }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const el = canvas.current;
    const g = el?.getContext("2d");
    if (!el || !g) return;
    const draw = () => {
      const size = (el.width = el.height = Math.round(el.clientWidth * Math.min(2, devicePixelRatio)));
      const c = smallOne();
      Object.assign(c, { x: size * 0.46, y: size * 0.5, r: size * 0.36, roll: 1.28, learnt: 0, lid: 0.3, tilt: -0.2, gaze: [-0.35, 0.75], foot: { x: size * 0.46, y: size * 0.86, high: 0 } });
      paint(g, c, rgb(getComputedStyle(document.documentElement).getPropertyValue("--ground").trim()), true);
    };
    draw();
    const seen = new ResizeObserver(draw);
    seen.observe(el);
    const theme = new MutationObserver(draw);
    theme.observe(document.documentElement, { attributeFilter: ["data-theme"] });
    return () => {
      seen.disconnect();
      theme.disconnect();
    };
  }, []);
  return (
    <section className={css.slipped}>
      <h1>I slipped.</h1>
      <div>
        <p>Something on this page broke. It wasn’t you.</p>
        <p className={css.act}>
          <button className="button" onClick={again}>Put me back up</button>
          <Link className="button quiet" href="/">Back to the start</Link>
        </p>
      </div>
      <canvas ref={canvas} aria-hidden="true" />
    </section>
  );
}
