"use client";
import Link from "next/link";
import { useEffect, useRef } from "react";
import { ball, rgb } from "@/lib/beads";
import { SMALL } from "../stage";
import css from "./lost.module.css";

/** Something in the page broke while it was used. */
export function Slipped({ again }: { again: () => void }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    if (canvas.current) lie(canvas.current);
  }, []);
  return (
    <section className={css.slipped}>
      <h1>I slipped.</h1>
      <p>Something on this page broke. It wasn’t you.</p>
      <p className={css.act}>
        <button className="button" onClick={again}>Put me back up</button>
        <Link className="button quiet" href="/">Back to the start</Link>
      </p>
      <canvas ref={canvas} className={css.ball} width={1000} height={1000} aria-hidden="true" />
    </section>
  );
}

const [DEEP, MID, LIT] = [rgb("#c22a00"), rgb("#ff5a1f"), rgb("#ffb48a")];
const mix = (a: number[], b: number[], t: number): number[] => a.map((v, i) => v + (b[i]! - v) * Math.min(1, Math.max(0, t)));
const css255 = (c: number[]) => `rgb(${c.map((v) => Math.round(v * 255)).join(" ")})`;

/** The small one on its side with its eyes shut, once and by hand: the moving one may be what broke. */
function lie(canvas: HTMLCanvasElement) {
  const g = canvas.getContext("2d");
  if (!g) return;
  const [middle, r] = [500, 480];
  const bead = r * Math.sqrt(14.51 / SMALL) * 0.62;
  const all = ball(SMALL);
  const beads = [];
  for (let i = 0; i < all.length; i += 4) {
    const [x, y, z] = [all[i]!, all[i + 1]! * 0.62 + all[i + 2]! * 0.78, -all[i + 1]! * 0.78 + all[i + 2]! * 0.62];
    if (z > -0.1) beads.push({ x, y, z, own: all[i + 3]! });
  }
  for (const { x, y, z, own } of beads.sort((a, b) => a.z - b.z)) {
    const light = (-0.44 * x - 0.72 * y + 0.53 * z) * 0.5 + 0.5 + (own - 0.5) * 0.1;
    const [px, py] = [middle + x * r, middle + y * r];
    const shade = g.createRadialGradient(px - bead * 0.35, py - bead * 0.5, bead * 0.05, px, py, bead);
    const tone = light < 0.6 ? mix(DEEP, MID, light / 0.6) : mix(MID, LIT, (light - 0.6) / 0.4);
    shade.addColorStop(0, css255(mix(tone, [1, 1, 1], 0.45 * light)));
    shade.addColorStop(0.5, css255(tone));
    shade.addColorStop(1, css255(mix(tone, DEEP, 0.75)));
    g.fillStyle = shade;
    g.beginPath();
    g.arc(px, py, bead, 0, 7);
    g.fill();
  }
  Object.assign(g, { lineWidth: 22, lineCap: "round", strokeStyle: "#180700" });
  for (const side of [-1, 1]) {
    g.beginPath();
    g.ellipse(middle + 170, middle + side * 125 + 20, 26, 74, 0.16, Math.PI * 0.55, Math.PI * 1.45);
    g.stroke();
  }
}
