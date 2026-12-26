"use client";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { big, low, right, SCALE, small, upright, type Play } from "../stage";
import { calm, useStage, World } from "../useStage";
import css from "./lost.module.css";

type Chapter = "lost";
const play: Play<Chapter> = {
  ground: { light: { lost: "#b9e4c9" }, dark: { lost: "#0a2a20" } },
  pose(_, W, H) {
    if (low(W, H)) {
      const s = right(W, H);
      return { big: big(s.x, H * 0.32 + s.r, s.r, { lid: 0.25, tilt: -0.1 }), small: small(s.me, s.floor, s.you) };
    }
    const tall = upright(W, H);
    const tablet = tall && W > 700;
    const r = tall ? W * 0.72 : Math.max(W * 0.33, H * 0.6);
    return {
      big: big(W * (tablet ? 0.31 : tall ? 0.6 : 0.62), H * (tall ? 0.6 : 0.44) + r, r, { lid: 0.25, tilt: -0.1 }),
      small: small(W - (r / SCALE) * (tall ? 0.8 : 0.82), H - (r / SCALE) * 0.86, r / SCALE),
    };
  },
};
const SAYS = ["Never heard of it.", "Still no.", "I’m quite sure.", "You could ask the small one."];

/** An address that leads nowhere. It falls on the giant like any other question, and the giant doesn't know. */
export function Lost() {
  const { root, stage, scene, world } = useStage<Chapter>(play, "lost");
  const [asked, setAsked] = useState("");
  const [tries, setTries] = useState(0);
  const begun = useRef(false);
  const ask = (path = asked) => {
    const s = stage.current;
    const no = () => {
      setTries((n) => n + 1);
      if (s) s.big.no = 0.9;
    };
    if (!s || calm()) return no();
    s.drop(path, s.big, "", no, undefined, 0.3);
  };
  useEffect(() => {
    if (scene !== "ready" || begun.current) return;
    begun.current = true;
    const path = decode(location.pathname).slice(0, 40);
    setAsked(path);
    const id = setTimeout(() => ask(path), 700);
    return () => clearTimeout(id);
    // once, as soon as the two are there
  }, [scene]);
  return (
    <div ref={root}>
      <World {...world} />
      <section data-chapter="lost" className={css.lost}>
        <h1><span>No such</span> <span>page here.</span></h1>
        <p className={css.lead}>The address you asked for falls on the giant’s head. It knows 20,915 million numbers by heart, and this isn’t one of its pages.</p>
        <h2 aria-live="polite">{tries ? SAYS[Math.min(tries, SAYS.length) - 1] : "Hmm."}</h2>
        <p className={css.act}>
          <Link className="button" href="/">Back to the start</Link>
          <button className="button quiet" onClick={() => ask()}>Ask it again</button>
        </p>
      </section>
    </div>
  );
}

const decode = (path: string) => {
  try {
    return decodeURIComponent(path);
  } catch {
    return path;
  }
};
