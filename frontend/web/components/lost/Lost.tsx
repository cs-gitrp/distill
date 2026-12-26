"use client";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { big, faces, halves, SCALE, small, type Play } from "../stage";
import { calm, useStage, World } from "../useStage";
import css from "./lost.module.css";

type Chapter = "lost";
const play: Play<Chapter> = {
  ground: { light: { lost: "#b9e4c9" }, dark: { lost: "#0a2a20" } },
  pose(_, m) {
    const { W, H, tall } = m;
    if (m.low) return halves(m, 0.25);
    const asks = { lid: 0.22, tilt: -0.1, turn: -0.24 };
    const r = tall ? Math.min(W * 0.66, H * 0.42) : Math.min(W * 0.33, H * 0.6);
    const you = r / SCALE;
    const him = tall ? big(W * 0.4, Math.max(H * 0.56, m.under() + H * 0.09) + r, r, asks) : m.beside(big(W * 0.68, H * 0.42 + r, r, asks), 1, W * 0.025);
    return faces(m, { big: him, small: small(Math.min(W - you * 1.12, him.x + r * 0.86), H * 0.965 - you * 0.96, you) }, -1);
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
        <h1><span data-words>No such</span> <span data-words>page here.</span></h1>
        <div className={css.words} data-words>
        <p>The address you asked for falls on the giant’s head. It knows 20,915 million numbers by heart, and this isn’t one of its pages.</p>
        <h2 aria-live="polite">{tries ? SAYS[Math.min(tries, SAYS.length) - 1] : "Hmm."}</h2>
        <p className={css.act}>
          <Link className="button" href="/">Back to the start</Link>
          <button className="button quiet" onClick={() => ask()}>Ask it again</button>
        </p>
        </div>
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
