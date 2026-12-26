"use client";
import { useEffect, useRef, type RefObject } from "react";
import { calm } from "../useStage";
import type { Stage } from "../stage";
import { Bar, type Mark, type Socket } from "./bar";
import { pit, type View } from "./pit";
import css from "./passmark.module.css";

type Props<C extends string> = {
  stage: RefObject<Stage<C> | null>;
  /** On screen now: the staff walks in with the two when this turns true, and the bar is set. */
  active: boolean;
  margin: number;
  view?: View;
  /** One for each question or condition: a bead in the staff. */
  sockets?: Socket[];
  /** The heights that were reached, in the order of the jumps. */
  marks?: Mark[];
  /** It is lowered from the giant's height to its own while you watch. Otherwise it hung there first. */
  arrives?: boolean;
  /** Somebody tried to move it. */
  onPull?: () => void;
  /** Set to the bar, for a page that wants to hit it. */
  bar?: RefObject<Bar | null>;
};

/** The pass mark in the scene, in front of the two. The page only holds what can be read aloud, and the place to take hold of it. */
export function PassMark<C extends string>({ stage, active, margin, view, sockets = [], marks = [], arrives, onPull, bar }: Props<C>) {
  const grip = useRef<HTMLDivElement>(null);
  const mine = useRef<Bar | null>(null);
  const from = useRef(0);
  const pulled = useRef(onPull);
  pulled.current = onPull;
  useEffect(() => {
    if (!mine.current) return;
    Object.assign(mine.current, { sockets, marks });
    stage.current?.redraw();
  });
  useEffect(() => {
    const s = stage.current;
    if (!s || !active) return;
    const b = (mine.current = new Bar(`At most ${margin} points behind the giant`, margin, calm() || !arrives));
    Object.assign(b, { sockets, marks });
    if (bar) bar.current = b;
    let wait = 0.5;
    let below = true;
    s.thing = b;
    s.props = (dt) => {
      const m = s.room();
      const p = pit(m, margin, view);
      const out = s.away * (m.W - p.staff + p.thick * 2);
      [p.staff, p.end] = [p.staff + out, p.end + out];
      if (s.away < 0.05) wait -= dt;
      if (wait < 0 || !dt) {
        if (b.step(dt)) {
          b.hit((p.staff + m.W) / 2, 520);
          s.big.squash.speed += 0.7;
          s.big.shut = s.small.shut = 1;
          s.small.squash.speed += 1.8;
        }
      }
      // a head that goes through takes the bar along for a moment
      const [head, me] = [s.small.body.top, s.small.body];
      const y = p.y + b.sag(p, me.x);
      if (b.down && b.held === null && head < y !== !below) {
        if (s.small.hop > 5) b.hit(me.x, below ? -420 : 300);
        below = head >= y;
      }
      b.draw(p, m.W, m.H, s.ground, Math.min(devicePixelRatio || 1, 1.5));
      grip.current?.style.setProperty("translate", `${p.staff + p.thick}px ${p.y - p.thick * 0.7}px`);
      grip.current?.style.setProperty("height", `${p.thick * 1.4}px`);
    };
    s.redraw();
    return () => {
      delete s.props;
      s.thing = null;
      mine.current = null;
      if (bar) bar.current = null;
    };
  }, [active, stage, margin, view, arrives]);

  const release = () => {
    if (mine.current?.release()) pulled.current?.();
  };
  return (
    <>
      <p className={css.read}>{`The bar: at most ${margin} points behind the giant. It hangs ${margin} points below the giant’s head and is sealed.`}</p>
      {active && (
        <div
          ref={grip} className={css.grip} data-grip aria-hidden="true"
          onPointerDown={(e) => {
            from.current = e.clientY;
            mine.current?.pull(e.clientX, 0);
            e.currentTarget.setPointerCapture(e.pointerId);
          }}
          onPointerMove={(e) => {
            if (mine.current?.held != null) mine.current.pull(e.clientX, e.clientY - from.current);
          }}
          onPointerUp={release} onPointerCancel={release}
        />
      )}
    </>
  );
}
