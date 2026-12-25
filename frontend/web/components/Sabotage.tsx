"use client";
import { animate, motion, useMotionValue, useSpring, useTransform } from "motion/react";
import { useEffect, useRef, useState, type PointerEvent } from "react";
import raw from "@/data/drill.json";
import { count } from "@/lib/still";
import css from "./sabotage.module.css";
import { Wheel } from "./Wheel";

const WINDOW = 50; // the smallest window the rollback code looks at
const PACE = 85; // ms between two replies on screen
const PULLED = 58; // degrees the lever turns

type Phase = "ready" | "breaking" | "stopped";

/** A valve you can sabotage. The replies and the moment it shuts come from a run of the real rollback code. */
export function Sabotage() {
  const [pick, setPick] = useState(1);
  const [phase, setPhase] = useState<Phase>("ready");
  const [open, setOpen] = useState(false); // the cover over the lever
  const [seen, setSeen] = useState(raw.good_first);
  const still = useRef(false);
  const drill = raw.drills[pick]!;
  const window = drill.replies.slice(Math.max(0, seen - WINDOW), seen);
  const broken = window.filter((r) => !r).length;
  const sinceBreak = seen - raw.good_first;

  useEffect(() => {
    still.current = matchMedia("(prefers-reduced-motion: reduce)").matches;
  }, []);
  useEffect(() => {
    if (phase !== "breaking") return;
    if (seen >= drill.replies.length) {
      setPhase("stopped");
      return;
    }
    const wait = setTimeout(() => setSeen(still.current ? drill.replies.length : seen + 1), PACE);
    return () => clearTimeout(wait);
  }, [phase, seen, drill]);

  // the wheel is a real thing: it swings shut and overshoots a little
  const turn = useSpring(0, { stiffness: 60, damping: 9 });
  useEffect(() => turn.set(phase === "stopped" ? -200 : 0), [phase, turn]);

  const angle = useMotionValue(0);
  const lean = useTransform(angle, (a) => `rotate(${a}deg)`);
  const grip = useRef<{ y: number; moved: boolean } | null>(null);
  const settle = (to: number) => animate(angle, to, { type: "spring", stiffness: 260, damping: 16 });
  const pull = () => {
    if (phase !== "ready" || !open) return;
    settle(PULLED);
    setPhase("breaking");
  };
  const reset = () => {
    settle(0);
    setSeen(raw.good_first);
    setPhase("ready");
    setOpen(false);
  };
  const down = (e: PointerEvent) => {
    if (phase !== "ready" || !open) return;
    grip.current = { y: e.clientY, moved: false };
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const move = (e: PointerEvent) => {
    const g = grip.current;
    if (!g) return;
    const by = e.clientY - g.y;
    if (Math.abs(by) > 4) g.moved = true;
    angle.set(Math.max(-6, Math.min(PULLED + 6, by * 0.8)));
  };
  const up = () => {
    const g = grip.current;
    grip.current = null;
    if (!g) return;
    if (!g.moved || angle.get() > PULLED * 0.5) pull();
    else settle(0);
  };

  return (
    <section className={`wrap ${css.part}`} aria-labelledby="break">
      <div className={css.words}>
        <h2 id="break">
          Break it <em>yourself</em>
        </h2>
        <p className="lead">
          A model that was proved last week can still go wrong today. So a switched cut starts with {raw.step * 100}% of the calls, every reply is checked, and the valve shuts itself
          when too many can't be read.
        </p>
        <fieldset className={css.share} disabled={phase === "breaking"}>
          <legend>How badly should the small model break?</legend>
          <div>
            {raw.drills.map((d, i) => (
              <label key={d.broken}>
                <input
                  type="radio"
                  name="broken"
                  checked={pick === i}
                  onChange={() => {
                    setPick(i);
                    reset();
                  }}
                />
                <span>1 reply in {Math.round(1 / d.broken)}</span>
              </label>
            ))}
          </div>
        </fieldset>
        <p className="small">
          We ran this drill {count(drill.drills)} times. It was caught {drill.caught === drill.drills ? "every time" : `${count(drill.caught)} times`}: half of them within{" "}
          <b className="mono">{drill.median}</b> replies, nine in ten within <b className="mono">{drill.nine_in_ten_within}</b>. A model that fails exactly as often as is allowed, 1 reply in{" "}
          {Math.round(1 / raw.mistakes.failing)}, was stopped by mistake in <b className="mono">{raw.mistakes.stopped}</b> of {count(raw.mistakes.drills)} runs of{" "}
          {count(raw.mistakes.replies)} replies.
        </p>
      </div>

      <div className={css.rig} data-phase={phase}>
        <div className={css.lines}>
          <div className={css.main} data-more={phase === "stopped" || undefined}>
            <i aria-hidden="true" />
            <span>Original model, {phase === "stopped" ? "100" : 100 - raw.step * 100}% of calls</span>
          </div>
          <div className={css.riser} aria-hidden="true" />
          <b className={css.collar} aria-hidden="true" />
          <div className={css.branch}>
            <i aria-hidden="true" />
            <motion.div className={css.wheel} style={{ rotate: turn }} aria-hidden="true">
              <Wheel />
            </motion.div>
            <span>Small model, {phase === "stopped" ? 0 : raw.step * 100}%</span>
          </div>
        </div>

        <div className={css.window}>
          <p>
            <b>The last {WINDOW} replies.</b> <span className={css.tally} data-bad={broken || undefined}><span className="mono">{broken}</span> the app can't read</span>
          </p>
          <ol aria-hidden="true">
            {window.map((ok, i) => (
              <li key={seen - window.length + i} data-bad={ok ? undefined : ""} />
            ))}
          </ol>
        </div>

        <div className={css.lever}>
          <div className={css.slot}>
            <motion.button
              className={css.arm}
              style={{ transform: lean }}
              aria-label="Pull the lever: break the small model"
              disabled={!open || phase !== "ready"}
              onPointerDown={down}
              onPointerMove={move}
              onPointerUp={up}
              onPointerCancel={() => {
                grip.current = null;
                settle(0);
              }}
              onClick={(e) => e.detail === 0 && pull()}
            >
              <i />
            </motion.button>
            <b className={css.pivot} aria-hidden="true" />
            <button className={css.cover} data-open={open || undefined} aria-label={open ? "Close the cover" : "Lift the cover"} disabled={phase !== "ready"} onClick={() => setOpen(!open)}>
              <span aria-hidden="true">{open ? "Close" : "Lift"}</span>
            </button>
          </div>
          <p className="small">{phase !== "ready" ? "It is broken" : open ? "Now pull it down" : "Sabotage"}</p>
        </div>

        <div className={css.slip} role="status">
          {phase === "ready" && <p className="small">Lift the cover, then pull the lever. The code that shuts the valve is the real one; the bad replies are planted.</p>}
          {phase === "breaking" && (
            <p className="small">
              <span aria-hidden="true">
                <span className="mono">{sinceBreak}</span> {sinceBreak === 1 ? "reply" : "replies"} since it broke. Still open.
              </span>
            </p>
          )}
          {phase === "stopped" && (
            <div className={css.done}>
              <span className="stamp">SHUT AFTER {drill.after} REPLIES</span>
              <p>
                The rule that did it: “{drill.why}.” Every call goes to the original model again, and only a new approval opens this valve.
              </p>
              <button className={css.again} onClick={reset}>
                Mend it
              </button>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
