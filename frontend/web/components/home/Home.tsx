"use client";
import Link from "next/link";
import { useEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode, type RefObject } from "react";
import drill from "@/data/drill.json";
import lesson from "@/data/lesson.json";
import proof from "@/data/proof.json";
import recorded from "@/data/runs.json";
import { changed } from "@/lib/home";
import { RULE, told, type Answer } from "@/lib/proof";
import { needed, type Case } from "@/lib/lesson";
import { count } from "@/lib/format";
import css from "./home.module.css";
import { low, upright } from "@/lib/room";
import type { Stage } from "../stage";
import { calm, useStage, World } from "../useStage";
import { GROUND, pose, type Chapter } from "./poses";
import { Task } from "./Task";
import { Through } from "../Through";
import type { Bar } from "../passmark/bar";
import { PassMark } from "../passmark/PassMark";
import { pit } from "../passmark/pit";

/** One call as it was recorded, and the lesson: a word that leans on what came before, put into full words. */
const CALL = recorded.lesson;
type On = { stage: RefObject<Stage<Chapter> | null>; active: boolean };

export function Home() {
  const { root, stage, chapter, scene, world } = useStage<Chapter>({ pose, ground: GROUND }, "you", true);
  const on = (c: Chapter): On => ({ stage, active: chapter === c && scene === "ready" });
  return (
    <div className={css.home} ref={root}>
      <noscript><style>{`html .${css.you} :is(h1, .${css.intro}) { visibility: visible !important; }`}</style></noscript>
      <World {...world} />
      <div className={css.titles} aria-hidden="true" data-scene={scene ?? undefined}>
        <p data-for="bead">This is one million numbers.</p>
        <p data-for="you">This is 2,274 million. It’s you.</p>
        <p data-for="teacher">And that is your teacher.</p>
      </div>

      <section data-chapter="you" className={css.you}>
        <div data-held>
          <h1><span data-words>You are the</span> <span data-words>small one.</span></h1>
          <div className={css.intro} data-words>
            <p>Distill teaches a small AI model one job that a giant does today, and makes it prove itself before it may answer. Go through it yourself. It takes two minutes.</p>
            <p className={css.actions}>
              <a className="button" href="#watch">Start learning</a>
              <a className="button quiet" href="#broken">Just break me</a>
            </p>
          </div>
        </div>
      </section>
      <Watch {...on("watch")} />
      <Copy {...on("copy")} />
      <Exam {...on("exam")} />
      <Hundred {...on("hundred")} />
      <Broken {...on("broken")} />
      <section data-chapter="end" id="end" className={css.end}>
        <div data-held><div className={css.words} data-words>
        <h2><span>That was</span> <span>Distill.</span></h2>
        <p className={css.plain}>
          It does to a real model what you just went through: copy one job, sit an exam whose pass mark was fixed first, take one question in a hundred, and get sent off when its answers break. {told((proof.cards as { answer: Answer }[]).map((c) => c.answer))}
        </p>
        <p className={css.actions}>
          <a className="button" href="https://github.com/cs-gitrp/distill">See the code</a>
          <Link className="button quiet" href="/proof/">The real exam</Link>
          <Link className="button quiet" href="/logbook/">The logbook</Link>
        </p>
        </div></div>
      </section>
    </div>
  );
}

/** What the giant says: always the widest letters on the page, and every sentence on a line of its own. Short ones are
 *  set as large as their line allows; `huge` is one word for the whole width of the window. */
function Giant({ children, huge }: { children: string; huge?: boolean }) {
  const lines = children.split(/(?<=[.?]) /);
  const n = huge ? children.length : Math.max(...lines.map((l) => l.length));
  return (
    <h2 className={huge ? css.huge : css.giant} data-short={n < 17 || undefined} style={{ "--n": n } as CSSProperties} aria-live="polite">
      {huge ? <Through>{children}</Through> : lines.map((l, i) => <span key={i}>{l} </span>)}
    </h2>
  );
}

/** A chapter that stays on screen while it is played. */
function Beat({ name, beside, children }: { name: Chapter; beside?: ReactNode; children: ReactNode }) {
  return (
    <section data-chapter={name} id={name}>
      <div data-held>
        <div className={css.words} data-words>{children}</div>
        {beside}
      </div>
    </section>
  );
}
const Next = ({ to, children }: { to: Chapter; children: ReactNode }) => <a className="button" href={`#${to}`}>{children}</a>;

function Watch({ stage, active }: On) {
  const [step, set] = useState<"asked" | "thinking" | "said">("asked");
  const begun = useRef(false);
  useEffect(() => {
    if (!active || begun.current) return;
    begun.current = true;
    if (calm()) return set("said");
    const id = setTimeout(() => {
      stage.current?.handUp(CALL.asked, () => {
        set("thinking");
        setTimeout(() => set("said"), 2600);
      });
    }, 500);
    return () => clearTimeout(id);
  }, [active, stage]);
  const { gone, fresh } = changed(CALL);
  const [asked, said] = [CALL.asked, CALL.said].map((line) => line.split(/\s+/)) as [string[], string[]];
  return (
    <Beat name="watch">
      <Giant huge>{step === "asked" ? "Watch me first." : step === "thinking" ? "Hmm." : "There."}</Giant>
      <div className={css.said} data-step={step}>
        <p className={`${css.old} ${css.message}`}>
          {asked.slice(0, gone[0]).join(" ")} <span className={css.hole}>{asked[gone[0]!]}</span> {asked.slice(gone[0]! + 1).join(" ")}
        </p>
        <p className={css.new} aria-hidden={step !== "said"}>
          {said.slice(0, fresh[0]).join(" ")} <span data-new="">{said.slice(fresh[0], fresh.at(-1)! + 1).join(" ")}</span> {said.slice(fresh.at(-1)! + 1).join(" ")}
        </p>
        <p className={css.plain}>
          A real call, picked because it’s easy to follow. The giant was handed {count(CALL.in)} tokens and wrote {count(CALL.out)}, to say what one word means. A token is a piece of a word. An agent does this all day.
        </p>
        <p className={css.actions}><Next to="copy">I could do that</Next></p>
      </div>
    </Beat>
  );
}

const PRAISE = ["Yes.", "Again, yes.", "You learn fast."];
const REFUSED = ["Not that one.", "Nor that one."];
function Copy({ stage, active }: On) {
  const all = lesson.copy as unknown as Case[];
  const [at, set] = useState(0);
  const [line, say] = useState("Now you. What do they mean?");
  const done = at >= all.length;
  /** Nobody has moved for a while. It doesn't do it for them: it looks at the right words. */
  const stuck = (words: HTMLElement) => {
    const r = words.getBoundingClientRect();
    stage.current?.lookAt(r.left + r.width / 2, r.top + r.height / 2, 60);
    say("Psst. That one.");
  };
  const answered = (right: boolean) => {
    const s = stage.current;
    s?.lookAt(0, 0, 0);
    if (!right) {
      say((was) => (was === REFUSED[0] ? REFUSED[1]! : REFUSED[0]!));
      if (s) {
        s.small.no = 0.7;
        s.big.shut = 1;
      }
      return;
    }
    say(PRAISE[at]!);
    if (s) {
      s.small.learnt = ((at + 1) / all.length) * 0.9;
      s.small.jump(1.3);
      s.small.glad = 1.4;
      s.small.body.poke(s.small.body.x, s.small.body.top + 20, 1.2);
      s.big.squash.speed += 0.3;
      s.redraw();
    }
    setTimeout(() => {
      set(at + 1);
      say(at + 1 < all.length ? "And this one?" : "You have my trick.");
    }, 1500);
  };
  return (
    <Beat name="copy">
      <Giant>{line}</Giant>
      {done ? (
        <div className={css.after}>
          <p className={css.plain}>You copied three answers. A real small model copies thousands of them, after the names, phone numbers and ID numbers we can find are swapped for made-up ones. That turned you orange. It doesn’t prove you’re any good.</p>
          <p className={css.actions}><Next to="exam">Then test me</Next></p>
        </div>
      ) : (
        <>
          <Task key={at} c={all[at]!} onStuck={active ? stuck : undefined} onPick={answered} />
          {at === 0 && <p className={css.how}>Tap the words that belong in the hole.</p>}
        </>
      )}
    </Beat>
  );
}

/** How many points worse than the giant it may be: `RULE` of the real exam. */
const MARGIN = RULE.margin * 100;
function Exam({ stage, active }: On) {
  const all = lesson.exam as unknown as Case[];
  const [at, set] = useState(-1);
  const [marks, setMarks] = useState<boolean[]>([]); // by question
  const [line, say] = useState("First the bar. Then you jump.");
  const over = at >= all.length;
  const bar = useRef<Bar | null>(null);
  const score = marks.filter(Boolean).length;
  const missed = marks.filter((right, i) => !right && !all[i]!.teacher_fails).length;
  const answered = (right: boolean) => {
    const s = stage.current;
    const no = missed > 0 || (!right && !all[at]!.teacher_fails);
    setMarks((m) => Object.assign([...m], { [at]: m[at] ?? right }));
    say(all[at]!.teacher_fails ? "Honestly? I miss that one." : "Noted.");
    if (s) right ? s.small.jump(0.5) : (s.small.no = 0.7);
    setTimeout(() => {
      set(at + 1);
      say(at + 1 < all.length ? "Next." : no ? "That’s a no." : "I can’t tell yet.");
      if (at + 1 === all.length) setTimeout(() => jump(no), 500);
    }, all[at]!.teacher_fails ? 2300 : 1100);
  };
  /** Then you jump: against the bar, or only just up to it, which settles nothing. Its words stay in sight. */
  const jump = (no: boolean) => {
    const [s, b] = [stage.current, bar.current];
    if (!s || !b) return;
    const p = pit(s.room(), MARGIN);
    if (!calm()) {
      const up = s.small.leap(p.stand - p.y - p.thick * (no ? 0.42 : 0.5)) / 2;
      setTimeout(() => {
        b.hit(p.x, no ? -420 : -110);
        s.small.shut = no ? 1 : 0;
      }, up * 1000 - 30);
    }
    if (!no) return;
    s.big.no = 0.9;
    s.small.mood.lid = 0.45;
    s.redraw();
  };
  const again = () => {
    setMarks([]);
    set(0);
    say("Once more, then.");
    wake();
  };
  const wake = () => {
    const s = stage.current;
    if (!s) return;
    s.small.mood.lid = 0;
    s.redraw();
  };
  useEffect(() => (active ? wake : undefined), [active]);
  return (
    <Beat name="exam" beside={<PassMark stage={stage} active={active} margin={MARGIN} sockets={all.map((_, i) => (marks[i] === undefined ? null : marks[i] ? "yes" : "no"))} arrives bar={bar} onPull={() => { if (stage.current) stage.current.big.no = 0.8; if (at < 0 || over) say("No. It stays."); }} />}>
      <Giant>{line}</Giant>
      {at < 0 && (
        <div className={css.after}>
          <p className={css.plain}>It is written down and sealed before anyone answers, so nobody can lower it later. A point is one right answer in a hundred. Five questions you haven’t seen. Four of them nobody may miss.</p>
          <p className={css.actions}><button className="button" onClick={() => { set(0); say("One try each. No help."); }}>Start the exam</button></p>
        </div>
      )}
      {at >= 0 && !over && <Task key={at} c={all[at]!} once onPick={answered} />}
      {over && (
        <div className={css.after}>
          <p className={css.score}><b>{score}</b> of {all.length}</p>
          <p className={css.plain}>
            {missed > 0
              ? `Four of these are questions nobody may miss, and you missed ${missed === 1 ? "one of them" : missed === 4 ? "all of them" : `${missed} of them`}. One is enough: the giant keeps the job, however well the rest went.`
              : `The giant gets one of these wrong itself, when it has to write the whole question. Still, five answers could be luck. To show you’re within 3 points takes hundreds, ${needed()} even if the two of you disagree on only one in twenty. So the honest answer is “can’t tell”, and you wouldn’t get the job.`}
          </p>
          <p className={css.actions}>
            {missed > 0 && <button className="button" onClick={again}>Sit it again</button>}
            <a className={missed > 0 ? "button quiet" : "button"} href="#hundred">Pretend I {missed > 0 ? "passed" : `sat all ${needed()}`}</a>
          </p>
        </div>
      )}
    </Beat>
  );
}

/** How the questions are shared out at each step, and how many fall before the next one. */
const STEPS = [
  { share: 1, falls: 100, every: 0.055, line: "You get one in a hundred." },
  { share: 5, falls: 60, every: 0.1, line: "Five. Don’t get used to it." },
  { share: 25, falls: 28, every: 0.24, line: "A quarter. Fine." },
  { share: 50, falls: 18, every: 0.36, line: "Half. I might sit down." },
  { share: 100, falls: 12, every: 0.6, line: "All yours. Wake me if it hurts." },
];

function Hundred({ stage, active }: On) {
  const [step, setStep] = useState(0);
  const [tally, setTally] = useState({ caught: 0, missed: 0 });
  const [over, setOver] = useState(false);
  const [still, setStill] = useState(false);
  useEffect(() => setStill(calm()), []);
  useEffect(() => {
    const s = stage.current;
    if (!active || !s || calm()) return;
    s.small.learnt = 0.9;
    s.small.body.learnt = Math.max(s.small.body.learnt, 0.7);
    let [i, n, wait, pause] = [0, 0, 0.8, 0];
    let ended = false;
    let hand = -99; // when somebody last steered
    let to = 0;
    const mine = new Set<{ x: number; at: number }>();
    const home = () => s.small.body.x - s.small.aside;
    const steer = (x: number) => {
      hand = performance.now();
      to = x - home();
    };
    const off = new AbortController();
    addEventListener("pointermove", (e) => steer(e.clientX), { signal: off.signal, passive: true });
    addEventListener("keydown", (e) => {
      const way = e.key === "ArrowLeft" ? -1 : e.key === "ArrowRight" ? 1 : 0;
      if (way) steer(home() + s.small.aside + way * s.small.body.r * 1.2);
    }, { signal: off.signal });
    s.acts.hundred = (dt) => {
      const r = s.small.body.r;
      // in a low window the words have the left half
      const [lo, hi] = upright(innerWidth, innerHeight) ? [r, innerWidth * 0.6] : low(innerWidth, innerHeight) ? [innerWidth * 0.5 + r, innerWidth * 0.5 + r * 3] : [r * 1.1, innerWidth * 0.56];
      if (performance.now() - hand > 3500) {
        const next = [...mine].sort((a, b) => a.at - b.at)[0];
        if (next) to = next.x - home();
      }
      to = Math.min(hi - home(), Math.max(lo - home(), to));
      const before = s.small.aside;
      s.small.aside += (to - before) * (1 - Math.exp(-dt * 11));
      s.small.body.lean = Math.max(-0.14, Math.min(0.14, (s.small.aside - before) / r));
      s.big.mood.lid = i * 0.16;
      if (ended) return;
      if ((pause -= dt) > 0 || (wait -= dt) > 0) return;
      const now = STEPS[i]!;
      wait = now.every;
      n++;
      const forMe = Math.floor((n * now.share) / 100) > Math.floor(((n - 1) * now.share) / 100);
      if (!forMe) s.drop(now.share < 25 ? "?" : (recorded.falling[n % recorded.falling.length]!), s.big, now.share < 25 ? "dot" : "", undefined, undefined, 0.8);
      else {
        const q = { x: lo + Math.random() * (hi - lo), at: performance.now() };
        mine.add(q);
        s.lookAt(q.x, 0, 0.8);
        s.toss(recorded.falling[(n * 7) % recorded.falling.length]!, q.x, "small", now.share === 1 ? 1.5 : 1.25, (got) => {
          mine.delete(q);
          setTally((t) => (got ? { ...t, caught: t.caught + 1 } : { ...t, missed: t.missed + 1 }));
          if (got) s.small.squash.speed += 0.6;
          else {
            s.big.shut = 1;
            s.big.squash.speed += 0.5;
          }
        });
      }
      if (n < now.falls) return;
      [n, pause] = [0, 1.7];
      if (i + 1 < STEPS.length) setStep(++i);
      else {
        ended = true;
        setTimeout(() => setOver(true), 1600);
      }
    };
    return () => {
      off.abort();
      delete s.acts.hundred;
      s.small.aside = 0;
      s.big.mood.lid = 0;
      setStep(0);
      setTally({ caught: 0, missed: 0 });
      setOver(false);
    };
  }, [active, stage]);
  const now = STEPS[step]!;
  return (
    <Beat name="hundred">
      <Giant>{over ? "I’ll be asleep." : now.line}</Giant>
      <div className={css.game}>
        <p className={css.share}><b style={{ fontStretch: `${60 + now.share * 0.9}%` }}>{now.share}%</b> <i className="piece">yours</i></p>
        {still ? <p className={css.tally}>Then 5, then 25, then half, then all of them.</p> : <p className={css.tally}>
          {tally.caught + tally.missed === 0 ? "Move to catch the orange ones." : `${tally.caught} answered.`}
          {tally.missed > 0 && ` ${tally.missed} missed: the giant took ${tally.missed === 1 ? "it" : "those"}, nobody noticed.`}
        </p>}
        <p className={css.small}>On a live app each step has to hold for 200 answers and ten minutes before the next one opens.</p>
        {(over || still) && <p className={css.actions}><Next to="broken">What if I break?</Next></p>}
      </div>
    </Beat>
  );
}

const HOW = ["1 in 20", "1 in 10", "1 in 5"];
const FAINT = drill.weak.drills.find((d) => d.broken === 0.01)!;
/** Plays one drill, answer by answer: the real rollback code, fed with answers drawn at random. */
function Broken({ stage, active }: On) {
  const [which, pick] = useState(1);
  const [seen, setSeen] = useState(drill.good_first);
  const [running, run] = useState(false);
  const d = drill.drills[which]!;
  const over = seen >= d.replies.length;

  useEffect(() => {
    const s = stage.current;
    if (!s) return;
    if (active) {
      s.small.body.learnt = s.small.learnt = 0.9;
      s.redraw();
    }
    return () => {
      Object.assign(s.small.mood, { dizzy: 0, lid: 0, tilt: 0 });
      s.small.aside = 0;
      s.big.mood.lid = 0;
    };
  }, [active, stage]);
  useEffect(() => {
    if (!running) return;
    const s = stage.current;
    if (calm() || !s) {
      setSeen(d.replies.length);
      run(false);
      if (s) {
        Object.assign(s.small.mood, { lid: 0.42, tilt: 0.35 });
        s.small.learnt = 0.12;
        s.redraw();
      }
      return;
    }
    let n = drill.good_first;
    s.small.mood.dizzy = 0.85;
    s.big.mood.lid = 0.3;
    const id = setInterval(() => {
      n = Math.min(n + 1, d.replies.length);
      setSeen(n);
      const b = s.small.body;
      if (!d.replies[n - 1]) {
        s.drop("▚▞ ▚ ▞▞▚", s.big, "bad", undefined, { x: b.x, y: b.top });
        s.small.jump(0.16);
        s.big.mood.lid = 0;
      }
      if (n < d.replies.length) return;
      run(false);
      Object.assign(s.small.mood, { dizzy: 0, lid: 0.42, tilt: 0.35 });
      s.big.squash.speed += 1.6;
      s.big.mood.tilt = -0.14;
      s.small.learnt = 0.12; // back to being nobody
    }, 48);
    return () => clearInterval(id);
  }, [running, d, stage]);

  // when it is caught the giant steps in front of it
  useEffect(() => {
    const s = stage.current;
    if (!s || !active) return;
    s.act = over ? 1 : 0;
    s.redraw();
    return () => void (s.act = 0);
  }, [over, active, stage]);

  const reset = (to = which) => {
    pick(to);
    run(false);
    setSeen(drill.good_first);
    const s = stage.current;
    if (!s) return;
    Object.assign(s.small.mood, { dizzy: 0, lid: 0, tilt: 0 });
    s.small.learnt = 0.9;
    s.big.mood.tilt = 0;
    s.small.jump(0.45);
    s.redraw();
  };
  const bad = d.replies.slice(0, seen).filter((r) => !r).length;
  return (
    <Beat name="broken">
      <Giant>{over ? "Off you go. I’ll take it." : running ? "Something’s wrong with you." : "Good models go bad."}</Giant>
      <div className={css.break} data-over={over || undefined}>
        {over ? (
          <>
            <p className={css.plain}>Caught after {d.after} answers. Every bad one was thrown away and the giant answered instead, so nobody ever saw it. In {count(d.drills)} simulated runs like this one, {d.caught === d.drills ? "every one was caught" : `${count(d.caught)} were caught`}, half of them within {d.median}.</p>
            <p className={css.small}>A fainter fault takes longer: at 1 bad answer in 100, half the runs took more than {count(Math.round(FAINT.median / 100) * 100)}, and {count(FAINT.drills - FAINT.caught)} of {count(FAINT.drills)} weren’t caught within {count(drill.weak.replies)}. An answer that reads well but is wrong shows only if it breaks one of the questions nobody may miss, which are asked again every hour.</p>
          </>
        ) : (
          <p className={css.plain}>You passed, and you’ve answered well {drill.good_first} times. Now some of your answers turn to noise. This is Distill’s real rollback code, fed with simulated answers.</p>
        )}
        <div className={css.replies} role="img" aria-label={`${seen} answers so far, ${bad} of them bad`}>
          {d.replies.slice(0, seen).map((ok, i) => <i key={i} data-bad={!ok || undefined} />)}
        </div>
        <fieldset disabled={running}>
          <legend>How many go bad?</legend>
          {HOW.map((h, i) => (
            <label key={h}><input type="radio" name="how" checked={which === i} onChange={() => reset(i)} /><span>{h}</span></label>
          ))}
        </fieldset>
        <p className={css.actions}>
          {over ? <button className="button" onClick={() => reset()}>Let me try again</button> : <button className="button hot" disabled={running} onClick={() => run(true)}>{running ? "Breaking" : "Break me"}</button>}
          {over && <a className="button quiet" href="#end">Let it sleep</a>}
        </p>
      </div>
    </Beat>
  );
}
