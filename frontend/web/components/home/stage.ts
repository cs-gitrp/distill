/** Moves the two creatures through the chapters of the home page. Scrolling sets where they should be; springs, blinks
 *  and falling questions are added on top. */
import { ball, Creature, painter, rgb, type Draw, type Pointer, type Rgb } from "@/lib/beads";

/** Millions of parameters: openai/gpt-oss-20b and Qwen/Qwen3.5-2B, from their files on Hugging Face. */
export const BIG = 20_915;
export const SMALL = 2_274;
/** One bead has one size, so the small one's radius follows from the big one's. */
export const SCALE = Math.sqrt(BIG / SMALL);

/** Where somebody is and how they look. `up` is where the eyes sit: 1 is the top of the head, -1 the chin. */
type Who = { x: number; y: number; r: number; lid: number; tilt: number; pitch: number; up: number; eye: number; gap: number; roll: number };
type Pose = { big: Who; small: Who };
export const CHAPTERS = ["you", "watch", "copy", "exam", "hundred", "broken", "end"] as const;
export type Chapter = (typeof CHAPTERS)[number];

const GROUND: Record<"light" | "dark", Record<Chapter, string>> = {
  light: { you: "#b9e4c9", watch: "#ffc6d6", copy: "#b9e4c9", exam: "#ffe08a", hundred: "#bfe0ff", broken: "#0d1440", end: "#ffc6d6" },
  dark: { you: "#0a2a20", watch: "#3a1424", copy: "#0a2a20", exam: "#33280a", hundred: "#0c2438", broken: "#04061a", end: "#3a1424" },
};

/** Phones, and tablets held upright: the same rule as in home.module.css. */
export const upright = (W: number, H: number) => W < 820 || H > W;

/** Where both stand in each chapter, for a screen of this size. The small one's radius is always `big.r / SCALE`. */
export function pose(chapter: Chapter, W: number, H: number): Pose {
  const tall = upright(W, H);
  const big = (x: number, y: number, r: number, more: Partial<Who> = {}): Who => ({ x, y, r, lid: 0.25, tilt: -0.1, pitch: 0, up: 0.62, eye: 0.13, gap: 0.2, roll: 0, ...more });
  const small = (x: number, y: number, r: number, more: Partial<Who> = {}): Who => ({ x, y, r, lid: 0.02, tilt: 0.05, pitch: 0, up: 0.34, eye: 0.21, gap: 0.27, roll: 0, ...more });
  const floor = (r: number) => H - r * 0.86;

  // bent over you: only its face hangs into the picture, and you look up from the bottom edge
  const over = (more: Partial<Who> = {}, mine: Partial<Who> = {}): Pose => {
    const chin = H * (tall ? 0.235 : 0.265);
    const r = tall ? W * 0.95 : Math.max(H * 0.95, W * 0.5);
    const eye = chin * 0.27;
    const you = r / SCALE;
    return {
      big: big(W / 2, chin - r, r, { up: (chin * 0.47) / r - 1, eye: eye / r, gap: (eye * 1.45) / r, lid: 0.16, tilt: -0.06, pitch: 0.6, ...more }),
      small: small(W / 2, H + you * (tall ? (H > 740 ? -0.25 : 0.25) : 0.28), you, { up: 0.6, ...mine }),
    };
  };
  switch (chapter) {
    case "you": {
      const r = tall ? W * 0.78 : Math.max(W * 0.4, H * 0.62);
      return tall
        ? { big: big(W * 0.29, H * 0.67 + r, r, { lid: 0.3, gap: 0.165 }), small: small(W * 0.82, floor(r / SCALE), r / SCALE) }
        : { big: big(W * 0.56, H * 0.47 + r, r, { lid: 0.3, tilt: -0.12 }), small: small(W - (r / SCALE) * 1.16, floor(r / SCALE), r / SCALE) };
    }
    case "watch":
      return over({ lid: 0.34, tilt: -0.12 }, { lid: 0 });
    case "copy":
      return over();
    case "exam":
      return over({ lid: 0.05, tilt: -0.18 }, { tilt: 0.2 });
    case "hundred":
    case "broken": {
      const r = tall ? W * 0.56 : Math.min(H * 0.6, W * 0.4);
      return { big: big(W * (tall ? 0.86 : 0.84), H * (tall ? 0.74 : 0.5) + r, r, { lid: 0.2 }), small: small(W * (tall ? 0.24 : chapter === "hundred" ? 0.3 : 0.52), floor(r / SCALE), r / SCALE) };
    }
    case "end": {
      const r = Math.min(W * (tall ? 0.62 : 0.4), H * 0.62);
      return { big: big(W * (tall ? 0.38 : 0.42), H * (tall ? 0.74 : 0.62) + r, r, { lid: 1, tilt: 0 }), small: small(W * (tall ? 0.85 : 0.74), floor(r / SCALE), r / SCALE, { lid: 1 }) };
    }
  }
}

/** Half the width of the forehead that hangs over the page, at the height of the menu: the menu has to fit on it. */
export function brow(W: number, H: number) {
  const { y, r } = pose("copy", W, H).big;
  return Math.sqrt(Math.max(0, r * r - (52 - y) ** 2)) - 18;
}

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const ease = (t: number) => t * t * (3 - 2 * t);
const blend = (a: Who, b: Who, t: number): Who =>
  Object.fromEntries((Object.keys(a) as (keyof Who)[]).map((k) => [k, mix(a[k], b[k], t)])) as Who;

/** A spring that is pushed and comes back: how flat a body is, how far it is off the floor. */
class Spring {
  at = 0;
  speed = 0;
  constructor(private stiff: number, private damp: number) {}
  step(dt: number) {
    this.speed += (-this.stiff * this.at - this.damp * this.speed) * dt;
    this.at += this.speed * dt;
  }
}

class Actor {
  squash = new Spring(260, 13);
  hop = 0;
  rise = 0;
  /** Seconds until the next blink. */
  blink = 2;
  shut = 0;
  /** Added to the pose: a mood set by the page. */
  mood = { lid: 0, tilt: 0, dizzy: 0 };
  /** How much of the job it knows; the colour follows. */
  learnt = 1;
  /** Steps aside from its place, in px: set by the game, or when it is sent off. */
  aside = 0;
  /** Seconds left of shaking its head. */
  no = 0;
  constructor(readonly body: Creature) {}

  jump(speed: number) {
    if (this.hop > 0) return;
    this.rise = speed;
    this.hop = 0.01;
    this.squash.speed -= 1.6;
  }
  step(dt: number, to: Who, time: number) {
    const b = this.body;
    if (this.hop > 0) {
      this.rise -= 3400 * dt;
      this.hop += this.rise * dt;
      if (this.hop <= 0) {
        this.hop = 0;
        this.squash.speed += Math.min(4.2, -this.rise / 260);
      }
    }
    this.squash.step(dt);
    this.blink -= dt;
    if (this.blink < 0) {
      this.shut = 1;
      this.blink = 2.4 + Math.random() * 3.6;
    }
    this.shut = Math.max(0, this.shut - dt * 6);
    const s = Math.max(-0.16, Math.min(0.3, this.squash.at));
    const wink = this.shut > 0 ? Math.sin(this.shut * Math.PI) : 0;
    this.no = Math.max(0, this.no - dt);
    const x = to.x + this.aside + Math.sin(this.no * 34) * to.r * 0.05 * Math.min(1, this.no * 3);
    Object.assign(b, { x, r: to.r, squash: s, y: to.y - this.hop + to.r * s * 0.9 });
    b.lid = Math.min(1, Math.max(wink, to.lid + this.mood.lid));
    b.tilt = to.tilt + this.mood.tilt;
    b.face = { size: to.eye, gap: to.gap, up: to.up };
    b.roll = to.roll;
    b.learnt += (this.learnt - b.learnt) * (1 - Math.exp(-dt * 3));
    b.pitch = 0.9 + to.pitch;
    b.yaw = Math.sin(time * 0.3) * 0.06;
    b.breath = Math.sin(time * (b.beads === BIG ? 1.5 : 2.7));
    b.lean = this.mood.dizzy * Math.sin(time * 7) * 0.09;
  }
}

/** A question on its way: a pill of text that falls on somebody's head and is gone. */
type Falling = { el: HTMLElement; to: Actor; x: number; y: number; vx: number; vy: number; turn: number; done?: (caught: boolean) => void; loose?: boolean };

/** The steps of the opening film; "ready" is when the page takes over. */
export type Scene = "bead" | "you" | "teacher" | "ready";
export type StageOptions = { still: boolean; film: boolean; onChapter: (c: Chapter) => void; onScene: (s: Scene) => void };

/** Length of the opening film in seconds. */
const FILM = 7;
/** Width of a bead of the small one, as a share of its radius. */
const BEAD = Math.sqrt(14.51 / SMALL) * 1.17;
/** The bead nearest to the viewer, where the film starts: the same turn as in the shader. */
const FRONT = (() => {
  const all = ball(SMALL);
  const [s, c] = [Math.sin(0.9), Math.cos(0.9)];
  let [x, y, front] = [0, 0, -1];
  for (let i = 0; i < all.length; i += 4) {
    const z = -all[i + 1]! * s + all[i + 2]! * c;
    if (z > front) [x, y, front] = [all[i]!, all[i + 1]! * c + all[i + 2]! * s, z];
  }
  return { x, y };
})();

export class Stage {
  readonly big = new Actor(new Creature(BIG, ["#101a8f", "#2f45ff", "#8fa2ff", "#ffffff"].map(rgb), { size: 0.13, gap: 0.2, up: 0.62 }));
  readonly small = new Actor(new Creature(SMALL, ["#c22a00", "#ff5a1f", "#ffb48a", "#fff2c9"].map(rgb), { size: 0.21, gap: 0.27, up: 0.34 }));
  chapter: Chapter = "you";
  scene: Scene | null = null;
  /** Called on every frame while its chapter is on screen. */
  acts: Partial<Record<Chapter, (dt: number, time: number) => void>> = {};
  private draw: Draw;
  private sections: { name: Chapter; el: HTMLElement }[];
  private pointer: Pointer & { seen: number } = { x: 0, y: 0, on: 0, seen: -99 };
  private look: { x: number; y: number; until: number } | null = null;
  private falling = new Set<Falling>();
  private ground: Rgb;
  private time = 0;
  private last = 0;
  private frame = 0;
  /** Seconds into the film, and how much of it is still on screen: 1 is all, 0 is only the page. */
  private reel = 0;
  private film = 0;
  private stop = new AbortController();

  constructor(private canvas: HTMLCanvasElement, private air: HTMLElement, root: HTMLElement, private options: StageOptions) {
    this.draw = painter(canvas);
    this.sections = [...root.querySelectorAll<HTMLElement>("[data-chapter]")].map((el) => ({ name: el.dataset.chapter as Chapter, el }));
    this.ground = rgb(this.groundOf("you"));
    const on = { signal: this.stop.signal, passive: true } as const;
    addEventListener("pointermove", (e) => Object.assign(this.pointer, { x: e.clientX, y: e.clientY, seen: this.time }), on);
    addEventListener("pointerdown", (e) => this.touch(e), on);
    addEventListener("visibilitychange", () => (this.last = 0), on);
    this.small.learnt = this.small.body.learnt = 0;
    if (options.still) {
      this.show("ready");
      const again = () => this.once();
      addEventListener("scroll", again, on);
      addEventListener("resize", again, on);
      new MutationObserver(again).observe(document.documentElement, { attributeFilter: ["data-theme"] });
      this.once();
    } else {
      if (options.film && scrollY < innerHeight * 0.3) {
        this.film = 1;
        this.big.body.grow = this.big.body.eyes = this.small.body.eyes = 0;
        for (const e of ["wheel", "touchmove", "keydown", "pointerdown"]) addEventListener(e, () => this.skip(), on);
      } else this.show("ready");
      this.frame = requestAnimationFrame(this.tick);
    }
  }
  close() {
    cancelAnimationFrame(this.frame);
    this.stop.abort();
    for (const f of this.falling) f.el.remove();
  }

  private show(s: Scene) {
    if (this.scene !== s) this.options.onScene((this.scene = s));
  }
  skip() {
    this.reel = Math.max(this.reel, FILM);
  }

  /** Both look here for a while, unless a mouse is moving. */
  lookAt(x: number, y: number, seconds = 1.2) {
    this.look = { x, y, until: this.time + seconds };
  }

  /** Drops a question on somebody. `from` is where it starts; without it, above the screen. */
  drop(text: string, to: Actor, look = "", done?: (caught: boolean) => void, from?: { x: number; y: number }, spread = 0.7) {
    if (this.options.still || this.falling.size > 40) return;
    const el = document.createElement("span");
    el.textContent = text;
    el.dataset.pill = look;
    this.air.append(el);
    const b = to.body;
    const aim = b.x + (Math.random() - 0.5) * b.r * spread;
    const f: Falling = { el, to, x: aim, y: -60, vx: 0, vy: 120, turn: (Math.random() - 0.5) * 24, done };
    if (from) {
      const T = 0.75; // seconds in the air, on an arc that ends on the head
      Object.assign(f, from, { vx: (aim - from.x) / T, vy: (b.top + b.r * 0.1 - from.y) / T - 0.5 * 2600 * T });
    }
    this.falling.add(f);
  }

  /** Lets a question fall at a place of its own. Whoever it was for has to be there. */
  toss(text: string, x: number, to: Actor, look: string, speed: number, done: (caught: boolean) => void) {
    this.drop(text, to, look, done, undefined);
    const f = [...this.falling].at(-1);
    if (f) Object.assign(f, { x, vy: speed, loose: true });
  }

  /** Hands a question up to the face that hangs over the page. */
  handUp(text: string, done: () => void) {
    if (this.options.still) return done();
    const el = document.createElement("span");
    el.textContent = text;
    el.dataset.pill = "first";
    this.air.append(el);
    const [W, H] = [innerWidth, innerHeight];
    const chin = this.big.body.y + this.big.body.r;
    const at = (y: number, turn: number) => `translate(${W / 2}px, ${y}px) translate(-50%, -50%) rotate(${turn}deg)`;
    this.lookAt(W / 2, H * 0.6, 0.9);
    this.small.jump(900);
    const up = el.animate([{ transform: at(H * 0.86, 8), scale: "0.4" }, { transform: at(H * 0.5, -5), scale: "1", offset: 0.55 }, { transform: at(chin - 10, 2), scale: "0.5" }], { duration: 1150, easing: "cubic-bezier(.3,.1,.3,1)" });
    up.onfinish = () => {
      el.remove();
      this.big.body.poke(W / 2, chin - 12, 1.3);
      this.big.squash.speed += 0.5;
      done();
    };
  }

  private groundOf(c: Chapter) {
    return GROUND[document.documentElement.dataset.theme === "dark" ? "dark" : "light"][c];
  }
  private touch(e: PointerEvent) {
    if ((e.target as Element).closest?.("a,button,input,label,[role=button]")) return;
    for (const a of [this.small, this.big]) {
      const b = a.body;
      if (Math.hypot((e.clientX - b.x) / 1.15, e.clientY - b.y) > b.r) continue;
      b.poke(e.clientX, e.clientY, 1.2);
      a.squash.speed += a === this.big ? 0.9 : 2;
      a.shut = 1;
      if (a === this.small) a.jump(700);
      return;
    }
  }

  /** The chapter in the middle of the screen, and the pose between it and its neighbour. */
  private place(): Pose {
    const [W, H] = [innerWidth, innerHeight];
    const mid = H / 2;
    const at = this.sections.map((s) => ({ ...s, box: s.el.getBoundingClientRect() }));
    let i = at.findIndex((s) => s.box.bottom > mid);
    if (i < 0) i = at.length - 1;
    const now = at[i]!;
    if (now.name !== this.chapter) this.options.onChapter((this.chapter = now.name));
    // hold the pose while a chapter is read, move during the last and first 45% of a screen
    const room = H * 0.45;
    const after = now.box.bottom - mid;
    const before = mid - now.box.top;
    const here = pose(now.name, W, H);
    const other = after < room ? at[i + 1] : before < room ? at[i - 1] : undefined;
    if (!other) return here;
    const t = ease(0.5 - 0.5 * (Math.min(after, before) / room));
    const there = pose(other.name, W, H);
    return { big: blend(here.big, there.big, t), small: blend(here.small, there.small, t) };
  }

  /** With reduced motion nothing is drawn by itself: call this after changing somebody. */
  redraw() {
    if (this.options.still) this.once();
  }
  private once() {
    const p = this.place();
    for (const [a, to] of [[this.big, p.big], [this.small, p.small]] as const) {
      a.no = 0;
      a.step(0, to, 0);
      a.body.learnt = a.learnt;
      a.body.age(9); // no dents left
      a.body.gaze = a === this.big ? [0.5, 0.3] : [-0.6, -0.4];
    }
    this.draw(0, [this.big.body, this.small.body], { x: 0, y: 0, on: 0 }, rgb(this.groundOf(this.chapter)));
  }

  private tick = (now: number) => {
    this.frame = requestAnimationFrame(this.tick);
    const dt = this.last ? Math.min(0.04, (now - this.last) / 1000) : 0.016;
    this.last = now;
    if (document.hidden) return;
    this.time += dt;
    const p = this.filmed(dt, this.place());
    this.big.step(dt, p.big, this.time);
    this.small.step(dt, p.small, this.time + 1);
    this.fall(dt);
    this.gaze(dt);
    this.acts[this.chapter]?.(dt, this.time);
    const to = rgb(this.groundOf(this.chapter));
    const k = 1 - Math.exp(-dt * 9);
    this.ground = this.ground.map((v, i) => mix(v, to[i]!, k)) as Rgb;
    const idle = this.time - this.pointer.seen;
    this.pointer.on = mix(this.pointer.on, idle < 1.5 ? 1 : 0, 0.1);
    for (const a of [this.big, this.small]) a.body.age(dt);
    this.draw(this.time, [this.big.body, this.small.body], this.pointer, this.ground);
  };

  /**
   * The film. It starts on a single bead that fills the screen, pulls back until all 2,274 of them are somebody, and
   * pulls back again until the wall behind turns out to have eyes.
   */
  private filmed(dt: number, p: Pose): Pose {
    if (this.film <= 0) return p;
    this.reel += dt;
    const t = this.reel;
    const [W, H] = [innerWidth, innerHeight];
    this.show(t < 2.1 ? "bead" : t < 4.7 ? "you" : t < FILM ? "teacher" : "ready");
    if (t >= FILM) this.film = Math.max(0, this.film - dt / 1.1);
    const { big, small } = this;
    // the size goes down by the same share every moment, which looks like a camera moving away at one speed
    const finest = 1000 / Math.min(devicePixelRatio || 1, 1.5); // the largest point a graphics card draws
    const near = Math.min(Math.max(W * 0.5, H * 0.96), finest) / BEAD;
    const far = Math.min(W * 0.3, H * 0.27);
    const out = ease(clamp((t - 0.7) / 2.3));
    const r = near * (far / near) ** out;
    const teacher = back(clamp((t - 4.5) / 1.1));
    small.body.eyes = back(clamp((t - 2.7) / 0.3));
    big.body.grow = t >= FILM ? 1 : clamp((t - 4.1) / 1.2);
    big.body.eyes = t >= FILM ? Math.max(big.body.eyes, 1 - this.film) : back(clamp((t - 5.5) / 0.35));
    const y = H * mix(0.5, 0.62, clamp((t - 2) / 1.6));
    const R = far * SCALE;
    const scene: Pose = {
      small: { ...p.small, x: W / 2 - FRONT.x * r * (1 - out), y: y - FRONT.y * r * (1 - out) - 0.06 * H * (1 - out), r, lid: 0, tilt: 0 },
      big: { ...p.big, x: W / 2, y: H * 0.1 + R + (1 - teacher) * H * 0.5, r: R, up: 0.8, lid: 0.3 },
    };
    const k = ease(1 - this.film);
    return { big: blend(scene.big, p.big, k), small: blend(scene.small, p.small, k) };
  }

  private fall(dt: number) {
    for (const f of this.falling) {
      const b = f.to.body;
      f.vy += 2600 * dt;
      f.x += f.vx * dt;
      f.y += f.vy * dt;
      const off = Math.min(1, Math.abs(f.x - b.x) / (b.r * 1.1));
      const floor = b.y - Math.sqrt(1 - off * off) * b.r * (1 - b.squash);
      const hit = f.vy > 0 && f.y > floor - 8 && !(f.loose && off >= 1);
      f.el.style.transform = `translate(${f.x}px, ${f.y}px) translate(-50%, -100%) rotate(${f.turn}deg)`;
      if (!hit && f.y < innerHeight + 200) continue;
      this.falling.delete(f);
      const gone = f.el.animate([{ scale: "1", opacity: 1 }, { scale: "1.15 0.7", opacity: 1, offset: 0.35 }, { scale: "0.1", opacity: 0 }], { duration: 260, easing: "ease-in" });
      gone.onfinish = () => f.el.remove();
      if (hit) {
        const light = f.el.dataset.pill === "dot" ? 0.3 : 1;
        b.poke(f.x, floor + 10, light * (b.beads === BIG ? 1 : 0.7));
        f.to.squash.speed += light * (b.beads === BIG ? 0.35 : 1.3);
      }
      f.done?.(hit);
    }
  }

  private gaze(dt: number) {
    const mouse = this.time - this.pointer.seen < 3;
    const look = this.look && this.look.until > this.time ? this.look : null;
    let lowest: Falling | null = null;
    for (const f of this.falling) if (!lowest || f.y > lowest.y) lowest = f;
    for (const a of [this.big, this.small]) {
      const b = a.body;
      const other = a === this.big ? this.small.body : this.big.body;
      const to = mouse ? this.pointer : (look ?? lowest ?? { x: other.x, y: other.y - other.r * 0.5 });
      const dx = to.x - b.x;
      const dy = to.y - (b.y - b.r * b.face.up);
      const d = Math.hypot(dx, dy) || 1;
      const reach = Math.min(1, d / 160);
      const k = 1 - Math.exp(-dt * 8);
      b.gaze = [mix(b.gaze[0], (dx / d) * reach, k), mix(b.gaze[1], (dy / d) * reach, k)];
      if (a.mood.dizzy > 0) b.gaze = [Math.cos(this.time * 9) * a.mood.dizzy, Math.sin(this.time * 9) * a.mood.dizzy];
    }
  }
}

const clamp = (t: number) => Math.min(1, Math.max(0, t));
/** Goes a little past the end and comes back. */
const back = (t: number) => (t <= 0 ? 0 : 1 + 2.7 * (t - 1) ** 3 + 1.7 * (t - 1) ** 2);
