/** Moves the two creatures through the chapters of a page. Scrolling sets where they should be; springs, blinks and
 *  falling questions are added on top. */
import { ball, Creature, girth, painter, rgb, type Draw, type Pointer, type Rgb, type Thing } from "@/lib/beads";
import { plain } from "@/lib/flat";
import { Room, touches, type Box } from "@/lib/room";

/** Millions of parameters: openai/gpt-oss-20b and Qwen/Qwen3.5-0.8B, the one that sits the exam (ADR-0025), from their
 *  files on Hugging Face. */
export const BIG = 20_915;
export const SMALL = 873;
/** One bead has one size, so the small one's radius follows from the big one's. */
export const SCALE = Math.sqrt(BIG / SMALL);

/** Where somebody is and how they look. `up` is where the eyes sit: 1 is the top of the head, -1 the chin. `turn` is where
 *  the face points, below zero to the left. `air` is 1 for somebody who doesn't stand on the ground. */
export type Who = { x: number; y: number; r: number; lid: number; tilt: number; pitch: number; up: number; eye: number; gap: number; roll: number; turn: number; air: number };
/** `nearer` is set where the giant stands in front of the small one; `roof` is something overhead that a jump stops at. */
export type Pose = { big: Who; small: Who; nearer?: boolean; roof?: number };
/** From one pose to another, `t` of the way. */
export const between = (a: Pose, b: Pose, t: number): Pose => (t <= 0 ? a : t >= 1 ? b : { big: blend(a.big, b.big, t), small: blend(a.small, b.small, t), nearer: t < 0.5 ? a.nearer : b.nearer });
/** Fills in what a pose leaves out: how each of the two looks when nothing is said about it. */
export const big = (x: number, y: number, r: number, more: Partial<Who> = {}): Who => ({ x, y, r, lid: 0.25, tilt: -0.1, pitch: 0, up: 0.62, eye: 0.13, gap: 0.2, roll: 0, turn: 0, air: 0, ...more });
export const small = (x: number, y: number, r: number, more: Partial<Who> = {}): Who => ({ x, y, r, lid: 0.02, tilt: 0.05, pitch: 0, up: 0.36, eye: 0.225, gap: 0.29, roll: 0, turn: 0, air: 0, ...more });

/** The right half of a low window: how large the giant can be with the small one standing whole beside or under it. */
export function right({ W, H }: Room) {
  const r = Math.min(W * 0.3, H * 0.85);
  const you = r / SCALE;
  return { r, you, x: W - r * 0.52, me: W * 0.52 + you, floor: H - you * 0.86 };
}

/** Both in the right half of a low window, whole. */
export function halves(m: Room, lid = 0.2, mine = 0): Pose {
  const s = right(m);
  return { big: big(s.x, m.H * 0.36 + s.r, s.r, { lid, tilt: lid === 1 ? 0 : -0.12 }), small: small(s.me, s.floor, s.you, { lid: mine }) };
}
/** Where somebody's eyes are, with a little air around them. */
export function eyes(b: Who): Box {
  const aside = Math.sin(b.turn) * Math.sqrt(1 - b.up * b.up) * 0.86;
  const [mid, wide, y] = [b.x + b.r * aside, b.r * (b.gap * Math.cos(b.turn) + b.eye * 1.2), b.y - b.r * b.up];
  return { left: mid - wide, right: mid + wide, top: y - b.r * b.eye * 1.2, bottom: y + b.r * b.eye * 1.2 };
}
/** Nobody stands in front of the giant's eyes: it steps aside, to the left (-1) or the right (1), and where that isn't
 *  enough or would bring it to the words, the small one does, if it `may`. */
export function faces(m: Room, p: Pose, way: 1 | -1, may = true): Pose {
  let { big: him, small: me } = p;
  const step = m.W * 0.004;
  for (let i = 0; i < 120 && touches(me, eyes(him)); i++) {
    const e = eyes(him);
    const aside = { ...him, x: him.x + way * step };
    const free = m.words.every((w) => !touches(aside, w) || touches(him, w));
    if (free && (way > 0 ? e.right < m.W * 0.985 : e.left > m.W * 0.02)) him = aside;
    else if (may && !m.words.some((w) => touches({ ...me, x: me.x - way * step }, w, 10)) && me.x - me.r > 0 && me.x + me.r < m.W) me = { ...me, x: me.x - way * step };
    else break;
  }
  return { ...p, big: him, small: me };
}

/** What a page brings: where the two stand in each of its chapters, in the room its words leave, and the colour of the ground there. */
export type Play<C extends string> = { pose: (chapter: C, room: Room, act: number) => Pose; ground: Record<"light" | "dark", Record<C, string>> };

const GRAVITY = 3400; // px/s²
const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const ease = (t: number) => t * t * (3 - 2 * t);
const blend = (a: Who, b: Who, t: number): Who =>
  Object.fromEntries((Object.keys(a) as (keyof Who)[]).map((k) => [k, mix(a[k], b[k], t)])) as Who;

/** A spring that is pushed and comes back: how flat a body is, how far it is off the floor. */
export class Spring {
  at = 0;
  speed = 0;
  constructor(private stiff: number, private damp: number) {}
  step(dt: number) {
    this.speed += (-this.stiff * this.at - this.damp * this.speed) * dt;
    this.at += this.speed * dt;
  }
}

export class Actor {
  squash = new Spring(260, 13);
  hop = 0;
  rise = 0;
  /** Seconds until the next blink. */
  blink = 2;
  shut = 0;
  /** Added to the pose: a mood set by the page. */
  mood = { lid: 0, tilt: 0, dizzy: 0 };
  /** Seconds left of being happy: the lower lids go up. */
  glad = 0;
  /** How high it can jump from where it stands before it meets a word, in px. The stage keeps this up to date. */
  room = 400;
  /** How much of the job it knows; the colour follows. */
  learnt = 1;
  /** Steps aside from its place, in px: set by the game, or when it is sent off. */
  aside = 0;
  /** Seconds left of shaking its head. */
  no = 0;
  constructor(readonly body: Creature) {}

  /** Jumps this many times its own radius high, or as high as there is room for. Answers how long it takes, in seconds. */
  jump(high: number): number {
    return this.leap(Math.min(high * this.body.r, this.room));
  }
  /** The same in px, whatever is in the way. */
  leap(px: number): number {
    if (this.hop > 0 || px < 1) return 0;
    this.rise = Math.sqrt(2 * GRAVITY * px);
    this.hop = 0.01;
    this.squash.speed -= 1.6;
    return (2 * this.rise) / GRAVITY;
  }
  step(dt: number, to: Who, time: number) {
    const b = this.body;
    if (this.hop > 0) {
      this.rise -= GRAVITY * dt;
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
    Object.assign(b, { x, r: to.r, squash: s, y: to.y - this.hop + to.r * s * 0.9, turn: to.turn });
    b.foot = to.air > 0.5 ? null : { x, y: to.y + to.r * 0.96, high: this.hop };
    this.glad = Math.max(0, this.glad - dt);
    b.cheek += (Math.min(1, this.glad * 2) * 0.3 - b.cheek) * (1 - Math.exp(-dt * 14));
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
type Falling = { el: HTMLElement; to: Actor; x: number; y: number; vx: number; vy: number; turn: number; g: number; done?: (caught: boolean) => void; loose?: boolean };

/** The steps of the opening film; "ready" is when the page takes over. */
export type Scene = "bead" | "you" | "teacher" | "ready";
export type StageOptions<C extends string> = Play<C> & { still: boolean; film?: boolean; onChapter?: (c: C) => void; onScene?: (s: Scene) => void };

/** The one the visitor plays. */
export const smallOne = () => new Creature(SMALL, ["#c22a00", "#ff5a1f", "#ffb48a", "#fff2c9"].map(rgb), { size: 0.225, gap: 0.29, up: 0.36 }, 0.57);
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

export class Stage<C extends string = string> {
  readonly big = new Actor(new Creature(BIG, ["#101a8f", "#2f45ff", "#8fa2ff", "#ffffff"].map(rgb), { size: 0.13, gap: 0.2, up: 0.62 }));
  readonly small = new Actor(smallOne());
  chapter: C;
  scene: Scene | null = null;
  /** Where the story of this chapter stands, from 0 to 1: a pose may differ before and after something happened. */
  act = 0;
  private acted = 0;
  /** How far the page is on its way out of (or into) this chapter: 0 at rest, 1 where the next one takes over. */
  away = 0;
  /** Called on every frame while its chapter is on screen. */
  acts: Partial<Record<C, (dt: number, time: number) => void>> = {};
  /** What stands in front of the two, if anything does. */
  thing: Thing | null = null;
  /** Moves that thing on, once the bodies are in their place. */
  props?: (dt: number) => void;
  /** Called on every frame. */
  always?: (dt: number) => void;
  private draw: Draw;
  private sections: { name: C; el: HTMLElement; words: HTMLElement[]; boxes: Box[]; held: boolean }[];
  /** The scroll position the two have walked to. They follow the page a little late, so the words are gone before they move. */
  private at = scrollY;
  private menu = 64;
  /** What a pose can know now: the window, and the words of the chapter on screen. */
  room() {
    return new Room(innerWidth, innerHeight, this.sections.find((s) => s.name === this.chapter)!.boxes, this.menu);
  }
  /** The chapter whose words can be seen. */
  private open: C | null = null;
  private pointer: Pointer & { seen: number } = { x: 0, y: 0, on: 0, seen: -99 };
  private look: { x: number; y: number; until: number } | null = null;
  private falling = new Set<Falling>();
  ground: Rgb;
  private time = 0;
  private last = 0;
  private frame = 0;
  /** Seconds into the film, and how much of it is still on screen: 1 is all, 0 is only the page. */
  private reel = 0;
  private film = 0;
  private stop = new AbortController();

  constructor(private canvas: HTMLCanvasElement, private sky: HTMLElement, root: HTMLElement, private options: StageOptions<C>) {
    this.draw = painter(canvas) ?? plain(canvas);
    this.sections = [...root.querySelectorAll<HTMLElement>("[data-chapter]")].map((el) => ({ name: el.dataset.chapter as C, el, words: [], boxes: [], held: false }));
    this.chapter = this.sections[0]!.name;
    options.onChapter?.(this.chapter);
    this.ground = rgb(this.groundOf(this.chapter));
    const on = { signal: this.stop.signal, passive: true } as const;
    addEventListener("pointermove", (e) => Object.assign(this.pointer, { x: e.clientX, y: e.clientY, seen: this.time }), on);
    addEventListener("pointerdown", (e) => this.touch(e), on);
    addEventListener("visibilitychange", () => (this.last = 0), on);
    root.addEventListener("focusin", (e) => this.reveal(e.target as Element), on);
    this.small.learnt = this.small.body.learnt = 0;
    this.measure(1);
    if (options.still) {
      this.show("ready");
      const again = () => this.once();
      addEventListener("scroll", again, on);
      addEventListener("resize", again, on);
      new ResizeObserver(again).observe(root);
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

  /**
   * Where the words of every chapter are when nothing moves. Offsets, not what is on screen: a word that is still on its
   * way in counts as having arrived. `k` is how much of the way the boxes go to a new place, so that the two walk and
   * don't jump when a sentence changes.
   */
  private measure(k: number) {
    this.menu = document.querySelector<HTMLElement>(".head .wrap")?.offsetHeight ?? 64;
    for (const s of this.sections) {
      s.words = [...s.el.querySelectorAll<HTMLElement>("[data-words]")];
      const held = s.words[0]?.closest<HTMLElement>("[data-held]") ?? null;
      s.held = Boolean(held) && getComputedStyle(held!).position === "fixed";
      const now = s.words.filter((e) => e.offsetWidth).map((e) => {
        let [x, y] = [0, 0];
        let pinned = false;
        for (let p: HTMLElement | null = e; p && p !== held; p = p.offsetParent as HTMLElement | null) {
          x += p.offsetLeft;
          if (pinned) continue;
          y += p.offsetTop;
          const css = getComputedStyle(p); // words that stay on screen while the page goes by: there they are
          if (css.position === "sticky" && css.top !== "auto") [y, pinned] = [y - p.offsetTop + parseFloat(css.top), true];
        }
        if (!s.held && !pinned) y -= s.el.offsetTop; // words that scroll: where they are when their chapter begins
        return { left: x, top: y, right: x + e.offsetWidth, bottom: y + e.offsetHeight };
      });
      s.boxes = now.map((b, i) => (s.boxes.length === now.length && k < 1 ? (Object.fromEntries((Object.keys(b) as (keyof Box)[]).map((e) => [e, Math.abs(b[e] - s.boxes[i]![e]) < 0.5 ? b[e] : mix(s.boxes[i]![e], b[e], k)])) as Box) : b));
    }
  }
  /** Somebody walks through the page with the keyboard: the chapter of what they are on has to be the one on screen. */
  private reveal(e: Element) {
    const s = this.sections.find((s) => s.el.contains(e));
    if (s?.held && s.name !== this.open && e.matches(":focus-visible")) scrollTo({ top: s.el.offsetTop + (s.el.offsetHeight - innerHeight) / 2 });
  }

  private show(s: Scene) {
    if (this.scene !== s) this.options.onScene?.((this.scene = s));
  }
  skip() {
    this.reel = Math.max(this.reel, FILM);
  }

  /** Both look here for a while, unless a mouse is moving. */
  lookAt(x: number, y: number, seconds = 1.2) {
    this.look = { x, y, until: this.time + seconds };
  }

  /** Throws a question at somebody's head. `from` is where it starts; without it, it comes in from the right edge, below the menu and the words. */
  drop(text: string, to: Actor, look = "", done?: (caught: boolean) => void, from?: { x: number; y: number }, spread = 0.7) {
    if (this.options.still || this.falling.size > 40) return;
    const el = document.createElement("span");
    el.textContent = text;
    el.dataset.pill = look;
    this.sky.append(el);
    const b = to.body;
    const aim = b.x + (Math.random() - 0.5) * b.r * spread;
    const f: Falling = { el, to, x: aim, y: -60, vx: 0, vy: 0, turn: (Math.random() - 0.5) * 24, g: 2600, done };
    if (!from) {
      const half = el.offsetWidth / 2 + 10;
      const free = this.room().under(aim - half, innerWidth) + el.offsetHeight + 16;
      const head = b.y - Math.sqrt(Math.max(0, 1 - ((aim - b.x) / (b.r * 1.1)) ** 2)) * b.r;
      const y = Math.min(free + Math.random() * innerHeight * 0.05, head - 30);
      f.g = 1500;
      const T = Math.sqrt((2 * (head - y)) / f.g);
      Object.assign(f, { x: innerWidth + half, y, vx: (aim - innerWidth - half) / T });
    } else {
      const T = 0.75; // seconds in the air, on an arc that ends on the head
      Object.assign(f, from, { vx: (aim - from.x) / T, vy: (b.top + b.r * 0.1 - from.y) / T - 0.5 * 2600 * T });
    }
    this.falling.add(f);
  }

  /** The giant throws a question from its head to a place on the floor. The small one has to be there to catch it. */
  toss(text: string, x: number, look: string, seconds: number, done: (caught: boolean) => void) {
    this.drop(text, this.small, look, done, undefined);
    const f = [...this.falling].at(-1);
    if (!f || f.done !== done) return;
    const [from, to] = [this.big.body, this.small.body];
    const y = from.top + 6;
    // as high as there is room for under the words
    const words = this.sections.find((s) => s.name === this.chapter)!.boxes.reduce((y, b) => Math.max(y, b.bottom), this.menu);
    const up = Math.max(14, Math.min(innerHeight * 0.16, y - words - f.el.offsetHeight - 18));
    const down = Math.max(up, up + to.y - to.r - y);
    const g = ((Math.sqrt(2 * up) + Math.sqrt(2 * down)) / seconds) ** 2;
    const start = from.x - from.r * 0.2;
    Object.assign(f, { x: start, y, vx: (x - start) / seconds, vy: -Math.sqrt(2 * g * up), g, loose: true });
  }

  /** The small one hands a question up to the giant, which eats it. */
  handUp(text: string, done: () => void) {
    if (this.options.still) return done();
    const el = document.createElement("span");
    el.textContent = text;
    el.dataset.pill = "first";
    this.sky.append(el);
    const [from, to] = [this.small.body, this.big.body];
    const [left, y, r] = to.eye(-1);
    const mouth = { x: Math.min(innerWidth - 40, left * 0.3 + to.eye(1)[0] * 0.7), y: y + r * 2.1 };
    // the size belongs in here: as a property of its own it would shrink the way it travels as well
    const at = (x: number, y: number, turn: number, size: number) => `translate(${x}px, ${y}px) translate(-50%, -50%) rotate(${turn}deg) scale(${size})`;
    const half = el.offsetWidth / 2 + 12;
    const top = Math.min(from.top, mouth.y) - 60;
    this.lookAt(mouth.x, mouth.y, 0.9);
    this.small.jump(0.5);
    const up = el.animate([{ transform: at(from.x, from.top + 20, 8, 0.3) }, { transform: at(Math.min(innerWidth - half, (from.x + mouth.x) / 2), top, -4, 1), offset: 0.5 }, { transform: at(mouth.x, mouth.y, 2, 0.4) }], { duration: 1250, easing: "cubic-bezier(.3,.1,.3,1)" });
    up.onfinish = () => {
      el.remove();
      this.big.body.poke(mouth.x, mouth.y, 1.3);
      this.big.squash.speed += 0.5;
      done();
    };
  }

  /**
   * Tells the page the colour of the ground as it is drawn now: whatever has to look cut out of it uses `--air`. The menu
   * is on screen while the ground goes from light to dark, so its ink, `--over`, turns when the ground does.
   */
  private air_ = "";
  private air() {
    const c = `rgb(${this.ground.map((v) => Math.round(v * 255)).join(" ")})`;
    if (c === this.air_) return;
    const { style, dataset } = document.documentElement;
    style.setProperty("--air", (this.air_ = c));
    const dark = light(this.ground) < 0.2;
    const inkIsDark = dataset.theme !== "dark" && light(rgb(this.groundOf(this.chapter))) > 0.2;
    style.setProperty("--over", dark !== inkIsDark ? "var(--ink)" : dark ? "#ffffff" : "#0d1440");
  }
  private groundOf(c: C) {
    return this.options.ground[document.documentElement.dataset.theme === "dark" ? "dark" : "light"][c];
  }
  private touch(e: PointerEvent) {
    if ((e.target as Element).closest?.("a,button,input,label,[role=button]")) return;
    for (const a of [this.small, this.big]) {
      const b = a.body;
      if (Math.hypot((e.clientX - b.x) / 1.15, e.clientY - b.y) > b.r) continue;
      b.poke(e.clientX, e.clientY, 1.2);
      a.squash.speed += a === this.big ? 0.9 : 2;
      a.shut = 1;
      if (a === this.small) a.jump(0.45);
      return;
    }
  }

  /** The chapter in the middle of the screen, how far the page is on its way to the next one, and which that is. */
  private where(scroll: number) {
    const H = innerHeight;
    const mid = scroll + H / 2;
    const tops = this.sections.map((s) => s.el.offsetTop);
    let i = this.sections.findIndex((s, k) => tops[k]! + s.el.offsetHeight > mid);
    if (i < 0) i = this.sections.length - 1;
    // hold the pose while a chapter is read, and walk during the last and first third of a screen
    const room = H * 0.34;
    const after = tops[i]! + this.sections[i]!.el.offsetHeight - mid;
    const before = mid - tops[i]!;
    const next = after < room ? i + 1 : before < room ? i - 1 : -1;
    const other = this.sections[next] && next >= 0 ? next : -1;
    return { i, other, t: other < 0 ? 0 : ease(0.5 - 0.5 * (Math.min(after, before) / room)) };
  }
  private place(still = false): Pose {
    const room = (i: number) => new Room(innerWidth, innerHeight, this.sections[i]!.boxes, this.menu);
    const far = innerHeight * 1.1; // after a jump down the page they come from next door, not through every chapter
    if (still) this.at = scrollY;
    else this.at = Math.min(scrollY + far, Math.max(scrollY - far, this.at));
    const { i, other, t } = this.where(this.at);
    this.away = still ? 0 : Math.min(1, t * 2);
    const now = this.sections[i]!;
    if (now.name !== this.chapter) this.options.onChapter?.((this.chapter = now.name));
    // words that stay in their place are only there while the two stand still
    const real = this.where(scrollY);
    // (with reduced motion they may stay until the next ones take their place, unless something scrolls in between)
    const swap = still && (other < 0 || (now.held && this.sections[other]!.held));
    const open = swap || (real.i === i && Math.max(t, real.t) < 0.045) ? now.name : null;
    if (open !== this.open) {
      this.open = open;
      for (const s of this.sections) s.el.toggleAttribute("data-open", s.name === open);
    }
    const here = this.options.pose(now.name, room(i), still ? this.act : ease(this.acted));
    const me = here.small;
    this.small.room = Math.min(room(i).above({ ...me, x: me.x + this.small.aside }, 14), me.y - me.r - (here.roof ?? -1e4));
    return other < 0 || still ? here : between(here, this.options.pose(this.sections[other]!.name, room(other), 0), t);
  }

  /** Cuts the words that stand between the two along their outlines: behind the small one, white on the giant. */
  private cut() {
    const s = this.sections.find((s) => s.name === this.chapter)!;
    for (const e of s.el.querySelectorAll<HTMLElement>("[data-through]")) {
      const box = e.getBoundingClientRect();
      const line = (c: Creature) =>
        [...Array(49)].map((_, i) => {
          const a = (i / 48) * Math.PI * 2;
          const up = Math.cos(a);
          return `${(c.x + Math.sign(Math.sin(a)) * girth(up) * c.r * (1 + c.squash * 0.55) - box.left).toFixed(1)}px ${(c.y - up * c.r * 1.01 * (1 - c.squash) - box.top).toFixed(1)}px`;
        });
      const all = "-9999px -9999px, 9999px -9999px, 9999px 9999px, -9999px 9999px, -9999px -9999px";
      const without = (c: Creature) => {
        const l = line(c);
        return `polygon(evenodd, ${all}, ${l.join(", ")}, ${l[0]}, -9999px -9999px)`;
      };
      e.style.clipPath = without(this.small.body);
      (e.firstElementChild as HTMLElement).style.clipPath = without(this.big.body);
      (e.lastElementChild as HTMLElement).style.clipPath = `polygon(${line(this.big.body).join(", ")})`;
    }
  }

  /** Whoever is further away is drawn first. */
  private order = (p: Pose) => (p.nearer ? [this.small.body, this.big.body] : [this.big.body, this.small.body]);

  /** With reduced motion nothing is drawn by itself: call this after changing somebody. */
  redraw() {
    if (this.options.still) this.once();
  }
  private once() {
    this.measure(1);
    const p = this.place(true);
    for (const [a, to] of [[this.big, p.big], [this.small, p.small]] as const) {
      a.no = 0;
      a.step(0, to, 0);
      a.body.learnt = a.learnt;
      a.body.age(9); // no dents left
      a.body.gaze = a === this.big ? [0.5, 0.3] : [-0.6, -0.4];
    }
    this.cut();
    this.ground = rgb(this.groundOf(this.chapter));
    this.air();
    this.props?.(0);
    this.draw(0, this.order(p), { x: 0, y: 0, on: 0 }, this.ground, this.thing);
    this.always?.(0);
  }

  private tick = (now: number) => {
    this.frame = requestAnimationFrame(this.tick);
    const dt = this.last ? Math.min(0.04, (now - this.last) / 1000) : 0.016;
    this.last = now;
    if (document.hidden) return;
    this.time += dt;
    this.at += (scrollY - this.at) * (1 - Math.exp(-dt * 11));
    if (Math.abs(scrollY - this.at) < 0.4) this.at = scrollY;
    this.measure(1 - Math.exp(-dt * 9));
    this.acted += Math.max(-dt / 0.9, Math.min(dt / 0.9, this.act - this.acted));
    const p = this.filmed(dt, this.place());
    this.big.step(dt, p.big, this.time);
    this.small.step(dt, p.small, this.time + 1);
    this.fall(dt);
    this.gaze(dt);
    this.acts[this.chapter]?.(dt, this.time);
    this.props?.(dt);
    this.always?.(dt);
    const to = rgb(this.groundOf(this.chapter));
    // in a low window the words scroll with the page: there a light ground becomes a dark one at once, like a cut in a film
    const k = innerHeight <= 560 && Math.abs(light(to) - light(this.ground)) > 0.3 ? 1 : 1 - Math.exp(-dt * 9);
    this.ground = this.ground.map((v, i) => mix(v, to[i]!, k)) as Rgb;
    this.air();
    const idle = this.time - this.pointer.seen;
    this.pointer.on = mix(this.pointer.on, idle < 1.5 ? 1 : 0, 0.1);
    for (const a of [this.big, this.small]) a.body.age(dt);
    this.cut();
    this.draw(this.time, this.order(p), this.pointer, this.ground, this.thing);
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
    return between(scene, p, k);
  }

  private fall(dt: number) {
    for (const f of this.falling) {
      const b = f.to.body;
      f.vy += f.g * dt;
      f.x += f.vx * dt;
      f.y += f.vy * dt;
      const off = Math.min(1, Math.abs(f.x - b.x) / (b.r * 1.1));
      const floor = b.y - Math.sqrt(1 - off * off) * b.r * (1 - b.squash);
      const hit = f.vy > 0 && f.y > floor - 8 && !(f.loose && off >= 1);
      const here = `translate(${f.x}px, ${f.y}px) translate(-50%, -100%) rotate(${f.turn}deg)`;
      f.el.style.transform = here;
      if (!hit && f.y < innerHeight + 200) continue;
      this.falling.delete(f);
      const gone = f.el.animate([{ transform: `${here} scale(1)`, opacity: 1 }, { transform: `${here} scale(1.15, 0.7)`, opacity: 1, offset: 0.35 }, { transform: `${here} scale(0.1)`, opacity: 0 }], { duration: 260, easing: "ease-in" });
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

/** How light a colour is to the eye, from 0 to 1. */
const light = (c: Rgb) => c.reduce((s, v, i) => s + (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4) * [0.2126, 0.7152, 0.0722][i]!, 0);
const clamp = (t: number) => Math.min(1, Math.max(0, t));
/** Goes a little past the end and comes back. */
const back = (t: number) => (t <= 0 ? 0 : 1 + 2.7 * (t - 1) ** 3 + 1.7 * (t - 1) ** 2);
