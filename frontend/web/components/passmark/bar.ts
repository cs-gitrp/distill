import type { Rgb, Thing } from "@/lib/beads";
import { shadowOf } from "@/lib/beads";
import { Spring } from "../stage";
import type { Pit } from "./pit";

/**
 * The pass mark, as an object: a bar on a measuring staff, like at a high jump. The staff counts down from the giant's
 * head; the bar is clamped to it and sealed before anybody jumps. White enamel and ink, no colour of its own: it is on
 * nobody's side. It gives when it is pulled and goes back to exactly where it was.
 */
const INK = "#0d1440";
/** White enamel: where the light falls, in front, turned away, underneath. */
const [LIT, FRONT, AWAY, UNDER] = ["#ffffff", "#f1effa", "#c3bedd", "#8a84b4"];
/** Lead, for the seal. */
const [LEAD, LEAD_DARK] = ["#aaa4c9", "#5a5389"];
const BEAD = { yes: ["#c22a00", "#ff5a1f", "#ffb48a"], no: ["#04061a", "#1b2358", "#8a84b4"] } as const;

/** What became of one question or one condition: a bead in the staff. */
export type Socket = "yes" | "no" | null;
/** How high somebody jumped, in points from the giant's head, and what is written on its tag. */
export type Mark = { at: number; says: string; mine?: boolean };
const PEARL = ["#5a5389", "#c3bedd", "#ffffff"] as const;

export class Bar implements Thing {
  readonly canvas = document.createElement("canvas");
  version = 0;
  at = { x: 0, y: 0, w: 0, h: 0 };
  rod: Thing["rod"] = null;
  sockets: Socket[] = [];
  marks: Mark[] = [];
  /** How much of each mark is there already, from 0 to 1. */
  private grown: number[] = [];
  /** px that somebody pulls it down (or up) now; null when nobody does. */
  held: number | null = null;
  /** Where it is pulled or hit. */
  private x = 0;
  private bend = new Spring(620, 6.5);
  private seal = new Spring(55, 1.5);
  private fall = { at: 0, speed: 0 };
  private print: { key: string; canvas: HTMLCanvasElement } | null = null;
  private was = "";
  private font = getComputedStyle(document.documentElement).getPropertyValue("--font-anybody");

  /** `words` are printed on the bar. `down`: it hangs in its place already. */
  constructor(private words: string, private margin: number, down: boolean) {
    if (down) this.fall.at = 1;
    // the first drawing may come before the font
    void document.fonts.ready.then(() => ((this.print = null), (this.was = "")));
  }
  get down() {
    return this.fall.at >= 1;
  }
  /** Somebody hit it here, that hard (px/s). */
  hit(x: number, speed: number) {
    this.x = x;
    this.bend.speed = speed;
    this.seal.speed += speed * 0.01;
  }
  pull(x: number, by: number) {
    this.x = x;
    this.held = Math.sign(by) * 130 * (1 - Math.exp(-Math.abs(by) / 150)); // it gives a little, then less and less
  }
  /** Lets it go. Answers whether it was really pulled. */
  release(): boolean {
    const far = Math.abs(this.held ?? 0) > 14;
    if (this.held !== null) this.seal.speed += this.held * 0.03;
    this.held = null;
    return far;
  }
  /** How far it is bent at this place: held at the staff and beyond the edge of the window. */
  sag(p: Pit, x: number): number {
    const at = Math.min(p.end - 60, Math.max(p.staff + p.thick * 2, this.x || (p.staff + p.end) / 2));
    const s = Math.max(0, x < at ? (x - p.staff) / (at - p.staff) : (p.end - x) / (p.end - at));
    return this.bend.at * (1.5 * s - 0.5 * s ** 3);
  }
  /** Moves it on. Answers whether it came to rest on its clamp just now. */
  step(dt: number): boolean {
    let landed = false;
    if (this.fall.at < 1 && dt) {
      this.fall.speed += dt * 7;
      this.fall.at = Math.min(1, this.fall.at + this.fall.speed * dt);
      landed = this.fall.at === 1;
    }
    this.grown = this.marks.map((_, i) => (dt ? Math.min(1, (this.grown[i] ?? 0) + dt / 0.35) : 1));
    if (this.held !== null) this.bend.at = this.held;
    else this.bend.step(dt);
    this.seal.step(dt);
    for (const [s, near, slow] of [[this.bend, 0.06, 3], [this.seal, 0.002, 0.02]] as const) if (Math.abs(s.at) < near && Math.abs(s.speed) < slow) s.at = s.speed = 0;
    return landed;
  }

  /** Draws it, if anything changed. */
  draw(p: Pit, W: number, H: number, ground: Rgb, sharp: number) {
    this.rod = { left: p.staff, right: p.end, y: p.zero + (p.y - p.zero) * this.fall.at + this.bend.at * 0.5 + p.thick * 0.45, half: p.thick * 0.5 };
    const key = [...Object.values(p).map(Number), W, H, sharp, this.bend.at, this.seal.at, this.fall.at, this.x, ...this.grown, ...this.marks.map((m) => m.at)].map((v) => v.toFixed(2)).join() + this.sockets.join() + ground.map((v) => v.toFixed(2)).join();
    if (key === this.was) return;
    this.was = key;
    this.version++;
    const left = Math.max(0, Math.floor(p.staff - p.thick * (this.marks.length ? 5 : 1.8)));
    this.at = { x: left, y: 0, w: W - left, h: H };
    Object.assign(this.canvas, { width: Math.round(this.at.w * sharp), height: Math.round(H * sharp) });
    const g = this.canvas.getContext("2d")!;
    g.setTransform(sharp, 0, 0, sharp, -left * sharp, 0);
    this.staff(g, p, `rgb(${shadowOf(ground).map((v) => Math.round(v * 255)).join(" ")})`);
    this.jumps(g, p);
    g.translate(0, (1 - this.fall.at) * (p.zero - p.y)); // it comes down from "as good as the giant"
    this.bar(g, p, sharp);
    this.clamp(g, p);
  }

  /** A square post with a lit front and a dark side. Its blocks are half a point high, as on a surveyor's staff. */
  private staff(g: CanvasRenderingContext2D, p: Pit, shade: string) {
    const [x, wide, foot, top] = [p.staff, p.thick, p.floor, p.zero - p.k * p.up];
    g.fillStyle = shade;
    ellipse(g, x + wide * 1.3, foot, wide * 2, wide * 0.24);
    g.fillStyle = UNDER;
    g.fillRect(x + wide / 2 - 1, top, wide * 0.18, foot - top - 3);
    g.fillStyle = FRONT;
    g.fillRect(x - wide / 2, top, wide, foot - top - 3);
    g.fillStyle = LIT;
    g.fillRect(x - wide / 2, top, wide * 0.1, foot - top - 3);
    g.fillStyle = INK;
    slab(g, x - wide * 0.56, top - wide * 0.14, wide * 1.26, wide * 0.2, 3);
    slab(g, x - wide * 0.9, foot - wide * 0.3, wide * 1.9, wide * 0.34, 5);
    Object.assign(g, { textAlign: "center", textBaseline: "middle", font: `900 ${Math.min(p.k * 0.52, wide * 0.52)}px ${this.font}`, fontStretch: "condensed" });
    for (let n = 0; n <= Math.ceil(this.margin) + 1; n++) {
      const y = p.zero + n * p.k;
      g.fillRect(x - wide / 2, y - 1.25, wide, 2.5);
      g.fillRect(x - wide / 2, y, wide * 0.24, p.k / 2);
      g.fillText(n ? `−${n}` : "0", x + wide * 0.13, y + p.k * 0.53);
    }
    // a socket for every question, from the top down
    const from = p.y + p.thick * 3.4;
    const every = Math.min(wide * 0.92, (foot - wide * 0.9 - from) / Math.max(1, this.sockets.length));
    const r = Math.min(wide * 0.31, every * 0.42);
    this.sockets.forEach((s, i) => {
      const y = from + every * i;
      g.fillStyle = UNDER;
      dot(g, x, y, r);
      g.fillStyle = "#4d477c";
      dot(g, x + r * 0.06, y + r * 0.1, r * 0.82);
      if (s) bead(g, x, y, r * 0.96, BEAD[s]);
    });
  }

  /** A row of beads from the head to the staff for every height that was reached, and a tag that says how high that was. */
  private jumps(g: CanvasRenderingContext2D, p: Pit) {
    const r = p.me * 0.047; // a bead is a bead, on the staff as well as on the two
    const [from, to] = [p.x + p.me * 0.5, p.staff + p.thick * 0.72 + r];
    const all = this.marks.map((m, i) => ({ ...m, y: p.zero - m.at * p.k, on: this.grown[i] ?? 0 }));
    for (const m of all) {
      const n = Math.floor((from - to) / (r * 2.06));
      for (let i = 0; i <= n * m.on; i++) bead(g, from - ((from - to) * i) / n, m.y, r, m.mine ? BEAD.yes : PEARL);
    }
    if (p.tall) return; // no room for tags: the page says it in words
    const high = Math.max(24, p.thick * 0.62);
    // tags that would cover each other move apart; the rows stay where they were measured
    const tags = all.filter((m) => m.on === 1).sort((a, b) => a.y - b.y).map((m) => ({ ...m, tag: m.y }));
    for (let k = 0; k < 40; k++)
      for (const [i, a] of tags.entries()) {
        const b = tags[i + 1];
        const over = b ? high * 1.12 - (b.tag - a.tag) : 0;
        if (over > 0.1) [a.tag, b!.tag] = [a.tag - over / 2, b!.tag + over / 2];
      }
    Object.assign(g, { textAlign: "right", textBaseline: "middle", font: `800 ${high * 0.56}px ${this.font}`, fontStretch: "condensed" });
    for (const m of tags) {
      const [end, wide] = [p.staff - p.thick * 0.62, g.measureText(m.says).width + high * 0.8];
      g.fillStyle = AWAY;
      slab(g, end - wide, m.tag - high / 2 + 2, wide, high, 3);
      g.fillStyle = m.mine ? "#ff5a1f" : LIT;
      slab(g, end - wide, m.tag - high / 2, wide, high - 1, 3);
      g.fillStyle = m.mine ? "#180700" : INK;
      g.fillText(m.says, end - high * 0.4, m.tag + 1);
    }
  }

  /** The bar with its words, drawn once and shown in slices when it is bent. */
  private bar(g: CanvasRenderingContext2D, p: Pit, sharp: number) {
    const t = p.thick;
    const [from, to] = [p.staff - t, p.end];
    const key = [t, (to - from).toFixed(1), sharp].join();
    if (this.print?.key !== key) {
      const canvas = Object.assign(document.createElement("canvas"), { width: Math.ceil((to - from) * sharp), height: Math.ceil(t * sharp) });
      const c = canvas.getContext("2d")!;
      c.scale(sharp, sharp);
      for (const [y, h, colour] of [[0, 1, FRONT], [0.09, 0.13, LIT], [0.64, 0.36, AWAY], [0.88, 0.12, UNDER]] as const) {
        c.fillStyle = colour;
        c.fillRect(0, y * t, to - from, h * t + 0.5);
      }
      c.fillStyle = INK;
      c.fillRect(0, 0, t * 0.6, t); // the end of a jump's bar is painted
      c.fillRect(t * 2.05, 0, t * 0.3, t);
      const room = to - from - t * 5.25; // what can be seen of it
      const size = (s: number) => (c.font = `900 ${s}px ${this.font}`);
      size(t * 0.6);
      size(Math.min(t * 0.6, (t * 0.6 * room) / c.measureText(this.words).width));
      c.textBaseline = "middle";
      c.fillText(this.words, t * 2.75, t * 0.48);
      this.print = { key, canvas };
    }
    const { canvas } = this.print;
    const every = this.bend.at ? 5 : to - from;
    for (let x = 0; x < to - from; x += every) {
      const w = Math.min(every + 0.5, to - from - x);
      g.drawImage(canvas, x * sharp, 0, w * sharp, t * sharp, from + x, p.y - t / 2 + (this.bend.at ? this.sag(p, from + x) : 0), w, t);
    }
  }

  /** What holds it, and the seal through the clamp: whoever moves the bar has to break it. */
  private clamp(g: CanvasRenderingContext2D, p: Pit) {
    const [x, t] = [p.staff, p.thick];
    g.fillStyle = "#04061a";
    slab(g, x - t * 0.66, p.y - t * 0.7, t * 1.4, t * 1.52, t * 0.14);
    g.fillStyle = "#1b2358";
    slab(g, x - t * 0.66, p.y - t * 0.74, t * 1.32, t * 1.46, t * 0.14);
    for (const side of [-1, 1]) {
      g.fillStyle = "#04061a";
      dot(g, x + 1, p.y + side * t * 0.42 + 1.5, t * 0.15);
      g.fillStyle = AWAY;
      dot(g, x, p.y + side * t * 0.42, t * 0.14);
    }
    g.save();
    g.translate(x, p.y + t * 0.66);
    g.rotate(this.seal.at);
    Object.assign(g, { strokeStyle: LEAD_DARK, lineWidth: Math.max(1.6, t * 0.05) });
    g.beginPath();
    g.ellipse(0, t * 0.4, t * 0.13, t * 0.46, 0, 0, 7);
    g.stroke();
    const [y, r] = [t * 1.2, t * 0.47];
    g.fillStyle = LEAD_DARK;
    dot(g, t * 0.04, y + t * 0.07, r);
    g.fillStyle = LEAD;
    dot(g, 0, y, r);
    g.beginPath();
    g.arc(0, y, r * 0.78, 0, 7);
    g.stroke();
    g.fillStyle = "#3b3566";
    g.font = `900 ${r * 1.2}px ${this.font}`;
    Object.assign(g, { textAlign: "center", textBaseline: "middle" });
    g.fillText("d", 0, y + r * 0.02);
    g.restore();
  }
}

const slab = (g: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) => {
  g.beginPath();
  g.roundRect(x, y, w, h, r);
  g.fill();
};
const ellipse = (g: CanvasRenderingContext2D, x: number, y: number, rx: number, ry: number) => {
  g.beginPath();
  g.ellipse(x, y, rx, ry, 0, 0, 7);
  g.fill();
};
const dot = (g: CanvasRenderingContext2D, x: number, y: number, r: number) => ellipse(g, x, y, r, r);
const bead = (g: CanvasRenderingContext2D, x: number, y: number, r: number, [deep, mid, lit]: readonly [string, string, string]) => {
  g.fillStyle = deep;
  dot(g, x, y, r);
  g.fillStyle = mid;
  dot(g, x - r * 0.1, y - r * 0.12, r * 0.84);
  g.fillStyle = lit;
  dot(g, x - r * 0.3, y - r * 0.36, r * 0.32);
};
