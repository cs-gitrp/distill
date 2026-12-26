/** Tokens on their way: scraps that fall on the giant's head, and the ones it throws back. One scrap is one real token. */
import type { Creature } from "@/lib/beads";

type Scrap = { x: number; y: number; vx: number; vy: number; wide: number; tall: number; out: boolean; life: number };
const DROP = 2300; // px/s²

export class Rain {
  private scraps: Scrap[] = [];
  /** Tokens still to let go, and how many a second. */
  private due = { in: 0, inRate: 0, out: 0, outRate: 0 };
  private owed = { in: 0, out: 0 };
  constructor(private canvas: HTMLCanvasElement) {}

  feed(tokens: number, seconds: number) {
    this.due.in += tokens;
    this.due.inRate = this.due.in / seconds;
  }
  spit(tokens: number, seconds: number) {
    this.due.out += tokens;
    this.due.outRate = this.due.out / seconds;
  }
  clear() {
    this.due = { in: 0, inRate: 0, out: 0, outRate: 0 };
    this.scraps = [];
  }
  /** Moves everything on and draws it. Answers how many scraps landed. `to` is where the giant's words appear. */
  step(dt: number, giant: Creature, to: { x: number; y: number }): number {
    const { canvas, due, owed } = this;
    const [W, H] = [canvas.clientWidth, canvas.clientHeight];
    const release = (way: "in" | "out") => {
      const n = Math.min(due[way], (owed[way] += (way === "in" ? due.inRate : due.outRate) * dt)) | 0;
      owed[way] -= n;
      due[way] -= n;
      return n;
    };
    const thick = Math.max(4, Math.min(7, W / 230));
    for (let n = release("in"); n > 0; n--) {
      const spread = (Math.random() + Math.random() - 1) * giant.r * 0.8;
      this.scraps.push({ x: giant.x + spread, y: -20 - Math.random() * 60, vx: 0, vy: 500 + Math.random() * 300, wide: thick * (1 + Math.random() * 2.4), tall: thick, out: false, life: 9 });
    }
    for (let n = release("out"); n > 0; n--) {
      const T = 0.55 + Math.random() * 0.35;
      const x = giant.x + (Math.random() - 0.5) * giant.r * 0.5;
      const y = giant.top + 10;
      const [tx, ty] = [to.x + (Math.random() - 0.5) * 160, to.y + (Math.random() - 0.5) * 50];
      this.scraps.push({ x, y, vx: (tx - x) / T, vy: (ty - y) / T - 0.5 * DROP * T, wide: thick * (1 + Math.random() * 2.4), tall: thick, out: true, life: T });
    }
    let landed = 0;
    this.scraps = this.scraps.filter((s) => {
      s.vy += DROP * dt;
      s.x += s.vx * dt;
      s.y += s.vy * dt;
      s.life -= dt;
      if (s.out) return s.life > 0;
      const off = Math.abs(s.x - giant.x) / (giant.r * 1.08);
      if (off < 1 && s.y > giant.y - Math.sqrt(1 - off * off) * giant.r) {
        landed++;
        return false;
      }
      return s.y < H + 20;
    });
    const d = Math.min(devicePixelRatio || 1, 1.5);
    if (canvas.width !== Math.round(W * d) || canvas.height !== Math.round(H * d)) Object.assign(canvas, { width: Math.round(W * d), height: Math.round(H * d) });
    const g = canvas.getContext("2d")!;
    g.setTransform(d, 0, 0, d, 0, 0);
    g.clearRect(0, 0, W, H);
    for (const out of [false, true]) {
      g.fillStyle = out ? "#ff5a1f" : getComputedStyle(canvas).color;
      for (const s of this.scraps) if (s.out === out) g.fillRect(s.x - s.wide / 2, s.y, s.wide, s.tall);
    }
    return landed;
  }
}
