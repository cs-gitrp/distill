/** Tokens on their way: scraps of words that fall on the giant's head, and the ones it says. One scrap for every real
 *  token; what is written on them comes from the run, but isn't cut where the model cuts. */
import type { Creature } from "@/lib/beads";

type Scrap = { x: number; y: number; vx: number; vy: number; piece: number; out: boolean; life: number };
const DROP = 2300; // px/s²
const TOSS = 700;

export class Rain {
  private scraps: Scrap[] = [];
  /** Tokens still to let go, and how many a second. */
  private due = { in: 0, inRate: 0, out: 0, outRate: 0 };
  private owed = { in: 0, out: 0 };
  private pieces: string[];
  /** Every piece drawn once in each of the two colours: thousands of words a second would be too much to set. */
  private print: { key: string; at: { canvas: HTMLCanvasElement; w: number; h: number }[][] } | null = null;
  constructor(private canvas: HTMLCanvasElement, text: string) {
    const all = text.match(/[\p{L}\p{M}]{2,}|\d+/gu) ?? ["?"];
    this.pieces = [...new Set(all.flatMap((w) => (w.length > 5 ? [w.slice(0, 4), w.slice(4, 8)] : [w])))].slice(0, 48);
  }
  private printed(size: number, sharp: number, colours: string[]) {
    const key = [size, sharp, ...colours].join();
    if (this.print?.key === key) return this.print.at;
    const font = `700 ${size}px ${getComputedStyle(document.body).fontFamily}`;
    const at = colours.map((colour) =>
      this.pieces.map((p) => {
        const canvas = document.createElement("canvas");
        const g = canvas.getContext("2d")!;
        g.font = font;
        const [w, h] = [Math.ceil(g.measureText(p).width) + 2, Math.ceil(size * 1.3)];
        Object.assign(canvas, { width: Math.ceil(w * sharp), height: Math.ceil(h * sharp) });
        g.scale(sharp, sharp);
        Object.assign(g, { font, fillStyle: colour, textBaseline: "middle" });
        g.fillText(p, 1, h / 2);
        return { canvas, w, h };
      }),
    );
    this.print = { key, at };
    return at;
  }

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
  /** Moves everything on and draws it. Answers how many scraps landed. `to` is where the giant's words end,
   *  `from` how high its food starts to fall: over the window, or on a phone just under the words. */
  step(dt: number, giant: Creature, to: { x: number; y: number }, from = -20): number {
    const { canvas, due, owed } = this;
    const [W, H] = [canvas.clientWidth, canvas.clientHeight];
    const release = (way: "in" | "out") => {
      const n = Math.min(due[way], (owed[way] += (way === "in" ? due.inRate : due.outRate) * dt)) | 0;
      owed[way] -= n;
      due[way] -= n;
      return n;
    };
    const any = () => Math.floor(Math.random() * this.pieces.length);
    for (let n = release("in"); n > 0; n--) {
      const spread = (Math.random() + Math.random() - 1) * giant.r * 0.6;
      this.scraps.push({ x: giant.x + spread, y: from < 0 ? from - Math.random() * 60 : from, vx: 0, vy: from < 0 ? 500 + Math.random() * 300 : 40 + Math.random() * 160, piece: any(), out: false, life: 9 });
    }
    for (let n = release("out"); n > 0; n--) {
      // out of its mouth, under the eyes, and to the place where its words appear
      const T = 0.45 + Math.random() * 0.3;
      const [ex, ey, er] = giant.eye(-1);
      const [x, y] = [ex + (Math.random() - 0.3) * er, ey + er * 2];
      const [tx, ty] = [to.x + Math.random() * 90, to.y + (Math.random() - 0.5) * 50];
      this.scraps.push({ x, y, vx: (tx - x) / T, vy: (ty - y) / T - 0.5 * TOSS * T, piece: any(), out: true, life: T });
    }
    let landed = 0;
    this.scraps = this.scraps.filter((s) => {
      s.vy += (s.out ? TOSS : DROP) * dt;
      s.x += s.vx * dt;
      s.y += s.vy * dt;
      s.life -= dt;
      if (s.out) return s.life > 0 && (from < 0 || s.y > from); // on a phone the words hang over it: there it ends, not among them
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
    const { color, borderColor } = getComputedStyle(canvas);
    const print = this.printed(Math.round(Math.max(11, Math.min(17, W / 105))), d, [color, borderColor]);
    for (const s of this.scraps) {
      const { canvas, w, h } = print[+s.out]![s.piece]!;
      g.drawImage(canvas, s.x - w / 2, s.y - h / 2, w, h);
    }
    return landed;
  }
}
