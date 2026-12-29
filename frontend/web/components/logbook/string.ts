/**
 * The logbook as a string of beads. A big bead is an entry; the 32 small ones below it are its fingerprint, one bead for
 * each byte: the byte picks the colour and the size. So a changed entry changes the beads under it, and the next entry,
 * which carries the old fingerprint, can't hold on to them.
 */
/** Orange isn't one of them: on this site that is what somebody learnt, or what is yours. */
const COLOURS = ["#ffffff", "#2f45ff", "#b3263f", "#17a673", "#ff8fb1", "#ffd24a", "#8fa2ff", "#39407a"];
const GRAVITY = 1900; // px/s²
export const BYTES = 32;

type Node = { x: number; y: number; wasX: number; wasY: number; r: number; colour: string; entry: number; label?: string; pulse: number };
export type Place = { x: number; y: number };

const sprites = new Map<string, HTMLCanvasElement>();
/** A glossy bead of one colour, painted once. */
function sprite(colour: string) {
  let c = sprites.get(colour);
  if (c) return c;
  c = Object.assign(document.createElement("canvas"), { width: 96, height: 96 });
  const g = c.getContext("2d")!;
  g.fillStyle = colour;
  g.beginPath();
  g.arc(48, 48, 47, 0, 7);
  g.fill();
  g.clip();
  const shade = (x: number, y: number, r: number, from: string, to: string, start = 0) => {
    const f = g.createRadialGradient(x, y, start, x, y, r);
    f.addColorStop(0, from);
    f.addColorStop(1, to);
    g.fillStyle = f;
    g.fillRect(0, 0, 96, 96);
  };
  shade(36, 30, 74, "rgb(10 10 50 / 0)", "rgb(10 10 50 / 0.5)", 26);
  shade(33, 27, 26, "rgb(255 255 255 / 0.85)", "rgb(255 255 255 / 0)");
  sprites.set(colour, c);
  return c;
}

export class Beads {
  private nodes: Node[] = [];
  /** `tied[i]`: is bead i still tied to bead i + 1? */
  private tied: boolean[] = [];
  private length: number[] = [];
  private pins: Place[] = [];
  private held: { i: number; x: number; y: number } | null = null;
  private broken = -1;
  private floor = 0;
  private wall = Infinity;
  /** Seconds left of pulling everything back to its place after a repair. */
  private mend = 0;
  /** A bead that isn't on the string yet lies here. */
  next: { x: number; y: number; label: string } | null = null;
  /** `still`: nothing moves, and what came down is simply gone. */
  constructor(private canvas: HTMLCanvasElement, private still = false) {}

  /** Hangs the string from `from` through the entries, down to `end`. All places are on the page, not on the screen.
   *  Nothing swings or falls further right than `wall`, unless somebody pulls it there: that is where the words are. */
  hang(from: Place, pins: Place[], colours: string[], start: string, prints: string[], end: number, floor: number, wall: number) {
    const fresh = this.nodes.length !== (pins.length + 1) * (BYTES + 1);
    this.pins = [from, ...pins];
    [this.floor, this.wall] = [floor, wall];
    const all = [start, ...prints];
    const phone = innerWidth < 820;
    const nodes: Node[] = [];
    const slacks: number[] = [];
    this.length = [];
    all.forEach((print, k) => {
      const a = this.pins[k]!;
      const b = this.pins[k + 1] ?? { x: a.x, y: Math.max(a.y + 200, end) };
      const bytes = [...Array(BYTES)].map((_, i) => parseInt(print.slice(i * 2, i * 2 + 2), 16));
      const sizes = bytes.map((v) => 3.6 + ((v >> 3) / 31) * 3.6);
      const big = k ? (phone ? 19 : 27) : phone ? 9 : 13;
      const after = k + 1 < this.pins.length ? (phone ? 19 : 27) : 0;
      // the small ones are as large as it takes to reach the next entry: the string hangs straight
      const way = Math.hypot(b.x - a.x, b.y - a.y) - big - after;
      const fit = way / sizes.reduce((x, y) => x + y * 2, 0);
      const most = phone ? 8.5 : 11;
      const radii = sizes.map((s) => Math.max(2.4, Math.min(most, s * fit)));
      // where that is larger than a bead may be, some of the thread shows between them
      const slack = Math.max(0, way - radii.reduce((x, y) => x + y * 2, 0)) / (BYTES + 1);
      const put = (x: number, y: number, r: number, colour: string, label?: string) => nodes.push({ x, y, wasX: x, wasY: y, r, colour, entry: k, label, pulse: 0 });
      put(a.x, a.y, big, k ? colours[k - 1]! : "ink", k ? String(k) : undefined);
      bytes.forEach((v, i) => {
        const t = (i + 1) / (BYTES + 1);
        put(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, radii[i]!, COLOURS[v & 7]!);
      });
      slacks.push(...Array<number>(BYTES + 1).fill(slack));
    });
    if (!fresh) nodes.forEach((n, i) => Object.assign(n, { x: this.nodes[i]!.x, y: this.nodes[i]!.y, wasX: this.nodes[i]!.wasX, wasY: this.nodes[i]!.wasY }));
    else this.tied = nodes.map((_, i) => i < nodes.length - 1);
    this.nodes = nodes;
    this.length = nodes.map((n, i) => n.r + (nodes[i + 1]?.r ?? 0) + slacks[i]!);
  }

  pulse(entry: number) {
    for (const n of this.nodes) if (n.entry === entry || n.entry === entry - 1) n.pulse = 1;
  }
  /** The string gives way under this entry (counted from 1), and all that hung on it comes down. */
  snap(entry: number) {
    this.broken = entry;
    this.mend = 0;
    const first = entry * (BYTES + 1);
    for (let i = first; i < this.nodes.length; i++) {
      if (i === first || Math.random() < 0.3) this.tied[i] = false;
      if (i > first) this.nodes[i]!.wasX = this.nodes[i]!.x + (Math.random() - 0.5) * 11;
    }
  }
  tie() {
    this.broken = -1;
    this.tied = this.nodes.map((_, i) => i < this.nodes.length - 1);
    this.mend = 0.9;
  }

  /** Answers whether there was a bead to take hold of. */
  grab(x: number, y: number): boolean {
    let best = 26;
    this.nodes.forEach((n, i) => {
      const d = Math.hypot(n.x - x, n.y - y) - n.r;
      if (d < best) {
        best = d;
        this.held = { i, x, y };
      }
    });
    return this.held !== null;
  }
  /** Moves the bead that is held, or brushes past the string. */
  move(x: number, y: number, dx: number, dy: number) {
    if (this.held) return void Object.assign(this.held, { x, y });
    const push = Math.min(1, 14 / (Math.hypot(dx, dy) || 1)); // a fast mouse doesn't throw them off the page
    for (const n of this.nodes) {
      const near = 1 - Math.hypot(n.x - x, n.y - y) / 42;
      if (near <= 0) continue;
      n.wasX -= dx * push * near * 0.5;
      n.wasY -= dy * push * near * 0.3;
    }
  }
  drop() {
    this.held = null;
  }
  sway(by: number) {
    if (innerWidth < 820) by *= 0.35; // there the words are close
    for (const n of this.nodes) n.wasX += Math.max(-1.2, Math.min(1.2, by * 0.012)) * Math.sin(n.y / 130);
  }

  step(dt: number) {
    const { nodes, tied, length, pins, held } = this;
    const loose = this.broken < 0 ? nodes.length : this.broken * (BYTES + 1) + 1;
    const fall = GRAVITY * dt * dt;
    nodes.forEach((n, i) => {
      const [vx, vy] = [(n.x - n.wasX) * 0.974, (n.y - n.wasY) * 0.974];
      [n.wasX, n.wasY] = [n.x, n.y];
      n.x += vx;
      n.y += vy + fall;
      n.pulse = Math.max(0, n.pulse - dt * 1.7);
      if (i >= loose && n.y > this.floor - n.r) {
        n.y = this.floor - n.r;
        n.wasY = n.y + Math.max(0, vy) * 0.38;
        n.wasX = n.x - vx * 0.9;
      }
    });
    this.mend = Math.max(0, this.mend - dt);
    for (let round = 0; round < 14; round++) {
      for (let k = 0; k < pins.length; k++) {
        const i = k * (BYTES + 1);
        if (i >= loose || held?.i === i) continue;
        const hard = k === 0 || this.mend > 0 ? 0.5 : 0.09;
        nodes[i]!.x += (pins[k]!.x - nodes[i]!.x) * hard;
        nodes[i]!.y += (pins[k]!.y - nodes[i]!.y) * hard;
      }
      if (held) Object.assign(nodes[held.i]!, { x: held.x, y: held.y });
      for (let i = 0; i < nodes.length - 1; i++) {
        if (!tied[i]) continue;
        const [a, b] = [nodes[i]!, nodes[i + 1]!];
        const [dx, dy] = [b.x - a.x, b.y - a.y];
        const d = Math.hypot(dx, dy) || 1;
        // a heavy bead gives way less than a light one
        const wa = b.r / (a.r + b.r);
        const off = (d - length[i]!) / d;
        a.x += dx * off * wa;
        a.y += dy * off * wa;
        b.x -= dx * off * (1 - wa);
        b.y -= dy * off * (1 - wa);
      }
      if (!held) for (const n of nodes) n.x = Math.min(n.x, this.wall - n.r);
    }
  }

  draw() {
    const { canvas } = this;
    const [W, H] = [canvas.clientWidth, canvas.clientHeight];
    const d = Math.min(devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(W * d) || canvas.height !== Math.round(H * d)) Object.assign(canvas, { width: Math.round(W * d), height: Math.round(H * d) });
    const g = canvas.getContext("2d")!;
    g.setTransform(d, 0, 0, d, 0, -scrollY * d);
    g.clearRect(0, scrollY, W, H);
    const seen = (n: Node) => n.y > scrollY - 60 && n.y < scrollY + H + 60;
    g.textAlign = "center";
    g.textBaseline = "middle";
    const { fontFamily: font, color: ink } = getComputedStyle(canvas);
    const number = (text: string, x: number, y: number, r: number, on: string) => {
      g.fillStyle = ["#ffffff", "#ffd24a", "#ff5a1f"].includes(on) ? "#0d1440" : "#ffffff";
      g.font = `900 ${r * 1.05}px ${font}`;
      g.fillText(text, x, y + r * 0.06);
    };
    const loose = this.still && this.broken > 0 ? this.broken * (BYTES + 1) + 1 : this.nodes.length;
    g.beginPath();
    for (let i = 0; i < loose - 1; i++) {
      const [a, b] = [this.nodes[i]!, this.nodes[i + 1]!];
      if (!this.tied[i] || !(seen(a) || seen(b))) continue;
      g.moveTo(a.x, a.y);
      g.lineTo(b.x, b.y);
    }
    Object.assign(g, { strokeStyle: ink, lineWidth: 2.5 });
    g.stroke();
    for (const n of this.nodes.slice(0, loose)) {
      if (!seen(n) || !n.r) continue;
      const r = n.r * (1 + Math.sin(n.pulse * Math.PI) * 0.35);
      g.drawImage(sprite(n.colour === "ink" ? ink : n.colour), n.x - r, n.y - r, r * 2, r * 2);
      if (n.label) number(n.label, n.x, n.y, r, n.colour);
    }
    if (this.next) {
      const [{ x, y, label }, r] = [this.next, innerWidth < 820 ? 19 : 27];
      g.drawImage(sprite("#ffd24a"), x - r, y - r * 1.7, r * 2, r * 2);
      number(label, x, y - r * 0.7, r, "#ffd24a");
    }
  }
}
