import { ball, girth, LIGHT, shadowOf, type Creature, type Draw, type Rgb } from "./beads";

const css = (c: Rgb) => `rgb(${c.map((v) => Math.round(v * 255)).join(" ")})`;
const mix = (a: Rgb, b: Rgb, t: number): Rgb => a.map((v, i) => v + (b[i]! - v) * Math.min(1, Math.max(0, t))) as Rgb;
const WHITE: Rgb = [1, 1, 1];

/**
 * One of the two by hand: for a browser without WebGL as a smooth body, and bead by bead for a picture that stands still.
 * The same shape, light and eyes as the shaders in beads.ts draw. `roll` lays it on its side.
 */
export function paint(g: CanvasRenderingContext2D, c: Creature, ground: Rgb, beads = false) {
  const [sin, cos] = [Math.sin(c.roll), Math.cos(c.roll)];
  /** From the body, seen upright, to the picture. */
  const at = (x: number, y: number): [number, number] => [c.x + (x * cos - y * sin) * c.r, c.y + (x * sin + y * cos) * c.r];
  const oval = (x: number, y: number, rx: number, ry: number, turn = 0) => {
    g.beginPath();
    g.ellipse(x, y, rx, ry, turn, 0, 7);
    g.fill();
  };
  if (c.foot) {
    const small = 1 / (1 + (c.foot.high / c.r) * 0.55);
    g.fillStyle = css(shadowOf(ground));
    oval(c.foot.x + c.r * 0.2 + c.foot.high * LIGHT.x, c.foot.y, c.r * 1.2 * small, c.r * 0.17 * small);
  }
  const [shade, lit, rim] = [c.skin(1), c.skin(2), c.rim()];
  const tall = 1 - c.squash;
  if (beads) {
    const size = c.r * Math.sqrt(14.51 / c.beads) * 1.17;
    const all = ball(c.beads);
    const seen = [];
    for (let i = 0; i < all.length; i += 4) {
      const [x, y, z] = [all[i]!, all[i + 1]!, all[i + 2]!];
      if (z > -0.2) seen.push({ x: x * (girth(-y) / Math.max(0.01, Math.sqrt(1 - y * y))), y: y * tall, z, own: all[i + 3]! });
    }
    for (const { x, y, z, own } of seen.sort((a, b) => a.z - b.z)) {
      const [px, py] = at(x, y);
      const light = (-0.44 * (px - c.x) - 0.72 * (py - c.y)) / c.r / 2 + 0.265 * z + 0.5 + (own - 0.5) * 0.1;
      const tone = light < 0.5 ? mix(mix(shade, rim, 0.62), shade, light * 2) : mix(shade, lit, (light - 0.5) * 2.6);
      const r = (size / 2) * (0.93 + 0.14 * own);
      const fill = g.createRadialGradient(px - r * 0.36, py - r * 0.5, r * 0.05, px, py, r);
      fill.addColorStop(0, css(mix(tone, WHITE, 0.2 + 0.75 * light)));
      fill.addColorStop(0.45, css(tone));
      fill.addColorStop(1, css(mix(tone, rim, 0.42)));
      g.fillStyle = fill;
      oval(px, py, r, r);
    }
  } else {
    const fill = g.createRadialGradient(c.x - c.r * 0.42, c.y - c.r * 0.6, c.r * 0.05, c.x - c.r * 0.2, c.y - c.r * 0.3, c.r * 1.7);
    fill.addColorStop(0, css(lit));
    fill.addColorStop(0.5, css(shade));
    fill.addColorStop(1, css(mix(shade, rim, 0.6)));
    g.fillStyle = fill;
    g.beginPath();
    for (const side of [1, -1]) for (let i = 0; i <= 60; i++) {
      const up = side * Math.cos((i / 60) * Math.PI);
      g.lineTo(...at(side * girth(up), -up * tall));
    }
    g.fill();
  }
  for (const side of [-1, 1] as const) {
    const [ex, ey, r] = c.eye(side);
    if (r < 1) continue;
    const [x, y] = at((ex - c.x) / c.r, (ey - c.y) / c.r);
    g.save();
    g.translate(x, y);
    g.rotate(c.roll);
    g.beginPath();
    g.arc(0, 0, r, 0, 7);
    g.clip();
    g.fillStyle = "#fff";
    g.fillRect(-r, -r, 2 * r, 2 * r);
    g.fillStyle = "#08081a";
    oval(c.gaze[0] * r * 0.44, c.gaze[1] * r * 0.44, r * c.pupil, r * c.pupil);
    g.fillStyle = "#fff";
    oval(c.gaze[0] * r * 0.44 - r * 0.17, c.gaze[1] * r * 0.44 - r * 0.2, r * 0.13, r * 0.13);
    // the lid: a sheet of skin that comes down, a little lower in the middle
    const down = (-1.06 + c.lid * 2.12) * r;
    g.fillStyle = css(mix(shade, lit, 0.5));
    g.beginPath();
    g.moveTo(-r, -r);
    g.lineTo(-r, down - c.tilt * side * r);
    g.quadraticCurveTo(0, down + (c.lid - 0.5) * 0.32 * r, r, down + c.tilt * side * r);
    g.lineTo(r, -r);
    g.fill();
    g.restore();
    g.strokeStyle = css(rim);
    g.lineWidth = r * 0.1;
    g.beginPath();
    g.arc(x, y, r * 0.95, 0, 7);
    g.stroke();
  }
}

/** Without WebGL: the same page with smooth bodies. */
export function plain(canvas: HTMLCanvasElement): Draw {
  const g = canvas.getContext("2d")!;
  return (_time, all, _pointer, ground, thing) => {
    const [w, h] = [canvas.clientWidth, canvas.clientHeight];
    if (canvas.width !== w || canvas.height !== h) Object.assign(canvas, { width: w, height: h });
    g.fillStyle = css(ground);
    g.fillRect(0, 0, w, h);
    for (const c of all) if (c.r > 2) paint(g, c, ground);
    if (thing?.canvas.width) g.drawImage(thing.canvas, thing.at.x, thing.at.y, thing.at.w, thing.at.h);
  };
}
