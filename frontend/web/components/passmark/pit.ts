import type { Room } from "@/lib/room";
import { big, right, SCALE, small, type Pose, type Who } from "../stage";

/**
 * The pit: the giant, the pass mark set against it, and the small one below the bar. Home and Proof take it from here,
 * so it is the same place on both. Height is quality: the top of the giant's head is zero, "as good as the giant", and
 * one point is `k` px.
 */
export type Pit = {
  zero: number;
  k: number;
  /** The bar: its height, and how thick it is. */
  y: number;
  thick: number;
  /** The staff that carries it, and where the bar leaves the window. */
  staff: number;
  end: number;
  floor: number;
  /** The giant, and the small one with the top of its head when it stands. */
  r: number;
  giant: number;
  me: number;
  x: number;
  stand: number;
  tall: boolean;
  /** How far the staff goes up, in points. */
  up: number;
};

export type View = {
  /** How many points above and below the giant's head there has to be room to show. */
  best?: number;
  worst?: number;
  /** How close the camera is. */
  near?: number;
  /** There are results: room for their tags, left of the staff. */
  tags?: boolean;
};
/** `margin` is how many points the bar hangs below zero. */
export function pit(m: Room, margin: number, { best = 0, worst = 0, near = 1, tags = false }: View = {}): Pit {
  const { W, H, tall } = m;
  const floor = H * 0.965;
  // on a phone the pit is what the words leave free at the bottom
  const roof = tall ? Math.min(m.under() + H * 0.03, H * 0.66) : m.low ? H * 0.24 : H * 0.19;
  const half = m.low ? right(m) : null;
  const r = half ? half.r : tall ? Math.min(W * 0.62, (floor - roof) * 0.82) : Math.min(H * 0.66, W * 0.36) * near;
  const me = Math.min(r / SCALE, tall ? W * 0.2 : H);
  const stand = floor - me * 1.96;
  const thick = tall ? Math.min(W * 0.078, 40) : Math.min(H * 0.054, W * 0.03) * near;
  const from = tall ? W * 0.075 : Math.max(m.right(W * 0.4) + (tags && !m.low ? W * 0.025 + thick * 3.1 : W * 0.045), W * 0.49);
  const k0 = tall ? (floor - roof) * 0.066 : H * 0.046;
  const zero = roof + (tall ? k0 * 0.8 : 0) + Math.max(0, best - 0.4) * k0;
  const k = Math.min(k0, (stand - zero) / Math.max(4, worst));
  const y = zero + margin * k;
  const x = Math.max(from + thick * 1.1 + me * 1.24, tall ? W * 0.36 : W * 0.6);
  return { zero, k, y, thick, staff: from, end: W + thick * 2, floor, r, giant: tall ? W * 0.84 : Math.max(W * 0.9, x + r * 0.55), me, x, stand, tall, up: Math.max(0.8, best + 0.7) };
}

/** The two in the pit. The giant's eyes stay below the bar, or nobody sees it say no. */
export function inPit(p: Pit, his: Partial<Who> = {}, mine: Partial<Who> = {}): Pose {
  const eye = 0.13;
  const up = Math.min(0.68, 1 - (p.y + p.thick * 0.75 - p.zero) / p.r - eye);
  return {
    roof: p.y + p.thick * 0.8,
    big: big(p.giant, p.zero + p.r, p.r, { lid: 0.05, tilt: -0.14, turn: -0.24, up, eye, ...his }),
    small: small(p.x, p.floor - p.me * 0.96, p.me, { turn: 0.08, ...mine }),
  };
}
