/**
 * Where the words are, and what room they leave. A page never says "the giant stands at 84% of the window": it asks for
 * the free side of the words, so a longer sentence, a larger font or a lower window moves the two and not the other way
 * round. All boxes are in px from the top left of the window.
 */
import { girth } from "./beads.ts";

export type Box = { left: number; top: number; right: number; bottom: number };
export type Body = { x: number; y: number; r: number };

/** Phones, and tablets held upright: the same rule as in the style sheets. */
export const upright = (W: number, H: number) => (W < 820 && !low(W, H)) || H > W;
/** A phone on its side, a page zoomed to 200%. There the words have the left half and the two the right one. */
export const low = (W: number, H: number) => H <= 560 && W >= 640;

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
/** The height at which a body is widest, as in `girth`. */
const WIDEST = -0.28;
/** How far a body reaches to the side anywhere between two heights of the window. Zero where it isn't. */
export function reach(b: Body, top: number, bottom: number): number {
  const [from, to] = [(b.y - bottom) / b.r, (b.y - top) / b.r];
  return to < -1 || from > 1 ? 0 : girth(clamp(WIDEST, Math.max(-1, from), Math.min(1, to))) * b.r;
}
export function touches(b: Body, box: Box, gap = 0): boolean {
  const side = reach(b, box.top - gap, box.bottom + gap);
  return side > 0 && box.left - gap < b.x + side && box.right + gap > b.x - side;
}

export class Room {
  readonly tall: boolean;
  readonly low: boolean;
  /** `top` is where the menu ends. */
  constructor(readonly W: number, readonly H: number, readonly words: Box[] = [], readonly top = 64) {
    this.tall = upright(W, H);
    this.low = low(W, H);
  }
  /** The right edge of the words between two heights, or `none` where there aren't any. */
  right(none = 0, top = 0, bottom = this.H): number {
    return this.edge(top, bottom).reduce((x, b) => Math.max(x, b.right), none);
  }
  left(none = this.W, top = 0, bottom = this.H): number {
    return this.edge(top, bottom).reduce((x, b) => Math.min(x, b.left), none);
  }
  /** The lower edge of the words between two columns of the window. */
  under(left = 0, right = this.W): number {
    return this.words.filter((b) => b.left < right && b.right > left).reduce((y, b) => Math.max(y, b.bottom), this.top);
  }
  private edge = (top: number, bottom: number) => this.words.filter((b) => b.top < bottom && b.bottom > top);

  /** Moves a body to the side until it is `gap` clear of every word. */
  beside<B extends Body>(b: B, way: 1 | -1, gap: number): B {
    let x = b.x;
    for (const w of this.words) {
      const side = reach(b, w.top - gap, w.bottom + gap);
      if (side) x = way > 0 ? Math.max(x, w.right + gap + side) : Math.min(x, w.left - gap - side);
    }
    return { ...b, x };
  }
  /** Lowers a body until it is `gap` clear of every word. */
  below<B extends Body>(b: B, gap: number): B {
    let y = b.y;
    for (let i = 0; i < 80 && this.words.some((w) => touches({ ...b, y }, w, gap)); i++) y += b.r * 0.025;
    return { ...b, y };
  }
  /** How high a body can jump before it meets a word or the menu. It is wider when it lands than while it stands. */
  above(b: Body, gap: number): number {
    const side = reach(b, b.y - b.r, b.y + b.r) * 1.08 + gap;
    const roof = this.words.filter((w) => w.left < b.x + side && w.right > b.x - side && w.top < b.y).reduce((y, w) => Math.max(y, w.bottom), this.top);
    return Math.max(0, b.y - b.r - roof - gap);
  }
}
