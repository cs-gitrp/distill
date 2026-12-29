import { type Room } from "@/lib/room";
import { inPit, pit } from "../passmark/pit";
import { between, big, faces, halves, SCALE, small, type Pose } from "../stage";

export const CHAPTERS = ["you", "watch", "copy", "exam", "hundred", "broken", "end"] as const;
export type Chapter = (typeof CHAPTERS)[number];

/** The same colours as in app/globals.css. */
export const GROUND: Record<"light" | "dark", Record<Chapter, string>> = {
  light: { you: "#b9e4c9", watch: "#ffc6d6", copy: "#b9e4c9", exam: "#ffe08a", hundred: "#bfe0ff", broken: "#0d1440", end: "#ffc6d6" },
  dark: { you: "#0a2a20", watch: "#3a1424", copy: "#0a2a20", exam: "#33280a", hundred: "#0c2438", broken: "#04061a", end: "#3a1424" },
};

/** The foot of somebody with this radius stands here: their whole body can be seen, and their shadow under it. */
const stand = (m: Room, r: number) => m.H * 0.965 - r * 0.96;
/** As large as the window allows, both ways. */
const size = (m: Room, high: number, wide: number) => Math.min(m.H * high, m.W * wide);
/** On a phone the words have the top. What is left for the two: from where, and how large the small one can be with air above it. */
const foot = (m: Room, air = 0.5) => {
  const top = Math.min(m.under() + m.H * 0.025, m.H * 0.84);
  return { top, you: Math.min(m.W * 0.2, (m.H * 0.965 - top) / (1.96 + air)) };
};
/** The small one no larger than that the giant beside it still has both eyes on a phone. */
const beside = (m: Room, you: number, wide = 0.68) => Math.min(you, (m.W * wide) / SCALE);

/** `act` goes from 0 to 1 when something has happened in the chapter. */
type Shot = (m: Room, act: number) => Pose;

/** The two side by side, under the title. */
const together: Shot = (m) => {
  const { W, H } = m;
  if (m.tall) {
    const { top, you } = foot(m, 0.25);
    const r = Math.min(you * SCALE, W * 0.7);
    return faces(m, { big: big(W * 0.32, Math.max(top + H * 0.02, H * 0.64) + r, r, { lid: 0.3, tilt: -0.1, gap: 0.17, turn: 0.1 }), small: small(W - (r / SCALE) * 1.16, stand(m, r / SCALE), r / SCALE, { turn: -0.12 }) }, -1);
  }
  const r = Math.min(Math.max(W * 0.36, H * 0.62), H * 0.8);
  const you = r / SCALE;
  return faces(m, { big: m.below(big(W * 0.55, H * 0.47 + r, r, { lid: 0.3, tilt: -0.12, turn: 0.05 }), 20), small: small(W - you * 1.3, stand(m, you), you, { turn: -0.12 }) }, -1);
};

/** The giant shows how it is done, close to the lens. Its word runs over its own forehead; the small one looks up. */
const performer: Shot = (m) => {
  const { W, H } = m;
  if (m.tall) {
    const { top, you: most } = foot(m);
    const you = beside(m, most);
    const r = you * SCALE;
    return faces(m, { big: big(W * 0.8, top + r, r, { lid: 0.26, tilt: -0.12, turn: -0.2 }), small: small(W * 0.27, stand(m, you), you, { turn: 0.2 }) }, 1);
  }
  const r = size(m, 0.7, 0.38);
  const you = r / SCALE;
  const giant = m.beside(big(W * 0.86, H * 0.2 + r, r, { lid: 0.26, tilt: -0.12, turn: -0.24, up: 0.56 }), 1, W * 0.03);
  const me = m.beside(small(0, stand(m, you), you, { turn: 0.2 }), 1, W * 0.03);
  return faces(m, { big: giant, small: { ...me, x: Math.max(me.x, W * 0.55) } }, 1);
};

/** It leans over the small one's shoulder. The words are beside the two, and there is air for a jump up to its chin. */
const overhead: Shot = (m) => {
  const { W, H } = m;
  const lean = { gap: 0.2, eye: 0.13, lid: 0.16, tilt: -0.06, pitch: 0.6, air: 1 };
  if (m.tall) {
    const r = Math.min(W * 0.95, H * 0.5);
    const { you } = foot(m, 0.9);
    const chin = m.words[0] ? m.words[0].top - H * 0.022 : H * 0.2;
    return { big: big(W * 0.5, chin - r, r, { ...lean, eye: 0.065, gap: 0.12, up: (chin * 0.36) / r - 1 }), small: small(W * 0.72, stand(m, you), you, { turn: -0.2 }) };
  }
  const r = size(m, 0.66, 0.36);
  const you = r / SCALE;
  const chin = H * 0.43;
  return {
    big: m.beside(big(W * 0.18, chin - r, r, { ...lean, up: -0.72, turn: 0.34 }), -1, W * 0.03),
    small: m.beside(small(W * 0.2, stand(m, you), you, { turn: 0.25 }), -1, W * 0.03),
  };
};

/** The pass mark, and both of them at it. The same place as on Proof. */
const jump: Shot = (m) => inPit(pit(m, 3));

/** A wide shot: the words in the sky, and the whole floor to run on. */
const field: Shot = (m) => {
  const { W, H } = m;
  if (m.tall) {
    const you = beside(m, Math.min(W * 0.19, H * 0.1), 0.62);
    const r = you * SCALE;
    return { big: big(W * 0.86, Math.max(m.under() + H * 0.1, H * 0.56) + r, r, { lid: 0.2, turn: -0.2 }), small: small(W * 0.24, stand(m, you), you) };
  }
  const you = Math.min(size(m, 0.6, 0.36) / SCALE, (H * 0.925 - m.under()) / 1.96); // it has to fit under the words, and hop
  const r = you * SCALE;
  return { big: big(W * 0.87, Math.max(H * 0.45, m.under() + H * 0.07) + r, r, { lid: 0.2, turn: -0.3 }), small: small(W * 0.3, stand(m, you), you) };
};

/**
 * The only chapter with a near and a far. First the small one is alone with the lens and the giant is asleep a long way
 * back. When it is sent off it is the other way round. One bead is a million numbers here too: who is nearer is larger,
 * and so are their beads.
 */
const alone: Shot = (m, act) => {
  const { W, H } = m;
  if (m.tall) {
    const { top, you } = foot(m, 0.12);
    const far = Math.min(you * 1.5, (H * 0.9 - top) * 0.5);
    const before: Pose = { big: big(W * 0.72, H * 0.9 - far * 0.96, far, { lid: 0.55, turn: -0.2 }), small: small(W * 0.3, stand(m, you), you, { turn: 0.1 }) };
    const r = Math.min(you * 2.9, W * 0.6);
    const back = small(W * 0.17, H * 0.93 - you * 0.62, you * 0.66);
    const after: Pose = { big: big(Math.max(W * 0.78, back.x + back.r * 0.7 + r), top + r, r, { lid: 0.12, tilt: -0.14, turn: -0.3 }), small: back, nearer: true };
    return between(before, after, act);
  }
  const near = size(m, 0.27, 0.15);
  const far = near * 1.4;
  const me = m.beside(small(0, stand(m, near), near, { turn: -0.1 }), 1, W * 0.04);
  const before = faces(m, { big: big(W * 0.87, H * 0.84 - far * 0.96, far, { lid: 0.55, turn: -0.3 }), small: { ...me, x: Math.max(me.x, W * 0.62) } }, 1);
  const r = size(m, 0.64, 0.35);
  const you = size(m, 0.148, 0.08);
  const back = m.beside(small(0, H * 0.9 - you * 0.96, you), 1, W * 0.02);
  const after: Pose = { big: big(Math.max(W * 0.9, back.x + you * 0.55 + r), H * 0.19 + r, r, { lid: 0.12, tilt: -0.14, turn: -0.44 }), small: back, nearer: true };
  return between(before, after, act);
};

/** What it was all about: the small one on the giant's head, both asleep. */
const hill: Shot = (m) => {
  const { W, H } = m;
  const asleep = { lid: 1, tilt: 0 };
  if (m.tall) {
    const { top: free } = foot(m);
    const you = Math.min(W * 0.17, (H - free) * 0.29);
    const top = Math.max(free + you * 2.1, H * 0.84);
    return { big: big(W * 0.5, top + you * SCALE * 1.3, you * SCALE * 1.3, { ...asleep, up: 0.8, eye: 0.1 }), small: small(W * 0.54, top - you * 0.88, you, { ...asleep, air: 1 }) };
  }
  const r = size(m, 0.9, 0.42);
  const top = H * 0.64;
  const you = Math.min(r / SCALE, (top - m.top - H * 0.03) / 1.9); // its head stays under the menu
  const me = m.beside(small(W * 0.75, top - you * 0.9, you, { ...asleep, air: 1 }), 1, W * 0.03);
  return { big: big(me.x - you * 0.1, top + r, r, { ...asleep, up: 0.7 }), small: me };
};

const SHOTS: Record<Chapter, Shot> = { you: together, watch: performer, copy: overhead, exam: jump, hundred: field, broken: alone, end: hill };

/** Where both stand in each chapter, for a window of this size and these words. */
export const pose = (chapter: Chapter, m: Room, act: number): Pose =>
  m.low && chapter !== "exam" ? halves(m, chapter === "end" ? 1 : 0.2, chapter === "end" ? 1 : 0) : SHOTS[chapter](m, act);
